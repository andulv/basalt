"""Image generation: exclusive router GPU lease, Lapilli-compatible sd-server jobs and API.

No GPU, model pack, network downloads, or stable-diffusion.cpp binary needed.
"""
from __future__ import annotations

import base64
import http.client
import json
import os
import socket
import sys
import tempfile
import time
import unittest
from pathlib import Path

from serve.config import build_parser
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.images import Images, ImagesConfig, ImagesError, check, openai_params
from serve.router import Router
from serve.service import Service
from serve.tests.test_lifecycle import ResidentEngine
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
FAKE = Path(__file__).resolve().parent / "fixtures" / "fake_sd_imagegen.py"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def models_dir(root):
    target = root / "image-models"
    for relative in (
        "diffusion_models/qwen_image_2.1_turbo-Q8_0.gguf",
        "text_encoders/Qwen3VL-8B-Instruct-Q8_0.gguf",
        "text_encoders/mmproj-Qwen3VL-8B-Instruct-F16.gguf",
        "vae/qwen_image_2.1_vae_bf16.safetensors",
    ):
        path = target / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"sample")
    return target


class ExclusiveLease(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        engine = ResidentEngine(tok)
        self.svc = Service(engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"), model_name="test")
        self.router = Router([self.svc])

    def test_does_not_unload_during_any_active_batch_slot(self):
        a = self.router.join(self.svc, generation=True)
        b = self.router.join(self.svc, generation=True)
        img = self.router.join_image()
        later = self.router.join(self.svc, generation=True)
        try:
            self.assertFalse(self.router.wait(img, .05))
            self.router.leave(a)
            self.assertFalse(self.router.wait(img, .05))
            self.router.leave(b)
            self.assertTrue(self.router.wait(img, 2))
            self.assertFalse(self.router.wait(later, .05))
            self.assertEqual(self.router.running, 1)  # only the exclusive lease
        finally:
            self.router.leave(img)
            self.router.leave(later)
        self.assertIsNone(self.router._unloading)

    def test_no_image_lease_when_external_owner_holds_gpu(self):
        self.router._sleep_control = True
        with self.assertRaises(Exception):
            self.router.join_image()
        self.router._sleep_control = False


class ImageConfig(unittest.TestCase):
    def test_cli_accepts_sd_server_and_offload(self):
        a = build_parser().parse_args(["--mock-engine", "--images-server", "/tmp/sd-server",
                                       "--images-models", "/tmp/models", "--images-offload-to-cpu"])
        self.assertEqual(a.images_server, "/tmp/sd-server")
        self.assertEqual(a.images_models, "/tmp/models")
        self.assertTrue(a.images_offload_to_cpu)


class ImageGeneration(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        folder = Path(self.temp.name)
        self.log = folder / "fake-sd.jsonl"
        self.models = models_dir(folder)
        self.old_env = os.environ.get("FAKE_SD_LOG")
        os.environ["FAKE_SD_LOG"] = str(self.log)
        tok = ByteTokenizer()
        self.engine = ResidentEngine(tok)
        self.engine.restart = lambda tries=1, e=self.engine: ResidentEngine.restart(e)
        self.engine.restart()
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"),
                           model_name="test")
        self.router = Router([self.svc])
        self.images = Images(ImagesConfig(server=[sys.executable, str(FAKE)],
                                         models=str(self.models), card=0,
                                         port=free_port(), log=str(folder / "sd.log")), self.router)
        self.router.images = self.images
        self.svc.release_gpu = self.images.release_gpu
        self.httpd = None

    def tearDown(self):
        if self.httpd is not None:
            self.httpd.shutdown()
        self.images.close()
        if self.old_env is None:
            os.environ.pop("FAKE_SD_LOG", None)
        else:
            os.environ["FAKE_SD_LOG"] = self.old_env
        self.temp.cleanup()

    def notes(self):
        return [json.loads(x) for x in self.log.read_text().splitlines()] if self.log.exists() else []

    def test_image_job_hands_gpu_to_sd_and_back(self):
        job = self.images.submit(check({"prompt": "a fox"}))
        self.assertTrue(self.images.wait(job, 20), "image job did not finish")
        self.assertEqual(job.state, "completed", job.error)
        self.assertTrue(job.images)
        self.assertTrue(base64.b64decode(job.images[0]).startswith(b"\x89PNG"))
        self.assertFalse(self.engine.alive(), "chat model must release GPU before image job")
        self.assertTrue(self.images._alive(), "sd-server should be kept warm until next chat")
        sd = next(n["argv"] for n in self.notes() if "argv" in n)
        self.assertEqual(sd[sd.index("--listen-ip") + 1], "127.0.0.1")
        self.assertEqual(sd[sd.index("--listen-port") + 1], str(self.images.cfg.port))
        body = next(n["img_gen"] for n in self.notes() if "img_gen" in n)
        self.assertEqual(body["model"]["recipe"], "qwen-image-21-turbo")
        self.assertEqual(body["width"], 1024)
        self.assertNotIn("sample_params", body)  # Turbo keeps its recipe schedule
        with self.svc.fifo:
            self.svc.ensure_loaded()
        self.assertTrue(self.engine.alive())
        self.assertFalse(self.images._alive())

    def test_openai_http_route(self):
        self.httpd = serve(self.router, host="127.0.0.1", port=0)
        port = self.httpd.server_address[1]
        req = {"model": "turbo", "prompt": "a blue cube", "size": "512x512", "n": 1}
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        try:
            conn.request("POST", "/v1/images/generations", json.dumps(req),
                         {"Content-Type": "application/json"})
            resp = conn.getresponse()
            content = json.loads(resp.read())
            self.assertEqual(resp.status, 200, content)
            self.assertEqual(len(content["data"]), 1)
            self.assertTrue(base64.b64decode(content["data"][0]["b64_json"]).startswith(b"\x89PNG"))
        finally:
            conn.close()

    def test_invalid_image_request_is_rejected(self):
        with self.assertRaises(ImagesError):
            openai_params({"prompt": "a", "size": "not-a-size"})
        with self.assertRaises(ImagesError):
            openai_params({"prompt": "a", "response_format": "url"})


if __name__ == "__main__":
    unittest.main()

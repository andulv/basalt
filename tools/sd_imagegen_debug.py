#!/usr/bin/env python3
"""Print the exact sd-server command and JSON request used by Basalt imagegen.

This script does not load Basalt or start sd-server unless --send is supplied.
--send sends the request to an already running sd-server on localhost.
"""
from __future__ import annotations

import argparse
import base64
import json
import shlex
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# Running `python tools/sd_imagegen_debug.py` sets sys.path[0] to tools/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.images import Images, ImagesConfig, MODELS, check, sd_request_body


def request(url, method, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"} if data is not None else {})
    with urllib.request.urlopen(req, timeout=180) as response:
        return response.status, json.load(response)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sd-server", required=True, help="path to stable-diffusion.cpp sd-server")
    ap.add_argument("--models", required=True, help="folder with diffusion_models/, text_encoders/, vae/")
    ap.add_argument("--model", default="turbo", choices=[k for k, v in MODELS.items()
                                                           if v.get("kind") != "video"])
    ap.add_argument("--prompt", default="A blue glass cube on a white studio table")
    ap.add_argument("--size", default="1024x1024", help="WIDTHxHEIGHT")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--card", type=int, default=0)
    ap.add_argument("--offload-to-cpu", action="store_true",
                    help="include --offload-to-cpu, matching Basalt --images-offload-to-cpu")
    ap.add_argument("--json", default="/tmp/basalt-sd-request.json")
    ap.add_argument("--send", action="store_true",
                    help="send to an already running sd-server and save PNG results")
    ap.add_argument("--output-dir", default="/tmp/basalt-sd-output")
    args = ap.parse_args()

    try:
        width, height = map(int, args.size.lower().split("x"))
    except (ValueError, TypeError):
        ap.error("--size must be WIDTHxHEIGHT")
    # Only inspect local model files; the worker exits when the script closes.
    images = Images(ImagesConfig(server=args.sd_server, models=args.models,
                                  card=args.card, port=args.port), router=None)
    try:
        available = images.files()
    finally:
        images.close()
    if args.model not in available:
        ap.error(f"{args.model!r} not installed in {args.models}; available: {list(available)}")
    params = check({"model": args.model, "prompt": args.prompt,
                    "width": width, "height": height, "seed": args.seed})
    try:
        _, _, payload = sd_request_body(params, available)
    except ValueError as e:
        ap.error(str(e))
    output = Path(args.json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    cmd = [args.sd_server, "--model-dir", args.models, "--listen-ip", "127.0.0.1",
           "--listen-port", str(args.port), "-W", "1024", "-H", "1024"]
    if args.offload_to_cpu:
        cmd.append("--offload-to-cpu")
    print("Manual sd-server command (start in another terminal):")
    print(f"CUDA_VISIBLE_DEVICES={args.card} " + shlex.join(cmd))
    print(f"\nExact request JSON: {output}")
    url = f"http://127.0.0.1:{args.port}/sdcpp/v1/img_gen"
    print("Manual API call:")
    print(f"curl -sS -H 'Content-Type: application/json' --data-binary @{shlex.quote(str(output))} {url}")
    if not args.send:
        return 0

    try:
        status, job = request(url, "POST", payload)
        if status != 202:
            raise RuntimeError(f"sd-server returned {status}: {job}")
        job_id = job["id"]
        print(f"Job: {job_id}")
        while True:
            time.sleep(0.5)
            _, state = request(f"http://127.0.0.1:{args.port}/sdcpp/v1/jobs/{job_id}", "GET")
            status = state.get("status")
            if status == "completed":
                directory = Path(args.output_dir)
                directory.mkdir(parents=True, exist_ok=True)
                images = (state.get("result") or {}).get("images") or []
                for i, item in enumerate(images):
                    target = directory / f"{job_id}-{i}.png"
                    target.write_bytes(base64.b64decode(item["b64_json"]))
                    print(f"Saved {target}")
                return 0
            if status in ("failed", "cancelled"):
                raise RuntimeError(f"sd-server job {status}: {state.get('error')}")
            progress = state.get("progress") or {}
            print(f"  {progress.get('stage', status)} {progress.get('completed', '')}/{progress.get('total', '')}", end="\r")
    except (urllib.error.URLError, RuntimeError, ValueError, KeyError) as e:
        print(f"image generation failed: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

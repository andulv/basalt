# Experimental stable-diffusion.cpp image generation (Lapilli port)

**Status:** Backend implementation on `feature/lapilli-sd-imagegen`. The rebased branch passes CPU-only integration tests, and stable-diffusion.cpp was manually validated on the RTX 5060 Ti with an existing SD 1.5 checkpoint. The Basalt-integrated image route has not yet been run with real weights.
This adds image generation to Basalt's existing HTTP server; it does **not** make the Qwen chat models generate image pixels.

## Scope

- Ported/adapted from the MIT-licensed [Lapilli image backend](https://github.com/chris83-dev/lapilli-v100/blob/main/serve/images.py): image model recipes, input validation, sd-server lifecycle, job status and cancellation.
- **`POST /v1/images/generations`**: OpenAI-compatible request, result returned as PNG `b64_json`. Requests with `model` omitted use the `turbo` image recipe, **not** the chat model.
- **One GPU at a time.** Image requests enter an **exclusive router lease**, after earlier chat/model turns. All active **continuous-batching** requests must finish before the image lease is granted. New chat turns wait during image generation.
- sd-server starts only for the first image request. It stays resident for subsequent image requests; the next chat load first stops it and reclaims the card.
- Basalt's **two Qwen text model routes remain unchanged**. This initial port uses Lapilli's **unload/reload**, not Basalt's experimental sleep/wake optimization.
- The Lapilli **Images browser tab, automatic model downloads, video HTTP routes and async gallery API are not yet exposed**. The backend retains the model recipes and optional video machinery, but the public endpoint in this port generates **still images only**.
- Code from Lapilli is adapted under the repository's MIT license. The original Lapilli fork's V100-only GPU check is removed; the separate sd-server executable must itself support **NVIDIA sm_120 (RTX 5060 Ti)**.

The image API will not run until the `--images-server` flag is configured.

## Build stable-diffusion.cpp for RTX 5060 Ti

On Linux, build stable-diffusion.cpp's **sd-server** separately; no modifications to Basalt's CUDA kernels are needed:

```bash
git clone --recursive https://github.com/leejet/stable-diffusion.cpp /srv/stable-diffusion.cpp
cmake -S /srv/stable-diffusion.cpp -B /srv/stable-diffusion.cpp/build \
  -G Ninja -DCMAKE_BUILD_TYPE=Release -DSD_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=120 -DSD_SERVER_BUILD_FRONTEND=OFF
cmake --build /srv/stable-diffusion.cpp/build -j 8
SD_SERVER=/srv/stable-diffusion.cpp/build/bin/sd-server
"$SD_SERVER" --help
```

If `--offload-to-cpu` is not recognized, confirm the exact sd-server revision and its CLI. The Lapilli port uses the native sd-server JSON job API (`/sdcpp/v1/img_gen`), **not** the old synchronous `/sdapi/v1/txt2img`.

### Image model files

Place image model files on SSD, in a directory such as `/srv/image-models`:

```text
/srv/image-models/
  diffusion_models/qwen_image_2.1_turbo-Q8_0.gguf
  text_encoders/Qwen3VL-8B-Instruct-Q8_0.gguf
  text_encoders/mmproj-Qwen3VL-8B-Instruct-F16.gguf
  vae/qwen_image_2.1_vae_bf16.safetensors
  loras/
```

See [Lapilli's exact file list and source revisions](https://github.com/chris83-dev/lapilli-v100/blob/main/docs/images.md). The installed catalog also understands Qwen Image 2.1 base and Qwen Image Edit 2511; these are **separate image models**. The Turbo model needs the text encoder, vision projector and VAE above.

**16 GB VRAM:** The combined image-generation components exceed 16 GB on disk. Start with `--images-offload-to-cpu` if VRAM allocation fails, and monitor GPU and system memory; this flag may reduce speed. No performance numbers are yet measured on this machine.

## Launch integrated Basalt

The default chat server remains intact. Add these options to your existing `basalt serve --config ...` invocation, or use equivalent top-level `"server"` settings in the JSON config:

```bash
basalt serve --config /path/to/existing-config.json \
  --images-server /srv/stable-diffusion.cpp/build/bin/sd-server \
  --images-models /srv/image-models \
  --images-card 0 --images-port 8099 \
  --images-offload-to-cpu
```

**Do not run an independent sd-server on port 8099 at the same time** as integrated imagegen. The integrated sd-server is launched on `127.0.0.1:8099` with `CUDA_VISIBLE_DEVICES=0`, `-W 1024 -H 1024`, and `--offload-to-cpu` when enabled. Its log is written next to the image-model directory by default.

**API request** (the same authorization as other `/v1/*` routes):

```bash
curl -sS http://127.0.0.1:8080/v1/images/generations \
  -H "Authorization: Bearer $BASALT_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"turbo","prompt":"A blue glass cube on a white table","size":"1024x1024","n":1}' \
  | python -c 'import sys,json,base64; d=json.load(sys.stdin); open("/tmp/basalt-image.png","wb").write(base64.b64decode(d["data"][0]["b64_json"]))'
```

Replace `8080` with your Basalt port. A 404 mentioning disabled image generation means `--images-server` was not configured. A 500 after submission indicates that sd-server did not start, no matching model files were found, or generation failed; inspect the sd-server log.

## Run sd-server MANUALLY with exactly the same settings

**Stop or suspend the Basalt GPU owner before doing this.** Do not run a separate sd-server while Basalt's Qwen engine still occupies VRAM.

From the checkout root, run:

```bash
python tools/sd_imagegen_debug.py \
  --sd-server /srv/stable-diffusion.cpp/build/bin/sd-server \
  --models /srv/image-models --card 0 --port 8099 \
  --model turbo --size 1024x1024 --seed 42 \
  --offload-to-cpu \
  --json /tmp/basalt-sd-request.json
```

The script uses **the same `Images.files()`, `check()` and `sd_request_body()` logic** as the integrated server. It does not load Basalt or sd-server; it prints an exact launch command and writes a matching JSON payload. If the model files cannot be found, it fails with the list of installed recipes.

In a separate terminal, run the printed command:

```bash
CUDA_VISIBLE_DEVICES=0 /srv/stable-diffusion.cpp/build/bin/sd-server \
  --model-dir /srv/image-models --listen-ip 127.0.0.1 \
  --listen-port 8099 -W 1024 -H 1024 --offload-to-cpu
```

Then generate through the sd-server native API:

```bash
python tools/sd_imagegen_debug.py \
  --sd-server /srv/stable-diffusion.cpp/build/bin/sd-server \
  --models /srv/image-models --model turbo --card 0 --port 8099 \
  --offload-to-cpu --send --output-dir /tmp/basalt-sd-output
```

This sends the exact same recipe/payload, polls `/sdcpp/v1/jobs/{id}` and writes each PNG. You can instead use the JSON from the first step:

```bash
curl -sS -H 'Content-Type: application/json' \
  --data-binary @/tmp/basalt-sd-request.json \
  http://127.0.0.1:8099/sdcpp/v1/img_gen
```

The response is an async job ID (HTTP 202), **not** an image. To inspect progress: `curl http://127.0.0.1:8099/sdcpp/v1/jobs/JOB_ID`.

**Debugging comparison:** If the manual job works but the integrated endpoint fails, focus on process launch arguments, GPU lease, file paths and memory ownership. If both fail, debug the sd-server executable, model files, CUDA setup, or recipe first.

## CPU-only tests

The branch includes a fake sd-server and API/lease integration tests that do not need CUDA:

```bash
python -m unittest -v serve.tests.test_imagegen
```

The tests check the exclusive router lease under multiple active batch turns, model unload/reload, exact Turbo JSON recipe and end-to-end `/v1/images/generations` response.

## Manual RTX 5060 Ti validation (2026-12-08)

The full report is [imagegen-sd-server-rtx5060-validation.md](imagegen-sd-server-rtx5060-validation.md).

The first manual model was the already-installed Stable Diffusion 1.5 checkpoint:

```text
/home/herder/ComfyUI/models/checkpoints/SD1.5/v1-5-pruned-emaonly.ckpt
```

`stable-diffusion.cpp` was built at `682da3a5331d58b9b2a42e5374cfef77227441b7` for CUDA `sm_120`, with `SD_SERVER_BUILD_FRONTEND=OFF`. A direct `sd-server` job at 512×512, Euler A, Karras, 20 steps, seed 42, completed successfully through the native `/sdcpp/v1/img_gen` API and returned a valid 512×512 PNG.

- With `--offload-to-cpu`: 14.453 s job time; about 374 MiB GPU use; valid 415,415-byte PNG.
- Without CPU offload: 14.232 s job time; about 3,098 MiB GPU use; valid 415,343-byte PNG.

The model loaded and generated correctly. CPU offload did not materially reduce time for this 4 GB checkpoint and is unnecessary at 512×512 on the 16 GB card. The first test also used about 1.2 s text encoding, 9.9–10.1 s diffusion sampling, and 0.8 s VAE decode. The model is not in Basalt's current image catalog, so this validates the external backend first; integrated Basalt support would need one minimal SD 1.5 recipe rather than using the much larger Qwen-Image recipe.

## Known limitations and next steps

- The **Basalt-integrated route** is still not validated with real GPU weights; the manual result above validates sd-server and this model only.
- Basalt's normal request API remains enabled; image generation is opt-in.
- Imagegen currently releases the chat model by **unloading**, which invalidates in-process KV. Existing conversation cache/replay behavior must be verified on the server.
- No automatic fallback to Basalt sleep/wake yet. That is an optional second optimization, after memory and timing tests.
- Custom SD models not in the Lapilli catalog require a new recipe; this is intentional input validation, not general arbitrary file loading.
- Do not expose the private sd-server port publicly. Only the authenticated Basalt HTTP endpoint should be remotely accessible.

## Sources

- [Lapilli imagegen implementation](https://github.com/chris83-dev/lapilli-v100/blob/main/serve/images.py) and [Lapilli images documentation](https://github.com/chris83-dev/lapilli-v100/blob/main/docs/images.md) (MIT).
- [stable-diffusion.cpp server API](https://github.com/leejet/stable-diffusion.cpp/blob/master/examples/server/api.md).
- [stable-diffusion.cpp server setup](https://github.com/leejet/stable-diffusion.cpp/blob/master/examples/server/README.md).

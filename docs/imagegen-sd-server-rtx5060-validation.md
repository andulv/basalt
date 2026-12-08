# sd-server manual validation on RTX 5060 Ti

**Date:** 2026-12-08  
**Imagegen branch:** `feature/lapilli-sd-imagegen-rebase`  
**Branch base:** upstream Basalt `main` `096440a1`  
**Imagegen commits:** five rebased Lapilli commits, ending at `bfe6a679` after the validation note

## Purpose

Validate the image-generation branch in the smallest useful scope before further integration work:

1. rebase the existing implementation onto current upstream Basalt `main`;
2. run the CPU-only image/router integration tests;
3. build stable-diffusion.cpp for CUDA compute capability 12.0;
4. generate one real image through sd-server's native asynchronous API using a model already installed on this machine.

This does not yet validate Basalt's `/v1/images/generations` route with real image weights.

## Branch rebase

The original `feature/lapilli-sd-imagegen` branch was approximately 206 upstream commits behind the validated `main`. It was rebased without modifying the image-generation behavior.

Two conflicts were resolved:

- `serve/config.py`: retain current upstream `--vision-exe` and add imagegen options beside it;
- `serve/service.py`: retain the current wake/load flow while calling the image GPU release hook before loading chat weights.

The original imagegen commit sequence remains intact. Existing router and handler integration still passed after the rebase.

## CPU-only integration tests

Commands:

```bash
python -m py_compile serve/images.py serve/images_catalog.py serve/images_install.py \
  serve/router.py serve/handler.py serve/server.py serve/service.py \
  tools/sd_imagegen_debug.py
python -m unittest -v serve.tests.test_imagegen serve.tests.test_router
```

Result:

- 58 tests passed;
- no failures;
- one resource warning remains: an unclosed socket in the HTTP test teardown.

Covered behavior includes:

- exclusive image turn waits for active continuous-batch chat turns;
- chat model unload before sd-server starts;
- sd-server kept warm after an image job;
- sd-server stopped before the next chat load;
- end-to-end `/v1/images/generations` response with a fake backend;
- existing router load, swap, pool and queue behavior.

## stable-diffusion.cpp build

Pinned revision:

```text
682da3a5331d58b9b2a42e5374cfef77227441b7
```

Build:

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSD_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DSD_SERVER_BUILD_FRONTEND=OFF
cmake --build build --target sd-server sd-cli -j4
```

Both `sd-server` and `sd-cli` built successfully. CUDA device enumeration reported:

```text
CUDA0 NVIDIA GeForce RTX 5060 Ti, compute capability 12.0, 15909 MiB VRAM
```

The current sd-server CLI supports the backend's needed options, including `--model-dir`, `--listen-port`, `--offload-to-cpu` and the native `/sdcpp/v1/img_gen` job API.

## Real model and request

The smallest available real image model was the already-installed Stable Diffusion 1.5 checkpoint:

```text
/home/herder/ComfyUI/models/checkpoints/SD1.5/v1-5-pruned-emaonly.ckpt
```

Checkpoint size: 4.0 GB.

Request:

- recipe: `sd1-checkpoint`
- 512×512
- seed 42
- Euler A
- Karras scheduler
- 20 steps
- CFG 7
- one PNG

Prompt:

```text
a small red fox reading a book at a wooden table, warm studio photograph
```

The native request returned HTTP 202 and a job ID. Polling completed successfully and returned one valid 512×512 RGB PNG.

## Measured result

| Mode | Job time | Observed GPU process memory | Output |
| --- | ---: | ---: | --- |
| `--offload-to-cpu` | 14.45 s | about 374 MiB | 415,415-byte PNG |
| normal | 14.23 s | about 3,098 MiB | 415,343-byte PNG |

Normal mode occupied about 3.1 GiB VRAM for this checkpoint and completed in nearly the same time. CPU offload did not provide a useful benefit for this 4 GB model and is not required for a 512×512 SD 1.5 test on the 16 GB card.

The server's own timing showed approximately:

- 1.2–1.5 s prompt encoding;
- 9.9–10.1 s diffusion sampling;
- 0.8 s VAE decode;
- remaining time in model loading and job overhead.

The generated PNG was valid and visually matched the fox/book prompt.

## Scope finding

The tested SD 1.5 model is **not currently in Basalt's image catalog**, because the branch was adapted for Qwen-Image recipes. The backend itself supports the model through sd-server's native `sd1-checkpoint` recipe.

For the next integrated test, use a minimal Basalt recipe for SD 1.5. Do not use this result to justify bringing in Qwen-Image downloads, installer flows, video models or FFmpeg yet.

## Risks still open

1. **Real integrated route untested.** `/v1/images/generations` has only been tested with the fake sd-server.
2. **No overall job watchdog.** A live sd-server job that stalls can hold the exclusive router lease indefinitely.
3. **Unknown OpenAI model names silently select Turbo.** This should become an explicit 400 once the integrated path is tested.
4. **Completed jobs can be empty.** Require at least one validated PNG before returning HTTP 200.
5. **Conversation restoration after unload/reload is untested.** Verify disk/RAM conversation replay after an image job.
6. **Branch scope is still broad.** The rebase carries automatic downloads, model conversion, video recipes and FFmpeg machinery that the first endpoint does not need.

## Recommended next step

1. Add one hard-coded SD 1.5 catalog entry for local testing.
2. Start the rebased Basalt branch on an isolated port with that SD 1.5 model and the built sd-server.
3. Submit one real `/v1/images/generations` request.
4. Verify:
   - chat engine unload;
   - generation completion and valid PNG;
   - sd-server stop on the next chat request;
   - chat engine reload;
   - prior conversation restoration;
   - no stuck router lease on failure.
5. Add and test a bounded job timeout.
6. Only then decide whether to keep Qwen-Image/video/download features or split them into later branches.

## Artifacts

- Rebase/testing worktree: `/home/herder/basalt-imagegen-rebase`
- sd-server checkout: `/home/herder/stable-diffusion.cpp`
- sd-server build: `/home/herder/stable-diffusion.cpp/build/bin/sd-server`
- CPU-only test log: `/tmp/imagegen-rebased-tests.log`
- Manual output PNG: `/tmp/sd15-0.png`
- Offload job result: `/tmp/sd15-job.json`
- Normal job result: `/tmp/sd15-nooff-job.json`

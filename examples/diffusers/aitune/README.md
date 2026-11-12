<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

## Tune, serve, and benchmark FLUX.2-klein

Use AI Tune to select an inference backend for the FLUX transformer, save it, and
serve image generation and editing through NVIDIA Dynamo. To compare backends,
run the benchmark matrix with the same image and model cache.

### Build the image

From the repository root, run

```bash
docker build \
  --build-context dynamo-src=. \
  -f examples/diffusers/aitune/Dockerfile \
  -t dynamo-glos-flux2-klein:latest examples/diffusers
```

The image pins AI Tune 0.6.0 and defaults to CUDA compute capability 8.9.
For another GPU, add the corresponding build argument, for example
`--build-arg CUDA_ARCHS=120` for compute capability 12.0.

From the repository root, open a GPU container with persistent directories under
`examples/diffusers/aitune/` for artifacts and results.

```bash
mkdir -p examples/diffusers/aitune/{flux-artifacts,precision-results}
docker run --rm -it --gpus all --shm-size 8g \
  -v dynamo-flux2-klein-hf-cache:/root/.cache/huggingface \
  -v "$(pwd)/examples/diffusers/aitune/flux-artifacts:/artifacts" \
  -v "$(pwd)/examples/diffusers/aitune/precision-results:/results" \
  dynamo-glos-flux2-klein:latest bash
```

### Tune and serve

Inside the container, tune BF16 with the default backend candidates.

```bash
python deploy/tune_flux.py --precision bf16 --artifact-dir /artifacts/bf16
```

Use `--size` and `--steps` to match the serving workload (defaults are
`1024x1024` and four steps). The text encoder and VAE use BF16 throughout.
Transformer choices are `bf16`, `fp16`, calibrated `fp8` (compute capability
8.9+), and calibrated `fp4` (alias `nvfp4`, compute capability 10.0+).

AI Tune records generation and editing and selects the fastest successful
candidate. Each attempt has its own directory under `runs/`. After saving the
checkpoint, the tuner publishes `manifest.json` with the model, workload,
backend, environment, checksums, and image checks. Eager fallback fails tuning
and leaves any previous manifest intact.

The tuner compares same-seed eager and tuned images for generation, editing,
and a held-out prompt. An SSIM below `--min-ssim` (default 0.8) publishes the
artifact with a validation failure and exits with status 1. Inspect the image
pairs in the run directory before serving.

For example, on an RTX PRO 6000 Blackwell Max-Q, the FP4 TorchInductor AOT
artifact scored 0.824 SSIM against eager FP4 for generation at `1024x1024`
and four steps. It completed all 30 benchmark requests. Check the artifact's
`validation` field alongside its timing results.

Exit the container and start the worker and frontend from the host.

```bash
docker run -d --name dynamo-glos-flux2-klein \
  --gpus all --shm-size 8g -p 127.0.0.1:8000:8000 \
  -e DYN_DISCOVERY_BACKEND=file -e DYN_EVENT_PLANE=zmq \
  -e DYN_FILE_KV=/tmp/dynamo-discovery \
  -v dynamo-flux2-klein-hf-cache:/root/.cache/huggingface \
  -v "$(pwd)/examples/diffusers/aitune/flux-artifacts:/artifacts:ro" \
  dynamo-glos-flux2-klein:latest \
  python deploy/flux_image_worker.py --artifact-dir /artifacts/bf16

docker exec -d dynamo-glos-flux2-klein \
  python -m dynamo.frontend --http-host 0.0.0.0 --http-port 8000 \
  --discovery-backend file --request-plane tcp --event-plane zmq
```

Use the same image and GPU type as the tuner. The worker checks the artifact,
loads its transformer, and warms generation and editing before registration.
JIT backends compile during activation. To serve with ordinary `torch.compile`,
replace `--artifact-dir /artifacts/bf16` with `--precision bf16 --torch-compile`.
With neither flag, the worker uses eager execution.

Once the model appears in `/v1/models`, generate an image.

```bash
curl -fsS http://localhost:8000/v1/models
curl --fail-with-body -sS http://localhost:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"black-forest-labs/FLUX.2-klein-4B","prompt":"A red fox in a sunny alpine meadow","size":"1024x1024","response_format":"b64_json","nvext":{"num_inference_steps":4,"guidance_scale":1.0,"seed":42}}' \
  > response.json

docker exec -i dynamo-glos-flux2-klein python -c \
  'import sys,json,base64; r=json.load(sys.stdin); sys.stdout.buffer.write(base64.b64decode(r["data"][0]["b64_json"]))' \
  < response.json > generated.png
```

Use `/v1/images/edits` with an `input_reference` for reference-image editing.

### Benchmark precisions and backends

For each selected precision, the benchmark runs eager execution, `torch.compile`,
and every default backend from the installed AI Tune version.

```bash
python deploy/check_precision_backends.py --list-backends
python deploy/check_precision_backends.py \
  --precisions bf16 fp16 fp8 fp4 \
  --artifact-dir /artifacts/matrix --output-dir /results \
  --benchmark-warmup 3 --benchmark-requests 30
```

Omit `--precisions` to try all four precisions. For each AI Tune candidate,
the matrix runs `tune_flux.py --backend <ID>`,
then starts the worker with that artifact. The eager and `torch_compile`
baselines start directly. Each case gets a fresh worker, frontend, and compiler
caches. Use `--compiler-cache warm` to reuse compiler caches.

The benchmark sends serial HTTP generation requests with fixed prompts and seeds
and checks the returned image sizes. It measures startup to model registration,
worker generation time, full-response HTTP latency, and images per second.
`Mean worker generation (ms)` in the table and `mean_worker_generation_ms`
in JSON average the worker timings before image encoding. Generation time,
HTTP latency, and throughput exclude startup and warmup. Use `--size` and
`--steps` to change the workload.

After each precision finishes, the benchmark prints the results for all cases
completed so far. At the end, it prints one table per metric, with precisions
in rows and backends in columns. A `--` marks a missing measurement.

Each run writes a comparison table (`results.md`) and machine-readable
`results.json` under the output directory. Per-case directories hold process
logs and request timings. Each tuned artifact under
`<artifact-dir>/<run>/<precision>-<backend>/` can be served directly.
Unsupported precisions are skipped. Failed builds and image mismatches are
reported per case, and the matrix continues. A published artifact with a
validation failure still gets benchmarked. Use `--benchmark-requests 0` to run
only the tuning stage and skip the two untuned baselines.

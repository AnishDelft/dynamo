# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Measure client-visible image generation through a running Dynamo frontend.

The matrix runner uses this client to wait for model registration, send
repeatable warmup and measured requests, and check the returned images.
Latency covers the complete HTTP response. Throughput uses the interval from
the first measured request to the last measured response. The worker log
provides generation time before image encoding for those same requests.
"""

import base64
import io
import json
import math
import re
import statistics
import time
import urllib.error
import urllib.request

PROMPTS = (
    "A red fox in a sunny alpine meadow",
    "A blue ceramic teapot on a wooden table",
    "A lighthouse on a rocky coast at sunrise",
)


def _statistics(values):
    """Summarize seconds, using nearest-rank percentiles (also for small runs)."""
    ordered = sorted(values)
    return {
        "mean": statistics.fmean(values),
        "p50": ordered[math.ceil(0.50 * len(ordered)) - 1],
        "p95": ordered[math.ceil(0.95 * len(ordered)) - 1],
    }


def _request(url, payload, timeout):
    """Return parsed JSON and full-response HTTP timing; bypass local proxies."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    with opener.open(request, timeout=timeout) as response:
        body = response.read()
    finished = time.perf_counter()
    return json.loads(body), started, finished


def _check_image(response, size):
    from PIL import Image

    images = response.get("data", [])
    if len(images) != 1:
        raise RuntimeError("Expected exactly one image in the HTTP response")
    data = base64.b64decode(images[0]["b64_json"], validate=True)
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        if image.size != tuple(int(side) for side in size.lower().split("x")):
            raise RuntimeError("HTTP response image has an incorrect size")


def wait_for_model(url, model, processes, deadline):
    """Wait for model registration, raising if a process exits or time runs out."""
    while time.monotonic() < deadline:
        for process in processes:
            if process.poll() is not None:
                raise RuntimeError(
                    f"{process.args} exited with code {process.returncode}"
                )
        try:
            response, _, _ = _request(url + "/v1/models", None, 2)
            if any(item["id"] == model for item in response.get("data", [])):
                return
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(0.25)
    raise TimeoutError("Timed out waiting for model registration")


def mean_worker_generation_ms(log, warmup, measured):
    """Average the serial text-to-image worker timings after the warmup requests."""
    pattern = re.compile(r"create_image\(t2i\) done in (\d+\.\d+) ms$")
    with log.open() as stream:
        times = [float(match[1]) for line in stream if (match := pattern.search(line))]
    if len(times) != warmup + measured:
        raise ValueError(
            f"Expected {warmup + measured} worker generation timings in {log}, "
            f"found {len(times)}"
        )
    return statistics.fmean(times[warmup:])


def measure(url, model, args, directory, deadline):
    """Log each request and return latency and throughput for measured images."""
    latencies = []
    with (directory / "requests.jsonl").open("w") as stream:
        for iteration in range(args.benchmark_warmup + args.benchmark_requests):
            warmup = iteration < args.benchmark_warmup
            index = iteration if warmup else iteration - args.benchmark_warmup
            payload = {
                "model": model,
                "prompt": PROMPTS[index % len(PROMPTS)],
                "size": args.size,
                "n": 1,
                "response_format": "b64_json",
                "nvext": {
                    "num_inference_steps": args.steps,
                    "guidance_scale": 1.0,
                    "seed": 42 + index,
                },
            }
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Benchmark exceeded its time limit")
            response, sent, received = _request(
                url + "/v1/images/generations",
                payload,
                min(args.request_timeout, remaining),
            )
            _check_image(response, args.size)
            latency = received - sent
            print(
                json.dumps({"index": index, "warmup": warmup, "latency_s": latency}),
                file=stream,
                flush=True,
            )
            if iteration == args.benchmark_warmup:
                start = sent
            if not warmup:
                latencies.append(latency)
    return {
        "latency_s": _statistics(latencies),
        "throughput_images_s": len(latencies) / (received - start),
        "completed_requests": len(latencies),
    }

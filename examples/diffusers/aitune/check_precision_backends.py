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
"""Benchmark FLUX serving backends through the Dynamo HTTP API.

For each supported precision in the requested matrix, run eager inference,
torch.compile, and every default AI Tune candidate. Each tuned case builds
its artifact offline before a fresh worker loads it. The run directory holds
per-case logs, raw JSON results, and a Markdown table of startup time,
worker generation time, HTTP latency, throughput, and image-validation status.
"""

import argparse
import os
import signal
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from flux_artifacts import environment, read_manifest, write_json
from flux_benchmark import mean_worker_generation_ms, measure, wait_for_model
from tune_flux import DEFAULT_MIN_SSIM

SCRIPTS = Path(__file__).resolve().parent
PRECISIONS = ("bf16", "fp16", "fp8", "fp4")


@contextmanager
def launch(command, log, env):
    """Yield a running child, log its output, and stop its process group on exit."""
    with log.open("w") as stream:
        child = subprocess.Popen(
            [sys.executable, *command],
            env=env,
            start_new_session=True,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
        try:
            yield child
        finally:
            try:
                os.killpg(child.pid, signal.SIGTERM)
                child.wait(timeout=10)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                pass
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()


def run_case(args, case, artifact, row):
    """Run one precision/backend pair and add its measurements to the result row.

    AI Tune cases save a checkpoint under artifact and record its image checks.
    When measured requests are enabled, launch the worker and frontend, time
    model registration, and send the HTTP workload. Write logs under case.
    """
    from flux_precision import DEFAULT_MODEL

    precision, backend = row["precision"], row["backend"]
    env = {
        **os.environ,
        "DYN_NAMESPACE": "flux-bench-" + case.parent.name.replace(".", "-").lower(),
        "DYN_FILE_KV": str(case / "discovery"),
        "DYN_DISCOVERY_BACKEND": "file",
        "DYN_EVENT_PLANE": "zmq",
        "DYN_SYSTEM_PORT": "-1",
        "PYTHONUNBUFFERED": "1",
    }

    def phase_env(phase):
        if args.compiler_cache == "warm":
            return env
        return {
            **env,
            "TORCHINDUCTOR_CACHE_DIR": str(case / phase / "inductor"),
            "TRITON_CACHE_DIR": str(case / phase / "triton"),
        }

    deadline = time.monotonic() + args.timeout
    worker = [
        SCRIPTS / "flux_image_worker.py",
        "--precision",
        precision,
        "--default-size",
        args.size,
        "--default-num-inference-steps",
        str(args.steps),
    ]
    if backend == "eager":
        worker.append("--eager")
    elif backend == "torch_compile":
        worker.append("--torch-compile")
    else:
        tuner = [
            SCRIPTS / "tune_flux.py",
            "--precision",
            precision,
            "--backend",
            backend,
            "--artifact-dir",
            artifact,
            "--size",
            args.size,
            "--steps",
            str(args.steps),
            "--min-ssim",
            str(args.min_ssim),
        ]
        with launch(tuner, case / "tune.log", phase_env("tune")) as child:
            code = child.wait(timeout=args.timeout)
        # Each case has a fresh artifact directory. A validation mismatch publishes
        # the artifact and exits 1 so the matrix can still measure it.
        if code not in (0, 1) or not (artifact / "manifest.json").is_file():
            raise RuntimeError(f"Tuning exited with code {code}. See tune.log")
        manifest = read_manifest(artifact)
        row.update(
            artifact_dir=str(artifact),
            validation=manifest["validation"],
            tuning_seconds=manifest["tuning_seconds"],
        )
        worker.extend(["--artifact-dir", artifact])

    if not args.benchmark_requests:
        return
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    frontend = [
        "-m",
        "dynamo.frontend",
        "--http-host",
        "127.0.0.1",
        "--http-port",
        str(port),
        "--discovery-backend",
        "file",
        "--request-plane",
        "tcp",
        "--event-plane",
        "zmq",
    ]
    url = f"http://127.0.0.1:{port}"
    started = time.monotonic()
    with launch(worker, case / "serve.log", phase_env("serve")) as server, launch(
        frontend, case / "frontend.log", env
    ) as http:
        wait_for_model(url, DEFAULT_MODEL, (server, http), deadline)
        row["startup_seconds"] = time.monotonic() - started
        row.update(measure(url, DEFAULT_MODEL, args, case, deadline))
    row["mean_worker_generation_ms"] = mean_worker_generation_ms(
        case / "serve.log", args.benchmark_warmup, row["completed_requests"]
    )


def _metric_cells(row, *, include_details=False):
    def number(value, scale=1):
        return "--" if value is None else f"{value * scale:.3f}"

    latency = row.get("latency_s", {})
    cells = {
        "Startup (s)": number(row.get("startup_seconds")),
        "Mean worker generation (ms)": number(row.get("mean_worker_generation_ms")),
        "Mean HTTP (ms)": number(latency.get("mean"), 1000),
        "P95 HTTP (ms)": number(latency.get("p95"), 1000),
        "Images/s": number(row.get("throughput_images_s")),
    }
    if include_details:
        cells["Tuning (s)"] = number(row.get("tuning_seconds"))
        cells["P50 HTTP (ms)"] = number(latency.get("p50"), 1000)
        cells["Completed requests"] = str(row.get("completed_requests", "--"))
    return cells


def _markdown_table(headers, rows, text_columns):
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("|" + "---|" * text_columns + "---:|" * (len(headers) - text_columns))
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def save_results(directory, metadata, rows):
    """Save the rows as JSON and Markdown and return the Markdown table."""
    write_json(directory / "results.json", {"environment": metadata, "results": rows})
    headers = ["Precision", "Backend", "Validation", "Status", *_metric_cells({})]
    cells = [
        [
            row["precision"],
            metadata["backends"][row["backend"]],
            row.get("validation", "--"),
            row["status"],
            *_metric_cells(row).values(),
        ]
        for row in rows
    ]
    table = _markdown_table(headers, cells, text_columns=4)
    (directory / "results.md").write_text(table + "\n")
    return table


def _print_metric_tables(rows, backends):
    by_precision = {}
    for row in rows:
        cases = by_precision.setdefault(row["precision"], {})
        cases[row["backend"]] = _metric_cells(row, include_details=True)

    for metric in _metric_cells({}, include_details=True):
        cells = [
            [precision, *(cases[backend][metric] for backend in backends)]
            for precision, cases in by_precision.items()
        ]
        print(f"\n### {metric}\n")
        print(_markdown_table(["Precision", *backends.values()], cells, text_columns=1))


def main():
    """List the installed backends or run the matrix and return its exit status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("precision-results"))
    parser.add_argument("--artifact-dir", type=Path, default=Path("flux-artifacts"))
    parser.add_argument("--compiler-cache", choices=("cold", "warm"), default="cold")
    parser.add_argument(
        "--precisions", nargs="+", choices=PRECISIONS, default=PRECISIONS
    )
    parser.add_argument("--list-backends", action="store_true")
    parser.add_argument("--size", default="1024x1024")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--min-ssim", type=float, default=DEFAULT_MIN_SSIM)
    parser.add_argument(
        "--benchmark-requests",
        type=int,
        default=10,
        help="Measured requests (0 for tune only)",
    )
    parser.add_argument("--benchmark-warmup", type=int, default=2)
    parser.add_argument("--request-timeout", type=int, default=120)
    parser.add_argument(
        "--timeout", type=int, default=1800, help="Seconds per combination"
    )
    args = parser.parse_args()
    if not 0 <= args.min_ssim <= 1 or not 1 <= args.steps <= 50:
        parser.error("Expected --min-ssim in [0, 1] and --steps in [1, 50]")
    if (
        min(args.benchmark_requests, args.benchmark_warmup) < 0
        or min(args.timeout, args.request_timeout) <= 0
    ):
        parser.error("Request counts must be nonnegative and timeouts positive")

    from flux_aitune import default_backends
    from flux_precision import (
        DEFAULT_MAX_IMAGE_SIDE,
        check_precision_support,
        parse_size,
    )

    try:
        parse_size(args.size, DEFAULT_MAX_IMAGE_SIDE)
    except ValueError as error:
        parser.error(str(error))
    backends = {"eager": "Eager", "torch_compile": "torch.compile"}
    for index, backend in enumerate(default_backends(), 1):
        backends[str(index)] = backend.describe()
    if args.list_backends:
        for key, name in backends.items():
            print(f"{key}: {name}")
        return 0

    directory = args.output_dir.resolve() / datetime.now(UTC).strftime(
        "%Y%m%dT%H%M%S.%fZ"
    )
    directory.mkdir(parents=True)
    metadata = {
        **environment(),
        "backends": backends,
        "size": args.size,
        "steps": args.steps,
        "compiler_cache": args.compiler_cache,
        "warmup": args.benchmark_warmup,
        "requests": args.benchmark_requests,
        "min_ssim": args.min_ssim,
    }
    rows = []
    for precision in dict.fromkeys(args.precisions):
        try:
            check_precision_support(precision)
            unsupported = None
        except ValueError as error:
            unsupported = str(error)
        for backend_id, backend_name in backends.items():
            case = directory / f"{precision}-{backend_id}"
            case.mkdir()
            row = {"precision": precision, "backend": backend_id}
            rows.append(row)
            print(f"{case}: {backend_name}", flush=True)
            try:
                if unsupported:
                    row.update(status="SKIP", reason=unsupported)
                elif not args.benchmark_requests and backend_id in (
                    "eager",
                    "torch_compile",
                ):
                    row.update(status="SKIP", reason="Tune-only run")
                else:
                    artifact = args.artifact_dir.resolve() / directory.name / case.name
                    run_case(args, case, artifact, row)
                    row["status"] = row.get("validation", "PASS")
            except Exception as error:
                row.update(status="FAIL", error=str(error))
                print(f"Failed: {error}", file=sys.stderr)
            except KeyboardInterrupt:
                row["status"] = "INTERRUPTED"
                save_results(directory, metadata, rows)
                return 130
            table = save_results(directory, metadata, rows)
        print(f"\nResults through {precision.upper()}\n\n{table}", flush=True)
    _print_metric_tables(rows, backends)
    return int(any(row["status"] == "FAIL" for row in rows))


if __name__ == "__main__":
    sys.exit(main())

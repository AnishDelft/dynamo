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
"""Tune a FLUX transformer offline and publish its checkpoint for serving.

This CLI loads the model at the requested precision and records the tuning
workload. Each attempt uses a separate run directory. Once the checkpoint is
saved, the CLI publishes its manifest, including the image-validation results,
for the worker to read at startup. The benchmark invokes the same command for
each AI Tune candidate.
"""

import argparse
import logging
import os
import time
import uuid
from pathlib import Path

from flux_artifacts import save_artifact, write_json

logger = logging.getLogger(__name__)
DEFAULT_MIN_SSIM = 0.8


def main():
    """Tune and save a new artifact, returning 1 if any image fails validation."""
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifact-dir", type=Path, help="Default: flux-artifacts/<precision>"
    )
    parser.add_argument(
        "--precision", choices=("bf16", "fp16", "fp8", "fp4", "nvfp4"), default="bf16"
    )
    parser.add_argument("--model")
    parser.add_argument("--size", default="1024x1024")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--max-image-side", type=int, default=2048)
    parser.add_argument(
        "--min-ssim",
        type=float,
        default=DEFAULT_MIN_SSIM,
        help="Minimum RGB SSIM for image agreement (default: %(default)s)",
    )
    parser.add_argument(
        "--backend",
        type=int,
        help="Optional default-candidate ID from check_precision_backends.py --list-backends",
    )
    args = parser.parse_args()
    if not 0 <= args.min_ssim <= 1:
        parser.error("--min-ssim must be between 0 and 1")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    precision = "fp4" if args.precision == "nvfp4" else args.precision
    from flux_precision import (
        DEFAULT_GUIDANCE_SCALE,
        DEFAULT_MAX_NUM_INFERENCE_STEPS,
        DEFAULT_MODEL,
        SIZE_MULTIPLE,
        load_pipeline,
        parse_size,
    )

    model = args.model or DEFAULT_MODEL
    if not 1 <= args.steps <= DEFAULT_MAX_NUM_INFERENCE_STEPS:
        parser.error(f"--steps must be between 1 and {DEFAULT_MAX_NUM_INFERENCE_STEPS}")
    width, height = parse_size(args.size, args.max_image_side)
    directory = (args.artifact_dir or Path("flux-artifacts") / precision).resolve()
    run = directory / "runs" / uuid.uuid4().hex
    run.mkdir(parents=True)
    os.environ["AITUNE_CACHE_DIR"] = str(run / "build")
    from flux_aitune import make_strategy, tune_transformer

    strategy = make_strategy(args.backend)
    pipe = load_pipeline(model, precision)
    checks = tune_transformer(
        pipe,
        width=width,
        height=height,
        steps=args.steps,
        guidance_scale=DEFAULT_GUIDANCE_SCALE,
        size_multiple=SIZE_MULTIPLE,
        max_image_side=args.max_image_side,
        output_dir=run,
        strategy=strategy,
        min_ssim=args.min_ssim,
    )
    manifest = save_artifact(
        pipe,
        directory,
        run,
        {
            "model": model,
            "precision": precision,
            "workload": {
                "size": args.size,
                "steps": args.steps,
                "max_image_side": args.max_image_side,
            },
            **checks,
        },
    )
    manifest["tuning_seconds"] = time.perf_counter() - started
    write_json(directory / "manifest.json", manifest)
    logger.info("Saved %s to %s", manifest["backends"], directory)
    return int(checks["validation"] == "FAIL")


if __name__ == "__main__":
    raise SystemExit(main())

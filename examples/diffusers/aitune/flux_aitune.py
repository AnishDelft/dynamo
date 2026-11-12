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
"""Optimize a FLUX transformer's inference backend with AI Tune.

The offline tuner records generation and reference-image editing on the eager
pipeline, then lets AI Tune profile candidate backends on those samples.
After selection, it saves paired eager and tuned images and returns SSIM
scores for generation, editing, and a held-out prompt for the artifact manifest.
"""

import logging

import aitune.torch as ait
import numpy as np
import torch
from aitune.torch.task.profiling import ProfilingConfig
from flux_artifacts import selected_backends
from flux_precision import _contiguous_inputs
from skimage.metrics import structural_similarity

logger = logging.getLogger(__name__)


def default_backends():
    """Return AI Tune's default candidates in the order used for benchmark IDs."""
    # AI Tune 0.6.0 exposes the resolved candidate list through this property.
    return ait.MinLatencyStrategy()._backends


def make_strategy(backend_id: int | None):
    """Build a batch-one latency strategy for all defaults or one 1-based backend ID."""
    backends = None
    if backend_id is not None:
        candidates = default_backends()
        if not 1 <= backend_id <= len(candidates):
            raise ValueError(f"Unknown default backend ID: {backend_id}")
        backends = [candidates[backend_id - 1]]
    return ait.MinLatencyStrategy(
        backends=backends,
        profiling_config=ProfilingConfig(batch_sizes=[1], batching=False),
    ).enable_performance_validation("diagnostic")


def tune_transformer(
    pipe,
    *,
    width: int,
    height: int,
    steps: int,
    guidance_scale: float,
    max_image_side: int,
    size_multiple: int,
    output_dir,
    min_ssim: float,
    strategy,
) -> dict:
    """Record generation and editing, tune the transformer, then compare images."""

    def generate(prompt, *, image=None, seed=42):
        return pipe(
            prompt=prompt,
            image=image,
            width=width,
            height=height,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            generator=torch.Generator("cuda").manual_seed(seed),
        ).images[0]

    generation = {"prompt": "A red fox in a sunny alpine meadow"}
    reference = generate(**generation)
    editing = {
        "prompt": "Turn this image into a watercolor painting",
        "image": reference,
    }
    held_out = {"prompt": "A blue ceramic teapot on a wooden table", "seed": 123}
    # Pair each request with its eager output before replacing the transformer.
    validation_cases = [
        ("generation", generation, reference),
        ("editing", editing, generate(**editing)),
        ("held-out", held_out, generate(**held_out)),
    ]

    # One packed token per 16x16 pixels; editing concatenates image and reference.
    # Explicit bounds let AoT artifacts serve the worker's existing size range.
    image_tokens = ait.DynamicDim(
        "image_tokens",
        min=1,
        opt=(width // size_multiple) * (height // size_multiple),
        max=2 * (max_image_side // size_multiple) ** 2,
    )
    # Keep all denoising samples, including both generation and editing shapes.
    ait.config.max_num_samples_stored = 2 * steps
    pipe.transformer.register_forward_pre_hook(_contiguous_inputs, with_kwargs=True)
    config = pipe.transformer.config
    pipe.transformer = ait.Module(
        pipe.transformer,
        name="transformer",
        strategy=strategy,
        dynamic_shapes={
            "hidden_states": (1, image_tokens, config.in_channels),
            "img_ids": (1, image_tokens, len(config.axes_dims_rope)),
        },
    )

    def record_workload():
        generate(**generation)
        generate(**editing)

    ait.tune(record_workload, [{}], batch_sizes=[1], ignore_failing_modules=False)
    selected_backends(pipe.transformer)  # Reject eager fallback before image checks.
    scores = {}
    errors = []
    for label, request, expected in validation_cases:
        actual = generate(**request)
        actual.save(output_dir / f"{label}.png")
        expected.save(output_dir / f"{label}-eager.png")
        score = _image_ssim(actual, expected)
        scores[label] = score
        if score < min_ssim:
            message = f"SSIM {score:.6f} below {min_ssim:.6f}"
            errors.append({"case": label, "error": message})
            logger.warning("%s: %s", label, message)

    return {
        "validation": "FAIL" if errors else "PASS",
        "image_validation": {"metric": "ssim", "threshold": min_ssim, "scores": scores},
        "validation_errors": errors,
    }


def _image_ssim(actual, expected) -> float:
    """Return mean RGB SSIM against the same-seed, same-precision eager image.

    Use an 11-pixel Gaussian window (sigma 1.5), population covariance, and
    explicit range 1 for normalized pixels. Average the three channel scores.
    This measures image agreement, not prompt adherence or overall quality.
    Invalid images raise RuntimeError before scoring.
    """
    actual = np.asarray(actual, dtype=np.float32) / 255.0
    expected = np.asarray(expected, dtype=np.float32) / 255.0
    if (
        actual.shape != expected.shape
        or actual.ndim != 3
        or actual.shape[-1] != 3
        or min(actual.shape[:2]) < 11
        or not np.isfinite(actual).all()
        or not np.isfinite(expected).all()
    ):
        raise RuntimeError("SSIM requires matching, finite RGB images at least 11x11")
    score = float(
        structural_similarity(
            expected,
            actual,
            data_range=1.0,
            channel_axis=-1,
            gaussian_weights=True,
            sigma=1.5,
            use_sample_covariance=False,
        )
    )
    if not np.isfinite(score):
        raise RuntimeError("Nonfinite SSIM from the selected transformer backend")
    return score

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
"""Load and configure the FLUX.2-klein pipeline shared by the tuner and worker.

The text encoder and VAE use BF16. The transformer can use BF16, FP16 with
casts at the pipeline boundary, or calibrated FP8 or NVFP4 checkpoints.
This module also defines the image-size constraints and the tensor hooks that
keep transformer inputs compatible across tuning and serving.
"""

import logging

import torch
from torch.utils._pytree import tree_map

logger = logging.getLogger(__name__)
DEFAULT_MODEL = "black-forest-labs/FLUX.2-klein-4B"
NVFP4_REPO = "black-forest-labs/FLUX.2-klein-4b-nvfp4"
NVFP4_FILE = "flux-2-klein-4b-nvfp4.safetensors"
FP8_REPO = "black-forest-labs/FLUX.2-klein-4b-fp8"
FP8_FILE = "flux-2-klein-4b-fp8.safetensors"
DEFAULT_SIZE = "1024x1024"
DEFAULT_NUM_INFERENCE_STEPS = 4
DEFAULT_GUIDANCE_SCALE = 1.0
DEFAULT_MAX_IMAGE_SIDE = 2048
DEFAULT_MAX_NUM_INFERENCE_STEPS = 50
# Flux2 packs 2x2 latent patches on an 8x VAE, so sides must be multiples of 16.
SIZE_MULTIPLE = 16
PRECISIONS = ("bf16", "fp16", "fp8", "fp4", "nvfp4")


@torch.library.custom_op(
    "dynamo_flux::layer_norm", mutates_args=(), device_types="cuda"
)
def _layer_norm(
    x: torch.Tensor,
    shape: list[int],
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    return torch.nn.functional.layer_norm(x, shape, weight, bias, eps)


@_layer_norm.register_fake
def _layer_norm_fake(x, shape, weight, bias, eps):
    return x.new_empty(x.shape)


@torch.library.custom_op("dynamo_flux::rms_norm", mutates_args=(), device_types="cuda")
def _rms_norm(
    x: torch.Tensor, shape: list[int], weight: torch.Tensor | None, eps: float | None
) -> torch.Tensor:
    return torch.nn.functional.rms_norm(x, shape, weight, eps)


@_rms_norm.register_fake
def _rms_norm_fake(x, shape, weight, eps):
    return x.new_empty(x.shape)


class _NativeNorm(torch.nn.Module):
    """Keep native normalization arithmetic at the quantization boundary.

    Compiler reduction/decomposition differences can change FP8/FP4 rounding
    decisions. Preserve the original CUDA normalization, including its weights,
    while allowing compilation of the surrounding transformer graph.
    """

    def __init__(self, norm):
        """Reuse the source normalization parameters in the native CUDA operation."""
        super().__init__()
        self.weight = norm.weight
        self.is_rms = isinstance(norm, torch.nn.RMSNorm)
        self.bias = None if self.is_rms else norm.bias
        self.shape = list(norm.normalized_shape)
        self.eps = norm.eps

    def forward(self, x):
        """Apply the original RMSNorm or LayerNorm to the input tensor."""
        if self.is_rms:
            return _rms_norm(x, self.shape, self.weight, self.eps)
        return _layer_norm(x, self.shape, self.weight, self.bias, self.eps)


def check_precision_support(precision: str) -> None:
    """Check FP8/NVFP4 support on the current CUDA device before loading weights.

    ``precision`` must be one of ``PRECISIONS`` (validated by the worker CLI).
    Raise ``ValueError`` for FP8 below compute capability 8.9 or NVFP4 below
    10.0. ``fp4`` and ``nvfp4`` are aliases. BF16 and FP16 need no additional
    quantization check here; the pipeline still requires BF16-capable hardware.
    """
    if precision in ("fp4", "nvfp4"):
        if torch.cuda.get_device_capability()[0] < 10:
            raise ValueError(
                "FP4/NVFP4 requires a Blackwell GPU (compute capability 10.0+)"
            )
    elif precision == "fp8" and torch.cuda.get_device_capability() < (8, 9):
        raise ValueError("FP8 requires an Ada or newer GPU (compute capability 8.9+)")


def _contiguous_inputs(_module, args, kwargs):
    """Give exported graphs consistent tensor strides for generation and editing."""
    # Generation uses strided latents; editing concatenates contiguous latents.
    # AoT artifacts assume the strides seen during export. Normalize outside the
    # exported graph, both while recording and when calling the tuned module.
    args = tuple(
        value.contiguous() if torch.is_tensor(value) else value for value in args
    )
    kwargs = {
        name: value.contiguous() if torch.is_tensor(value) else value
        for name, value in kwargs.items()
    }
    return args, kwargs


def _cast_floating(value, dtype):
    """Cast floating tensors in a nested value, preserving integer tensors."""
    return tree_map(
        lambda tensor: (
            tensor.to(dtype=dtype)
            if isinstance(tensor, torch.Tensor) and tensor.is_floating_point()
            else tensor
        ),
        value,
    )


def _fp16_inputs(_module, args, kwargs):
    return _cast_floating(args, torch.float16), _cast_floating(kwargs, torch.float16)


def _bf16_output(_module, _args, output):
    return _cast_floating(output, torch.bfloat16)


def prepare_transformer(transformer, precision: str) -> None:
    """Configure the loaded FLUX transformer in place before tuning or serving.

    FP16 converts weights and installs hooks to keep the BF16 pipeline boundary.
    The worker loads BF16, FP8 and NVFP4 weights directly. Quantized transformers
    retain native normalization kernels to preserve their calibration inputs
    when compiled. The text encoder and VAE are not modified.

    Call once after moving the pipeline to CUDA and checking hardware support.
    Precision is independent of backend selection, so eager fallback preserves
    these changes.
    """
    if precision == "fp16":
        transformer.to(dtype=torch.float16)
        # The text encoder, scheduler, and VAE keep their BF16 interface. These
        # hooks also surround the tuned backend and the eager fallback.
        transformer.register_forward_pre_hook(_fp16_inputs, with_kwargs=True)
        transformer.register_forward_hook(_bf16_output)
    elif precision in ("fp8", "fp4", "nvfp4"):
        for name, module in list(transformer.named_modules()):
            if isinstance(module, (torch.nn.LayerNorm, torch.nn.RMSNorm)):
                transformer.set_submodule(name, _NativeNorm(module))
    logger.info("Transformer precision: %s", precision)


def load_pipeline(model: str, precision: str):
    """Load the original pipeline at the requested precision, without compiling."""
    from diffusers import Flux2KleinPipeline

    check_precision_support(precision)
    if precision in ("fp8", "fp4", "nvfp4"):
        # Load calibrated quantized weights; text encoder and VAE stay BF16.
        from huggingface_hub import hf_hub_download

        if precision == "fp8":
            from fp8_loader import build_fp8_transformer

            logger.info("Loading FP8 transformer from %s", FP8_REPO)
            checkpoint = hf_hub_download(FP8_REPO, FP8_FILE)
            transformer = build_fp8_transformer(checkpoint, model)
        else:
            from nvfp4_loader import build_nvfp4_transformer

            logger.info("Loading NVFP4 transformer from %s", NVFP4_REPO)
            checkpoint = hf_hub_download(NVFP4_REPO, NVFP4_FILE)
            transformer = build_nvfp4_transformer(checkpoint, model)
        pipe = Flux2KleinPipeline.from_pretrained(
            model, transformer=transformer, torch_dtype=torch.bfloat16
        )
    else:
        logger.info("Loading %s", model)
        pipe = Flux2KleinPipeline.from_pretrained(model, torch_dtype=torch.bfloat16)
    pipe = pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    prepare_transformer(pipe.transformer, precision)

    return pipe


def parse_size(raw: str, max_image_side: int) -> tuple[int, int]:
    """Parse WxH in pixels and check both sides against FLUX size constraints."""
    try:
        width_str, height_str = raw.lower().split("x", 1)
        width, height = int(width_str), int(height_str)
    except ValueError as exc:
        raise ValueError(f"Invalid size '{raw}', expected WxH") from exc
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid size '{raw}', must be positive")
    if width % SIZE_MULTIPLE or height % SIZE_MULTIPLE:
        raise ValueError(
            f"Invalid size '{raw}', sides must be multiples of {SIZE_MULTIPLE}"
        )
    if max(width, height) > max_image_side:
        raise ValueError(f"Invalid size '{raw}', exceeds maximum side {max_image_side}")
    return width, height

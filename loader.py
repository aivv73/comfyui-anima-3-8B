from __future__ import annotations

import logging
import os

import safetensors.torch
import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.model_management
import comfy.ops
import comfy.sd
import comfy.utils
from comfy.supported_models_base import ClipTarget
import folder_paths

from .text_encoder import AnimaQwen35Tokenizer, text_encoder_factory

logger = logging.getLogger(__name__)


def _make_qwen35_fp8_ops(compute_dtype: torch.dtype):
    """Build custom ops that keep FP8 linear weights as 1-byte tensors on GPU and embed_tokens on CPU.

    Reduces Qwen3.5-4B GPU footprint from ~7.9 GB (BF16) to ~3.35 GB so it fits
    on 6–8 GB GPUs (and stays resident alongside BF16 DiT on 16 GB GPUs).
    FP8 linear/conv weights are cast on the fly to ``input.dtype`` (``float32``
    in ``raw_hidden_states``, matching upstream precision), while non-FP8 weights
    and embedding fallbacks use ``compute_dtype`` (BF16 on Ampere+, FP32 on
    Turing/Pascal without native BF16).
    """

    class _Qwen35FP8Ops(comfy.ops.disable_weight_init):
        class Linear(comfy.ops.disable_weight_init.Linear):
            def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
                weight_key = prefix + "weight"
                bias_key = prefix + "bias"
                if weight_key in state_dict:
                    w = state_dict.pop(weight_key)
                    self.weight = nn.Parameter(w, requires_grad=False)
                if bias_key in state_dict:
                    b = state_dict.pop(bias_key)
                    self.bias = nn.Parameter(b, requires_grad=False)

            def forward(self, input):
                w = self.weight.to(device=input.device, dtype=input.dtype)
                b = self.bias.to(device=input.device, dtype=input.dtype) if self.bias is not None else None
                return F.linear(input, w, b)

        class Conv1d(comfy.ops.disable_weight_init.Conv1d):
            def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
                weight_key = prefix + "weight"
                bias_key = prefix + "bias"
                if weight_key in state_dict:
                    self.weight = nn.Parameter(state_dict.pop(weight_key), requires_grad=False)
                if bias_key in state_dict:
                    self.bias = nn.Parameter(state_dict.pop(bias_key), requires_grad=False)

            def forward(self, input):
                w = self.weight.to(device=input.device, dtype=input.dtype)
                b = self.bias.to(device=input.device, dtype=input.dtype) if self.bias is not None else None
                return F.conv1d(input, w, b, self.stride, self.padding, self.dilation, self.groups)

        class Embedding(comfy.ops.disable_weight_init.Embedding):
            def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
                weight_key = prefix + "weight"
                if weight_key in state_dict:
                    self.weight = nn.Parameter(state_dict.pop(weight_key).cpu(), requires_grad=False)

            def _apply(self, fn, recurse=True):
                # Keep the 1.27 GB vocab embedding table on CPU so the 32 transformer layers fit in 6 GB VRAM.
                return self

            def forward(self, input, out_dtype=None):
                out = F.embedding(input.cpu(), self.weight)
                return out.to(device=input.device, dtype=out_dtype or compute_dtype)

    return _Qwen35FP8Ops


def _should_use_gpu_fp8(state_dict, quantization) -> bool:
    device = comfy.model_management.get_torch_device()
    if device.type != "cuda":
        return False
    if quantization is not None:
        return False
    has_fp8 = any(t.dtype == torch.float8_e4m3fn for t in state_dict.values())
    if not has_fp8:
        return False
    if any(k.endswith((".weight_scale", ".scale_weight", ".input_scale", ".scale_input")) for k in state_dict):
        return False
    total_vram = comfy.model_management.get_total_memory(device)
    return total_vram >= 5 * 1024 * 1024 * 1024


def _gpu_fp8_compute_dtype(device: torch.device) -> torch.dtype:
    return torch.bfloat16 if comfy.model_management.should_use_bf16(device) else torch.float32


class AnimaQwen35Loader:
    @classmethod
    def INPUT_TYPES(cls):
        def is_qwen35_4b(name):
            filename = str(name).replace("\\", "/").rsplit("/", 1)[-1].lower()
            markers = ("qwen35_4b", "qwen3.5-4b", "qwen3_5_4b")
            return filename.endswith(".safetensors") and any(
                marker in filename for marker in markers
            )

        candidates = sorted({
            name for name in folder_paths.get_filename_list("text_encoders")
            if is_qwen35_4b(name)
        })
        preferred = "qwen35_4b.safetensors"
        if preferred in candidates:
            candidates.remove(preferred)
            candidates.insert(0, preferred)
        if not candidates:
            candidates = [preferred]
        return {"required": {"qwen35_model": (candidates,)}}

    RETURN_TYPES = ("CLIP",)
    FUNCTION = "load_clip"
    CATEGORY = "loaders/Anima"
    TITLE = "Load Qwen3.5 4B (Anima)"
    DESCRIPTION = "Loads the Qwen3.5 4B text encoder used by the Anima adapter."

    def load_clip(self, qwen35_model):
        clip_path = folder_paths.get_full_path("text_encoders", qwen35_model)
        if clip_path is None or not os.path.isfile(clip_path):
            raise FileNotFoundError(f"Qwen3.5 text encoder not found: {qwen35_model}")

        state_dict = safetensors.torch.load_file(clip_path)
        quantization = comfy.utils.detect_layer_quantization(state_dict, "")
        use_gpu_fp8 = _should_use_gpu_fp8(state_dict, quantization)
        gpu_dev = comfy.model_management.get_torch_device() if use_gpu_fp8 else None
        compute_dtype = _gpu_fp8_compute_dtype(gpu_dev) if use_gpu_fp8 else None
        detection = {}
        for key in (
            "model.norm.weight",
            "model.layers.0.input_layernorm.weight",
            "norm.1.weight",
            "layers.0.input_layernorm.weight",
        ):
            if key in state_dict:
                detection["dtype_llama"] = compute_dtype if use_gpu_fp8 else state_dict[key].dtype
                break
        if quantization is not None:
            detection["llama_quantization_metadata"] = quantization
        if use_gpu_fp8:
            detection["custom_operations"] = _make_qwen35_fp8_ops(compute_dtype)

        target = ClipTarget(
            AnimaQwen35Tokenizer,
            text_encoder_factory(**detection),
        )
        parameter_count = sum(tensor.numel() for tensor in state_dict.values())
        clip_model_options = {}
        if use_gpu_fp8:
            clip_model_options = {
                "load_device": gpu_dev,
                "offload_device": torch.device("cpu"),
                "initial_device": torch.device("cpu"),
                "dtype": compute_dtype,
            }
        clip = comfy.sd.CLIP(
            target=target,
            state_dict=[state_dict],
            parameters=parameter_count,
            model_options=clip_model_options,
            disable_dynamic=use_gpu_fp8,
        )
        if use_gpu_fp8:
            # Recompute size excluding CPU-pinned embed_tokens so ComfyUI loads all 32 layers onto GPU
            gpu_bytes = sum(
                p.numel() * p.element_size()
                for name, p in clip.cond_stage_model.named_parameters()
                if "embed_tokens" not in name
            )
            clip.patcher.size = gpu_bytes
            logger.info(
                "Loaded Qwen3.5 text encoder in GPU FP8 (%s) mode: %s (%.2f GB GPU + CPU embed)",
                compute_dtype,
                qwen35_model,
                gpu_bytes / (1024 ** 3),
            )
        else:
            logger.info("Loaded Qwen3.5 text encoder: %s", qwen35_model)
        return (clip,)


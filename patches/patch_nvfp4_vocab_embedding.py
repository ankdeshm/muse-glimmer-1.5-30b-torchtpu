#!/usr/bin/env python3
"""Patch vllm_torchtpu modelopt_mixed.py to support NVFP4 / W4A16_NVFP4 on
VocabParallelEmbedding and ParallelLMHead (used by Meta Muse-Glimmer-1.5-30B-NVFP4).

Meta's official Muse-Glimmer-1.5-30B-NVFP4 checkpoint quantizes both
`model.language_model.embed_tokens` and `lm_head` with W4A16_NVFP4 (group_size=16).
Upstream vllm_torchtpu's VllmModelOptMixedConfig raises NotImplementedError for
NVFP4 on VocabParallelEmbedding / ParallelLMHead because TPU has no native FP4
embedding gather kernel.

This patch adds `VllmNvfp4EmbeddingMethod`, which:
  1. Loads the exact checkpoint NVFP4 packed uint8 weights + FP8 E4M3 block-16
     scales + FP32 global scale (weight_scale_2) via VocabParallelEmbedding's
     native sharded weight_loader (preserving TP vocab sharding).
  2. In process_weights_after_loading(), dequantizes the exact NVFP4 values
     chunk-by-chunk to params_dtype (BF16) using vllm_torchtpu's canonical
     `unpack_uint8_to_fp4` + `dequantize_tensor` helpers, preserving the exact
     quantized weights of the official Meta NVFP4 checkpoint bit-for-bit.
  3. Runs forward embedding lookup and LM head projection via vLLM's standard
     UnquantizedEmbeddingMethod.

All 416 Transformer linear projections (156 MLP NVFP4 + 260 Attention W4A16_NVFP4)
remain on TPU's native FP4 quantized_matmul_fp4 kernels unchanged.
"""
from __future__ import annotations

import sys
from pathlib import Path

TARGET = Path(sys.argv[1])
src = TARGET.read_text()

MARKER = "class VllmNvfp4EmbeddingMethod"
NEED_MODELOPT_PATCH = MARKER not in src
if not NEED_MODELOPT_PATCH:
    print(f"Already patched: {TARGET}")

HELPER_CODE = '''

class VllmNvfp4EmbeddingMethod(QuantizeMethodBase):
    """W4A16_NVFP4 loader for VocabParallelEmbedding / ParallelLMHead on TPU.

    Loads packed uint8 E2M1 weights + E4M3 block scales + FP32 global scale,
    dequantizes the exact NVFP4 values to params_dtype (BF16) after loading,
    and delegates embedding() / apply() to UnquantizedEmbeddingMethod.
    """

    supports_pre_processed_weights = True
    requires_device_loading = False

    def __init__(self, group_size: int = 16):
        from vllm.model_executor.layers.vocab_parallel_embedding import (
            UnquantizedEmbeddingMethod,
        )
        self.group_size = group_size
        self._unquant = UnquantizedEmbeddingMethod()

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        from torch.nn import Parameter
        from vllm.model_executor.utils import set_weight_attrs

        layer.params_dtype = params_dtype
        vocab_part = sum(output_partition_sizes)
        weight = Parameter(
            torch.empty(vocab_part, input_size_per_partition // 2, dtype=torch.uint8),
            requires_grad=False,
        )
        set_weight_attrs(weight, {"input_dim": 1, "output_dim": 0})
        set_weight_attrs(weight, extra_weight_attrs)
        layer.register_parameter("weight", weight)

        weight_scale = Parameter(
            torch.empty(
                vocab_part,
                input_size_per_partition // self.group_size,
                dtype=torch.float8_e4m3fn,
            ),
            requires_grad=False,
        )
        set_weight_attrs(weight_scale, {"input_dim": 1, "output_dim": 0})
        set_weight_attrs(weight_scale, extra_weight_attrs)
        layer.register_parameter("weight_scale", weight_scale)

        weight_scale_2 = Parameter(
            torch.ones(1, dtype=torch.float32),
            requires_grad=False,
        )
        set_weight_attrs(weight_scale_2, {"output_dim": None})
        set_weight_attrs(weight_scale_2, extra_weight_attrs)
        layer.register_parameter("weight_scale_2", weight_scale_2)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from torch.nn import Parameter
        from vllm.model_executor.utils import replace_parameter
        from vllm_torchtpu.layers.core.quantization import (
            dequantize_tensor,
            unpack_uint8_to_fp4,
        )

        w_u8 = layer.weight.data
        s_e4m3 = layer.weight_scale.data
        s2 = layer.weight_scale_2.data.to(torch.float32).reshape(1, 1)
        out_dtype = getattr(layer, "params_dtype", torch.bfloat16)

        # Dequantize in row chunks to keep transient peak memory low.
        num_rows = w_u8.shape[0]
        hidden = w_u8.shape[1] * 2
        out = torch.empty((num_rows, hidden), dtype=out_dtype, device=w_u8.device)
        chunk = 16384
        for start in range(0, num_rows, chunk):
            end = min(start + chunk, num_rows)
            sf = s_e4m3[start:end].to(torch.float32) * s2
            dq = dequantize_tensor(
                unpack_uint8_to_fp4(w_u8[start:end]), sf, axis=-1
            )
            out[start:end] = dq.to(out_dtype)

        replace_parameter(layer, "weight", Parameter(out, requires_grad=False))
        if hasattr(layer, "weight_scale"):
            delattr(layer, "weight_scale")
        if hasattr(layer, "weight_scale_2"):
            delattr(layer, "weight_scale_2")

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self._unquant.apply(layer, x, bias)

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        return self._unquant.embedding(layer, input_)

    def tie_weights(self, layer: torch.nn.Module, embed_tokens):
        return self._unquant.tie_weights(layer, embed_tokens)
'''

OLD_DISPATCH = """        if spec.quant_algo == "NVFP4" and spec.group_size is not None:
            nvfp4_cfg = self._get_tpu_nvfp4_config(spec.group_size)
            if isinstance(layer, LinearBase):
                return VllmNvfp4LinearMethod(nvfp4_cfg, self.get_linear_config(layer))
            if isinstance(layer, RoutedExperts):
                return VllmNvfp4MoEMethod(nvfp4_cfg, self.get_moe_config(layer))"""

NEW_DISPATCH = """        if spec.quant_algo == "NVFP4" and spec.group_size is not None:
            nvfp4_cfg = self._get_tpu_nvfp4_config(spec.group_size)
            if isinstance(layer, LinearBase):
                return VllmNvfp4LinearMethod(nvfp4_cfg, self.get_linear_config(layer))
            if isinstance(layer, RoutedExperts):
                return VllmNvfp4MoEMethod(nvfp4_cfg, self.get_moe_config(layer))
            from vllm.model_executor.layers.vocab_parallel_embedding import (
                VocabParallelEmbedding,
            )
            if isinstance(layer, VocabParallelEmbedding):
                return VllmNvfp4EmbeddingMethod(group_size=spec.group_size)"""

if NEED_MODELOPT_PATCH:
    assert OLD_DISPATCH in src, f"Dispatch block not found in {TARGET}"
    src = src.replace(OLD_DISPATCH, NEW_DISPATCH, 1) + HELPER_CODE
    TARGET.write_text(src)
    print(f"Patched {TARGET} with VllmNvfp4EmbeddingMethod")

if len(sys.argv) > 2:
    mg_path = Path(sys.argv[2])
    mg_src = mg_path.read_text()
    OLD_EMB = """        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
        )"""
    NEW_EMB = """        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )"""
    if "prefix=maybe_prefix(prefix, \"embed_tokens\")" in mg_src:
        print(f"Already patched: {mg_path}")
    else:
        assert OLD_EMB in mg_src, f"VocabParallelEmbedding block not found in {mg_path}"
        mg_path.write_text(mg_src.replace(OLD_EMB, NEW_EMB, 1))
        print(f"Patched {mg_path} VocabParallelEmbedding with quant_config")

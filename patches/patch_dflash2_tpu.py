#!/usr/bin/env python3
"""Minimal TPU wiring patch for upstream vLLM DFlash2DraftModel on vllm-torchtpu v0.34.0.

vllm-torchtpu v0.34.0 already ships:
  - vllm_torchtpu.spec_decode.dflash2.DFlash2Proposer (wired in tpu_runner._dflash_proposer_cls)
  - vllm_torchtpu.spec_decode.dflash2_layers.{DFlashGroupedConv, CandidateSelector}
    (FP32-exact TPU replacements for upstream Triton kernels)
  - vllm_torchtpu.spec_decode.dflash2_architectures.{DFLASH2_DRAFT_ARCHITECTURES,
    UNSUPPORTED_DFLASH2_ARCHITECTURES}

This patch completes the final 3-part registration in an isolated source overlay:
  1. tpu_platform.py: reject only UNSUPPORTED_DFLASH2_ARCHITECTURES (Ricursive, LiLiCorr)
     rather than all CANDIDATE_HEAD_DRAFT_ARCHITECTURES.
  2. vllm_torchtpu/__init__.py: patch vllm.model_executor.models.qwen3_dflash2 on plugin load
     so DFlash2Qwen3DecoderLayer and DFlash2Qwen3Model instantiate the TPU-traceable
     DFlashGroupedConv & CandidateSelector from vllm_torchtpu.spec_decode.dflash2_layers,
     and attach candidate_head_hbm_bytes() to DFlash2Qwen3ForCausalLM.
"""
import os
import sys

src_root = sys.argv[1]  # e.g., /dev/shm/vllm_torchtpu_dflash2_src/vllm_torchtpu

# 1. Patch platforms/tpu_platform.py
tp_path = os.path.join(src_root, "platforms", "tpu_platform.py")
tp_src = open(tp_path).read()
if "UNSUPPORTED_DFLASH2_ARCHITECTURES" not in tp_src:
    old_imp = "from vllm_torchtpu.spec_decode.dflash2_architectures import (\n    CANDIDATE_HEAD_DRAFT_ARCHITECTURES,\n)"
    new_imp = "from vllm_torchtpu.spec_decode.dflash2_architectures import (\n    UNSUPPORTED_DFLASH2_ARCHITECTURES,\n)"
    assert old_imp in tp_src, "Missing expected import in tpu_platform.py"
    tp_src = tp_src.replace(old_imp, new_imp, 1)

    old_blk = "    **dict.fromkeys(\n        CANDIDATE_HEAD_DRAFT_ARCHITECTURES,\n        (\"DFlash candidate-head drafts\", \"dflash\"),\n    ),"
    new_blk = "    **dict.fromkeys(\n        UNSUPPORTED_DFLASH2_ARCHITECTURES,\n        (\"DFlash candidate-head drafts\", \"dflash\"),\n    ),"
    assert old_blk in tp_src, "Missing expected _UNSUPPORTED_DRAFT_ARCHITECTURES block in tpu_platform.py"
    tp_src = tp_src.replace(old_blk, new_blk, 1)
    open(tp_path, "w").write(tp_src)
    print(f"Patched {tp_path}: allowed DFLASH2_DRAFT_ARCHITECTURES")
else:
    print(f"Already patched: {tp_path}")

# 2. Patch spec_decode/dflash2.py so TPU dflash2_layers + candidate_head_hbm_bytes are wired
#    right at the start of DFlash2Proposer.load_model() (after vLLM is fully initialized,
#    before super().load_model() instantiates DFlash2Qwen3ForCausalLM).
dflash2_path = os.path.join(src_root, "spec_decode", "dflash2.py")
df2_src = open(dflash2_path).read()
MARKER = "# PATCH_DFLASH2_TPU_LAYERS_IN_LOAD_MODEL"
if MARKER not in df2_src:
    old_lm = "    def load_model(self, target_model) -> None:\n        super().load_model(target_model)"
    new_lm = f"""    def load_model(self, target_model) -> None:
        {MARKER}
        from vllm.model_executor.models import qwen3_dflash2 as _upstream_dflash2
        from vllm_torchtpu.spec_decode import dflash2_layers as _tpu_dflash2_layers
        _upstream_dflash2.DFlashGroupedConv = _tpu_dflash2_layers.DFlashGroupedConv
        _upstream_dflash2.CandidateSelector = _tpu_dflash2_layers.CandidateSelector
        _cls = _upstream_dflash2.DFlash2Qwen3ForCausalLM
        if not hasattr(_cls, "candidate_head_hbm_bytes"):
            def _candidate_head_hbm_bytes(self, drafts: int, head_bytes: int) -> int:
                tp = max(1, int(getattr(self.lm_head, "tp_size", 1)))
                vocab = int(getattr(self.candidate_logits_processor, "vocab_size", self.config.vocab_size))
                return int(drafts) * ((vocab + tp - 1) // tp) * int(head_bytes) * 2
            _cls.candidate_head_hbm_bytes = _candidate_head_hbm_bytes
        super().load_model(target_model)"""
    assert old_lm in df2_src, "Missing expected load_model() in spec_decode/dflash2.py"
    df2_src = df2_src.replace(old_lm, new_lm, 1)
    open(dflash2_path, "w").write(df2_src)
    print(f"Patched {dflash2_path}: wired TPU DFlashGroupedConv, CandidateSelector & candidate_head_hbm_bytes in load_model()")
else:
    print(f"Already patched: {dflash2_path}")

# 3. Patch spec_decode/utils.py: MuseGlimmerForCausalLM inherits SupportsMultiModal whose
#    get_language_model() returns self.model (MuseGlimmerModel), so embed_tokens lives directly
#    on target_lm and lm_head lives on target_model rather than target_lm.
utils_path = os.path.join(src_root, "spec_decode", "utils.py")
utils_src = open(utils_path).read()
if "getattr(target_lm, \"embed_tokens\", None)" not in utils_src:
    old_emb = """    target_embed = (
        getattr(target_lm_model, "embed_tokens", None)
        if target_lm_model is not None
        else None
    )"""
    new_emb = """    target_embed = (
        getattr(target_lm_model, "embed_tokens", None)
        if target_lm_model is not None
        else None
    )
    if target_embed is None:
        target_embed = getattr(target_lm, "embed_tokens", None) or getattr(
            getattr(target_model, "model", None), "embed_tokens", None
        )"""
    assert old_emb in utils_src, "Missing expected target_embed block in spec_decode/utils.py"
    utils_src = utils_src.replace(old_emb, new_emb, 1)

    old_head = '    target_lm_head = getattr(target_lm, "lm_head", None)'
    new_head = '    target_lm_head = getattr(target_lm, "lm_head", None) or getattr(target_model, "lm_head", None)'
    assert old_head in utils_src, "Missing expected target_lm_head line in spec_decode/utils.py"
    utils_src = utils_src.replace(old_head, new_head, 1)

    open(utils_path, "w").write(utils_src)
    print(f"Patched {utils_path}: added SupportsMultiModal direct embed_tokens / lm_head fallback")
else:
    print(f"Already patched: {utils_path}")

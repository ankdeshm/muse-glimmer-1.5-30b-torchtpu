#!/usr/bin/env bash
set -euo pipefail
# XProf-guided SGLang-TorchTPU Opt 1 on TPU v7x-8 (4x TP=2 per host, 8 replicas total):
# - --page-size 512 keeps bs=64 page_indices SMEM at 256.6 KiB (below the 512 KiB SMEM cliff
#   observed at page_size=256 / 524K context where RPAd regressed from 22 us to 1,454 us/layer).
# - SGLANG_TPU_ENABLE_FP8_LINEAR_SMALL_M_KERNEL=1 fuses low-batch W8A8 dense linears into a
#   single Pallas kernel.
# - SGLANG_TPU_RPA_EXP2_SOFTMAX=1 & SGLANG_TPU_RPA_SKIP_FULL_TILE_MASK=1 accelerate Pallas RPA.
# - Full XLA async collective fusion + latency-hiding scheduler overlap TP=2 collectives.
MODEL_PATH="${MODEL_PATH:-meta-models/Muse-Glimmer-1.5-30B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-meta-models/Muse-Glimmer-1.5-30B}"
PORT="${PORT:-30001}"
CONTEXT_LEN="${CONTEXT_LEN:-524288}"
PAGE_SIZE="${PAGE_SIZE:-512}"
MAX_RUNNING_REQS="${MAX_RUNNING_REQS:-64}"

unset MEGASCALE_COORDINATOR_ADDRESS MEGASCALE_NUM_SLICES MEGASCALE_PORT MEGASCALE_SLICE_ID \
      TPU_PROCESS_ADDRESSES TPU_PROCESS_PORT TPU_WORKER_HOSTNAMES TORCH_TPU_SLICEBUILDER_ADDRESSES \
      TPU_VISIBLE_CHIPS TPU_VISIBLE_DEVICES TPU_VISIBLE_DEVICE_PATHS TORCH_TPU_TOPOLOGY 2>/dev/null || true

export SGLANG_PLATFORM="tpu_oot"
export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN="1"
export SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION="0"
export SGLANG_TPU_PRELOAD_TELEMETRY_STUB="1"
export SGLANG_TPU_OVERLAP_PROFILE="1"
export SGLANG_TPU_DECODE_SKIP_GUARD_EVAL="1"
export SGLANG_TPU_ALLOC_DECODE_FAST_PATH="1"
export SGLANG_TPU_AOT_LEAN_RUNTIME_WRAPPER="1"
export SGLANG_TPU_ENABLE_NN_MODULE_GUARD_FILTER="1"
export SGLANG_TPU_USE_SEQ_ALONG_LANE_KV="1"
export SGLANG_TPU_ENABLE_FP8_LINEAR_SMALL_M_KERNEL="1"
export SGLANG_TPU_RPA_EXP2_SOFTMAX="1"
export SGLANG_TPU_RPA_SKIP_FULL_TILE_MASK="1"
export TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS="false"
export TPU_ENABLE_TELEMETRY="0"
export TPU_ENABLE_TELEMETRY_HARVESTING="0"
export ENABLE_TPU_TELEMETRY="0"
export TPU_ENABLE_DIAGNOSTIC_COORDINATOR="0"
export TPU_DISABLE_DIAGNOSTIC_COORDINATOR="1"
export TPU_SKIP_MDS_QUERY="true"
export LIBTPU_INIT_ARGS="--xla_tpu_dvfs_p_state=7 --xla_tpu_enable_async_collective_fusion=true --xla_tpu_overlap_compute_collective_tc=true --xla_tpu_enable_async_collective_fusion_multiple_steps=true --xla_tpu_enable_latency_hiding_scheduler=true --xla_latency_hiding_scheduler_rerun=10 --xla_tpu_all_gather_collective_matmul_mode=post_spmd_conservative --xla_tpu_reduce_scatter_collective_matmul_mode=post_spmd_conservative --xla_tpu_enable_sparse_core_collective_offload_all_reduce=false --xla_tpu_offload_gather_to_sparsecore=false --xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=false"
export PYTHONUNBUFFERED="1"

exec python3 -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --trust-remote-code \
  --language-model-only \
  --device tpu \
  --dtype bfloat16 \
  --quantization fp8 \
  --kv-cache-dtype fp8_e4m3 \
  --tp-size 2 \
  --dp-size 4 \
  --attention-backend pallas_tpu_rpa_batched \
  --page-size "${PAGE_SIZE}" \
  --context-length "${CONTEXT_LEN}" \
  --chunked-prefill-size 8192 \
  --max-prefill-tokens 8192 \
  --max-running-requests "${MAX_RUNNING_REQS}" \
  --torch-compile-max-bs "${MAX_RUNNING_REQS}" \
  --enable-torch-compile \
  --mem-fraction-static 0.85 \
  --grammar-backend none \
  --enable-metrics \
  --watchdog-timeout 3600 \
  --host 0.0.0.0 --port "${PORT}"

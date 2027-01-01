#!/usr/bin/env bash
set -euo pipefail
# SGLang-TorchTPU Online FP8 + Native DFlash-2 Speculative Decoding on TPU v7x-8:
# Launches 4 independent 1-chip TP=2, DP=1 servers per host (8 replicas across 2 hosts = 8 chips).
# - Draft: meta-models/Muse-Glimmer-1.5-30B-assistant (DFlash2DraftModel, 5L SWA-2048, block_size=16).
# - Uses SGLANG_TPU_PD_COLOCATED=1 + --base-gpu-id $((2*k)) so each server owns a clean TP=2 mesh
#   (world_size == tp_size == 2), enabling twoshot_all_reduce and isolating single-chip TP=2 XProf.
# - Inherits all XProf-proven Opt 2 wins (SMALL_M=0 critical for T=16 verify, --page-size 512,
#   RPA_EXP2_SOFTMAX=1, RPA_SKIP_FULL_TILE_MASK=1, --xla_tpu_dvfs_p_state=7).
# - Enables TPU DFlash-2 optimizations: experimental block spec worker, FP8 weight-only drafter,
#   bidirectional pallas_tpu_rpa_v3 draft backend, row-parallel FC, conv matmul expand, and RNG TP sync
#   (SGLANG_TPU_DFLASH_DRAFT_KV_RING=0 to avoid upstream TpuSpecVerifyInput.committed_lens mismatch).
MODEL_PATH="${MODEL_PATH:-meta-models/Muse-Glimmer-1.5-30B}"
DRAFT_PATH="${DRAFT_PATH:-meta-models/Muse-Glimmer-1.5-30B-assistant}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-meta-models/Muse-Glimmer-1.5-30B}"
BASE_PORT="${BASE_PORT:-30001}"
CONTEXT_LEN="${CONTEXT_LEN:-131072}"
PAGE_SIZE="${PAGE_SIZE:-512}"
MAX_RUNNING_REQS="${MAX_RUNNING_REQS:-64}"
LOG_DIR="${LOG_DIR:-/dev/shm/muse_logs}"
CACHE_ROOT="${CACHE_ROOT:-/dev/shm/sglang_dflash2_cache}"

unset MEGASCALE_COORDINATOR_ADDRESS MEGASCALE_NUM_SLICES MEGASCALE_PORT MEGASCALE_SLICE_ID \
      TPU_PROCESS_ADDRESSES TPU_PROCESS_PORT TPU_WORKER_HOSTNAMES TORCH_TPU_SLICEBUILDER_ADDRESSES \
      TPU_VISIBLE_CHIPS TPU_VISIBLE_DEVICES TPU_VISIBLE_DEVICE_PATHS TORCH_TPU_TOPOLOGY 2>/dev/null || true

mkdir -p "${LOG_DIR}"

for k in 0 1 2 3; do
  PORT=$((BASE_PORT + k))
  MPORT=$((29500 + k))
  NPORT=$((31001 + k))
  DPORT=$((31501 + k))
  SB1=$((8476 + 2 * k))
  SB2=$((8477 + 2 * k))
  CACHE="${CACHE_ROOT}_c${k}"
  mkdir -p "${CACHE}/xla" "${CACHE}/tmp"
  (
    export TPU_HOST_BOUNDS="1,1,1" HOST_BOUNDS="1,1,1"
    export TPU_CHIPS_PER_HOST_BOUNDS="1,1,1" CHIPS_PER_HOST_BOUNDS="1,1,1"
    export TPU_TOPOLOGY="1x1x1" TPU_WORKER_ID="0" TPU_SKIP_MDS_QUERY="true"
    export ALLOW_MULTIPLE_LIBTPU_LOAD="1"
    export SGLANG_TPU_PD_COLOCATED="1"
    export MASTER_ADDR="127.0.0.1" MASTER_PORT="${MPORT}"
    export TORCH_TPU_SLICEBUILDER_ADDRESSES="localhost:${SB1},localhost:${SB2}"
    export SGLANG_BASE_TORCHINDUCTOR_CACHE_DIR="${CACHE}/inductor"
    export TORCHINDUCTOR_CACHE_DIR="${CACHE}/inductor"
    export TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT="${CACHE}/xla"
    export XDG_CACHE_HOME="${CACHE}" TMPDIR="${CACHE}/tmp"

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
    export SGLANG_TPU_ENABLE_FP8_LINEAR_SMALL_M_KERNEL="0"
    export SGLANG_TPU_RPA_EXP2_SOFTMAX="1"
    export SGLANG_TPU_RPA_SKIP_FULL_TILE_MASK="1"
    export SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER="1"
    export SGLANG_TPU_DFLASH_FP8_DRAFT="1"
    export SGLANG_TPU_DFLASH_DRAFT_KV_RING="0"
    export SGLANG_DFLASH_ROW_PARALLEL_FC="1"
    export SGLANG_DFLASH_CONV_MATMUL_EXPAND="1"
    export SGLANG_SPEC_TP_SYNC="rng"
    export TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS="false"
    export TPU_ENABLE_TELEMETRY="0"
    export TPU_ENABLE_TELEMETRY_HARVESTING="0"
    export ENABLE_TPU_TELEMETRY="0"
    export TPU_ENABLE_DIAGNOSTIC_COORDINATOR="0"
    export TPU_DISABLE_DIAGNOSTIC_COORDINATOR="1"
    export LIBTPU_INIT_ARGS="--xla_tpu_dvfs_p_state=7"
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
      --base-gpu-id $((2 * k)) \
      --attention-backend pallas_tpu_rpa_batched \
      --speculative-draft-attention-backend pallas_tpu_rpa_v3 \
      --page-size "${PAGE_SIZE}" \
      --context-length "${CONTEXT_LEN}" \
      --chunked-prefill-size 8192 \
      --max-prefill-tokens 8192 \
      --max-running-requests "${MAX_RUNNING_REQS}" \
      --torch-compile-max-bs "${MAX_RUNNING_REQS}" \
      --enable-torch-compile \
      --mem-fraction-static 0.85 \
      --speculative-algorithm DFLASH \
      --speculative-draft-model-path "${DRAFT_PATH}" \
      --grammar-backend none \
      --enable-metrics \
      --watchdog-timeout 3600 \
      --nccl-port "${NPORT}" \
      --dist-init-addr "127.0.0.1:${DPORT}" \
      --host 0.0.0.0 --port "${PORT}"
  ) > "${LOG_DIR}/sglang_dflash2_chip${k}.log" 2>&1 < /dev/null &
  echo "LAUNCHED sglang_dflash2 chip=${k} base_gpu_id=$((2*k)) port=${PORT} pid=$!"
done

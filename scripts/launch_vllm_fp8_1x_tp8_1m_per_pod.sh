#!/usr/bin/env bash
set -euo pipefail
# Run 6 on v7x-8 (2 hosts x 4 chips x 2 TCs = 16 TCs):
# 1 independent 4-chip TP=8 server per host (2 replicas across 8 chips),
# Online FP8 + FP8 KV + VLLM_TPU_RPA_DECODE_MAX_BKV=1024 + FULL 1M (1,048,576) context!
# Designed for hero ultra-low-latency c=1 decode AND 1,000,000-token Needle-in-a-Haystack!
MAX_LEN="${1:-1048576}"
KV_DTYPE="${2:-fp8}"
RPA_MAX_BKV="${3:-1024}"
export MEGASCALE_COORDINATOR_ADDRESS="" MEGASCALE_NUM_SLICES="" MEGASCALE_PORT="" MEGASCALE_SLICE_ID=""
export TPU_PROCESS_ADDRESSES="" TPU_PROCESS_PORT="" TPU_WORKER_HOSTNAMES=""
unset TORCH_TPU_TOPOLOGY TPU_VISIBLE_DEVICE_PATHS TPU_VISIBLE_CHIPS TPU_VISIBLE_DEVICES || true

TAG="fp8_tp8_1m_bkv${RPA_MAX_BKV}"
mkdir -p /dev/shm/muse_logs /dev/shm/muse_results /dev/shm/vllm_tmp "/tmp/muse_${TAG}_xprof"
CACHE="/dev/shm/vllm_cache_muse_${TAG}"
mkdir -p "${CACHE}/xla"

(
  export TPU_HOST_BOUNDS="1,1,1" HOST_BOUNDS="1,1,1"
  export TPU_CHIPS_PER_HOST_BOUNDS="2,2,1" CHIPS_PER_HOST_BOUNDS="2,2,1"
  export TPU_TOPOLOGY="2x2x1" TPU_WORKER_ID="0" TPU_SKIP_MDS_QUERY="1"
  export MASTER_ADDR="127.0.0.1" MASTER_PORT="29500"
  export VLLM_PLUGINS="torchtpu,torchtpu_layers"
  export QUANTIZE_ON_LOAD_PREFIXES="self_attn,mlp"
  export VLLM_TPU_RPA_DECODE_MAX_BKV="${RPA_MAX_BKV}"
  export VLLM_SERVER_DEV_MODE="1"
  export VLLM_CACHE_ROOT="${CACHE}" XDG_CACHE_HOME="${CACHE}" TMPDIR="/dev/shm/vllm_tmp"
  export VLLM_XLA_CACHE_PATH="${CACHE}/xla"
  export TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT="${CACHE}/xla"
  export VLLM_ENGINE_READY_TIMEOUT_S="3600"
  export TPU_ENABLE_TELEMETRY="0"
  export TPU_ENABLE_TELEMETRY_HARVESTING="0"
  export VLLM_NO_USAGE_STATS="1"
  export PYTHONUNBUFFERED="1"
  export LIBTPU_INIT_ARGS="--xla_tpu_dvfs_p_state=7"
  exec vllm serve ${MODEL_PATH:-meta-models/Muse-Glimmer-1.5-30B} \
    --served-model-name meta-models/Muse-Glimmer-1.5-30B \
    --trust-remote-code \
    --language-model-only \
    --host 0.0.0.0 --port 8001 \
    --tensor-parallel-size 8 \
    --kv-cache-dtype "${KV_DTYPE}" \
    --max-model-len "${MAX_LEN}" \
    --max-num-batched-tokens 16384 \
    --max-num-seqs 64 \
    --gpu-memory-utilization 0.85 \
    --enable-prefix-caching \
    --safetensors-load-strategy prefetch \
    --profiler-config "{\"profiler\": \"torch\", \"torch_profiler_dir\": \"/tmp/muse_${TAG}_xprof\"}"
) > "/dev/shm/muse_logs/${TAG}.log" 2>&1 < /dev/null &
echo "LAUNCHED muse_${TAG} tp=8 port=8001 max_len=${MAX_LEN} pid=$!"

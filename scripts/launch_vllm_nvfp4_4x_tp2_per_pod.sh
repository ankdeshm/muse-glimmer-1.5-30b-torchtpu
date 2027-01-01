#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
VLLM_TORCHTPU_SRC="${VLLM_TORCHTPU_SRC:-$(python3 -c 'import pathlib, vllm_torchtpu; print(pathlib.Path(vllm_torchtpu.__file__).resolve().parent)')}"
# Run 3 on v7x-8 (2 hosts x 4 chips x 2 TCs = 16 TCs):
# 4 independent 1-chip TP=2 official NVFP4 servers per host (8 replicas across 8 chips),
# using patched vllm_torchtpu (VllmNvfp4EmbeddingMethod for W4A16_NVFP4 embed_tokens & lm_head),
# FP8 KV cache, 512K max-model-len, prefix caching enabled.
MAX_LEN="${1:-524288}"
KV_DTYPE="${2:-fp8}"
RPA_MAX_BKV="${3:-1024}"
export MEGASCALE_COORDINATOR_ADDRESS="" MEGASCALE_NUM_SLICES="" MEGASCALE_PORT="" MEGASCALE_SLICE_ID=""
export TPU_PROCESS_ADDRESSES="" TPU_PROCESS_PORT="" TPU_WORKER_HOSTNAMES=""
unset TORCH_TPU_TOPOLOGY TPU_VISIBLE_DEVICE_PATHS TPU_VISIBLE_CHIPS TPU_VISIBLE_DEVICES || true

mkdir -p /dev/shm/muse_logs /dev/shm/muse_results /dev/shm/vllm_tmp /tmp/muse_nvfp4_tp2_xprof

if [ ! -d /dev/shm/vllm_torchtpu_nvfp4_src/vllm_torchtpu ]; then
  mkdir -p /dev/shm/vllm_torchtpu_nvfp4_src
  cp -a "${VLLM_TORCHTPU_SRC}" /dev/shm/vllm_torchtpu_nvfp4_src/vllm_torchtpu
fi
VLLM_MUSE_PY="${VLLM_MUSE_PY:-$(python3 -c 'import pathlib, vllm; print(pathlib.Path(vllm.__file__).resolve().parent / "model_executor/models/muse_glimmer.py")')}"
python3 "${REPO_ROOT}/patches/patch_nvfp4_vocab_embedding.py" \
  /dev/shm/vllm_torchtpu_nvfp4_src/vllm_torchtpu/layers/adapter/quantization/modelopt_mixed.py \
  "${VLLM_MUSE_PY}"

for k in 0 1 2 3; do
  PORT=$((8001 + k))
  TC0=$((2 * k))
  TC1=$((2 * k + 1))
  MPORT=$((29500 + k))
  SB1=$((8476 + 2 * k))
  SB2=$((8477 + 2 * k))
  CACHE="/dev/shm/vllm_cache_muse_nvfp4_tp2_c${k}"
  mkdir -p "${CACHE}/xla"
  PROF_ARGS=()
  if [ "$k" -eq 0 ]; then
    PROF_ARGS=(--profiler-config '{"profiler": "torch", "torch_profiler_dir": "/tmp/muse_nvfp4_tp2_xprof"}')
  fi
  (
    export PYTHONPATH="/dev/shm/vllm_torchtpu_nvfp4_src:${PYTHONPATH:-}"
    export TPU_HOST_BOUNDS="1,1,1" HOST_BOUNDS="1,1,1"
    export TPU_CHIPS_PER_HOST_BOUNDS="1,1,1" CHIPS_PER_HOST_BOUNDS="1,1,1"
    export TPU_TOPOLOGY="1x1x1" TPU_WORKER_ID="0" TPU_SKIP_MDS_QUERY="1"
    export ALLOW_MULTIPLE_LIBTPU_LOAD="1"
    export VLLM_TPU_DEVICE_ORDER="${TC0},${TC1}"
    export MASTER_ADDR="127.0.0.1" MASTER_PORT="${MPORT}"
    export TORCH_TPU_SLICEBUILDER_ADDRESSES="localhost:${SB1},localhost:${SB2}"
    export VLLM_PLUGINS="torchtpu,torchtpu_layers"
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
    exec vllm serve ${MODEL_PATH:-meta-models/Muse-Glimmer-1.5-30B-NVFP4} \
      --served-model-name meta-models/Muse-Glimmer-1.5-30B \
      --trust-remote-code \
      --language-model-only \
      --host 0.0.0.0 --port "${PORT}" \
      --tensor-parallel-size 2 \
      --kv-cache-dtype "${KV_DTYPE}" \
      --max-model-len "${MAX_LEN}" \
      --max-num-batched-tokens 8192 \
      --max-num-seqs 64 \
      --gpu-memory-utilization 0.85 \
      --enable-prefix-caching \
      --safetensors-load-strategy prefetch \
      "${PROF_ARGS[@]}"
  ) > "/dev/shm/muse_logs/nvfp4_tp2_chip${k}.log" 2>&1 < /dev/null &
  echo "LAUNCHED muse_nvfp4_tp2 chip=${k} devs=${TC0},${TC1} port=${PORT} max_len=${MAX_LEN} kv=${KV_DTYPE} pid=$!"
done

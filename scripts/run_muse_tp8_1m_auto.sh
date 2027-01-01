#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Automated runner for Muse-Glimmer-1.5-30B Run 6:
# 2x TP=8 Online FP8 + FP8 KV + bkv=1024 + FULL 1,048,576 (1M) Context on TPU v7x-8!
# Tests: Coherence, GSM8K 100q, FULL 1M Needle-in-a-Haystack (128K, 256K, 512K, 768K, 1M),
# hero TP=8 ultra-low-latency c=1..c=64 decode, and ultra-long-context 128K/256K/512K/1M serving!
TAG="${1:-vllm_fp8_2x_tp8_1m_bkv1024}"
MODEL_NAME="meta-models/Muse-Glimmer-1.5-30B"
OUT_DIR="/dev/shm/muse_results/${TAG}"
mkdir -p "${OUT_DIR}" /dev/shm/muse_logs

REPLICAS=(
  "http://${HOST0_IP:-127.0.0.1}:8001"
  "http://${HOST1_IP:-127.0.0.2}:8001"
)

echo "$(date -u +%H:%M:%S) Waiting for 2x TP=8 1M-context replicas..."
while true; do
  ready=0
  for u in "${REPLICAS[@]}"; do
    if curl -sf -m 3 "${u}/health" >/dev/null 2>&1; then
      ready=$((ready + 1))
    fi
  done
  echo "$(date -u +%H:%M:%S) ready=${ready}/2"
  if [ "${ready}" -eq 2 ]; then
    break
  fi
  sleep 10
done

echo "$(date -u +%H:%M:%S) Starting prefix_router.py (least_inflight) on :8000 across 2x TP=8 replicas..."
pkill -9 -f "[p]refix_router.py" 2>/dev/null || true
sleep 1
nohup python3 "${SCRIPT_DIR}/"prefix_router.py \
  --host 0.0.0.0 --port 8000 \
  --backends "${REPLICAS[0]},${REPLICAS[1]}" \
  --mode least_inflight \
  > "/dev/shm/muse_logs/prefix_router_${TAG}.log" 2>&1 < /dev/null &
sleep 3
curl -sf -m 5 http://127.0.0.1:8000/health && echo " router_ok"

echo "$(date -u +%H:%M:%S) [1/5] Coherence check..."
python3 - <<PY
import json, urllib.request
req = urllib.request.Request(
    "http://127.0.0.1:8000/v1/chat/completions",
    data=json.dumps({
        "model": "${MODEL_NAME}",
        "messages": [{"role": "user", "content": "Explain in 2 crisp sentences why Cloud TPUs use systolic arrays."}],
        "max_tokens": 128,
        "temperature": 0.0,
    }).encode(),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=120) as r:
    resp = json.loads(r.read().decode())
with open("${OUT_DIR}/coherence_check.json", "w") as f:
    json.dump(resp, f, indent=2)
print("COHERENCE:", resp["choices"][0]["message"]["content"][:220])
PY

echo "$(date -u +%H:%M:%S) [2/5] GSM8K 100q accuracy..."
python3 "${SCRIPT_DIR}/run_gsm8k_eval.py" \
  --base-url http://127.0.0.1:8000 \
  --model "${MODEL_NAME}" \
  --num-samples 100 \
  --concurrency 32 \
  --max-tokens 1024 \
  --output "${OUT_DIR}/gsm8k_100q.json"

echo "$(date -u +%H:%M:%S) [3/5] FULL 1M Needle-in-a-Haystack (~128K, 256K, 512K, 768K, 1,000,000 actual tokens!)..."
python3 "${SCRIPT_DIR}/"run_needle_eval.py \
  --base-url http://127.0.0.1:8000 \
  --model "${MODEL_NAME}" \
  --lengths 147000,294000,588000,882000,1124000 \
  --timeout-s 1200 \
  --output "${OUT_DIR}/needle_128k_1m.json"

echo "$(date -u +%H:%M:%S) [4/5] Serving latency & throughput matrix (c=1 hero TP=8 + 128K..1M ultra-long context)..."
run_cell() {
  local name="$1" isl="$2" osl="$3" conc="$4" nreq="$5" pfx="$6" hr="$7"
  if [ "${hr}" = "0" ] || [ "${hr}" = "0.0" ]; then
    curl -sf -m 30 -X POST http://127.0.0.1:8000/reset_prefix_cache >/dev/null 2>&1 || true
  fi
  echo "=== ${name} (isl=${isl}, osl=${osl}, c=${conc}, n=${nreq}, pfx=${pfx}, hr=${hr}) ==="
  python3 "${SCRIPT_DIR}/"benchmark_serving.py \
    --base-url http://127.0.0.1:8000 \
    --model "${MODEL_NAME}" \
    --tokenizer ${MODEL_PATH:-meta-models/Muse-Glimmer-1.5-30B} \
    --engine vllm-torchtpu \
    --num-chips 8 \
    --label "${TAG}:${name}" \
    --input-tokens "${isl}" \
    --output-tokens "${osl}" \
    --concurrency "${conc}" \
    --num-requests "${nreq}" \
    --prefix-tokens "${pfx}" \
    --hit-request-rate "${hr}" \
    --timeout-s 1200 \
    --output "${OUT_DIR}/${name}.json"
}

# Hero TP=8 low-latency decode & short/mid throughput
run_cell isl128_osl128_c1     128    128  1   8   0 0.0
run_cell isl128_osl128_c16    128    128  16  48  0 0.0
run_cell isl128_osl128_c64    128    128  64  128 0 0.0
run_cell isl512_osl256_c1     512    256  1   8   0 0.0
run_cell isl512_osl256_c64    512    256  64  128 0 0.0
run_cell isl1k_osl512_c1      1024   512  1   8   0 0.0
run_cell isl1k_osl512_c64     1024   512  64  128 0 0.0
run_cell isl1k_osl512_c128    1024   512  128 256 0 0.0
# Ultra-long context scaling up to FULL 1M (1,000,000 tokens)!
run_cell isl128k_osl256_c1    131072 256  1   4   0 0.0
run_cell isl128k_osl256_c8    131072 256  8   16  0 0.0
run_cell isl256k_osl256_c1    262144 256  1   4   0 0.0
run_cell isl256k_osl256_c4    262144 256  4   8   0 0.0
run_cell isl512k_osl256_c1    524288 256  1   4   0 0.0
run_cell isl512k_osl256_c2    524288 256  2   4   0 0.0
run_cell isl768k_osl256_c1    786432 256  1   2   0 0.0
run_cell isl1m_osl256_c1      1000000 256 1   2   0 0.0
run_cell isl1m_osl256_c2      1000000 256 2   2   0 0.0
# Switch router to prefix_hash for deterministic prefix caching at 256K & 512K
echo "$(date -u +%H:%M:%S) Switching prefix_router.py to prefix_hash for prefix-caching cells..."
pkill -9 -f "[p]refix_router.py" 2>/dev/null || true
sleep 1
nohup python3 "${SCRIPT_DIR}/"prefix_router.py \
  --host 0.0.0.0 --port 8000 \
  --backends "${REPLICAS[0]},${REPLICAS[1]}" \
  --mode prefix_hash \
  > "/dev/shm/muse_logs/prefix_router_${TAG}_pfx.log" 2>&1 < /dev/null &
sleep 3
curl -sf -m 5 http://127.0.0.1:8000/health && echo " router_pfx_ok"
run_cell pc_isl256k_p224k_hr100_c4 262144 256 4 8 229376 1.0
run_cell pc_isl512k_p448k_hr100_c2 524288 256 2 4 458752 1.0

echo "$(date -u +%H:%M:%S) [5/5] ALL_DONE ${TAG}"

#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Parameterized auto-runner for 8xTP=2 Muse-Glimmer-1.5-30B runs on v7x-8 Flex.
LABEL="${1:?Usage: $0 <label> <tokenizer_dir> <out_dir> [max_isl]}"
TOKENIZER_DIR="${2:?missing tokenizer_dir}"
OUT_DIR="${3:?missing out_dir}"
MAX_ISL="${4:-524288}"

mkdir -p "${OUT_DIR}" /dev/shm/muse_logs

BACKENDS=(
  "http://${HOST0_IP:-127.0.0.1}:8001"
  "http://${HOST0_IP:-127.0.0.1}:8002"
  "http://${HOST0_IP:-127.0.0.1}:8003"
  "http://${HOST0_IP:-127.0.0.1}:8004"
  "http://${HOST1_IP:-127.0.0.2}:8001"
  "http://${HOST1_IP:-127.0.0.2}:8002"
  "http://${HOST1_IP:-127.0.0.2}:8003"
  "http://${HOST1_IP:-127.0.0.2}:8004"
)

echo "$(date -u +%H:%M:%S) Waiting for 8 TP=2 replicas (${LABEL})..."
for i in $(seq 1 480); do
  READY=0
  STATUS=""
  for u in "${BACKENDS[@]}"; do
    c=$(curl -s -m 3 -o /dev/null -w "%{http_code}" "${u}/health" || echo "000")
    STATUS="${STATUS} ${u##*:}=${c}"
    [ "$c" = "200" ] && READY=$((READY + 1))
  done
  echo "$(date -u +%H:%M:%S) ${LABEL} ready=${READY}/8${STATUS}"
  [ "$READY" -eq 8 ] && break
  sleep 15
done

if [ "$READY" -ne 8 ]; then
  echo "ERROR: Only ${READY}/8 replicas became healthy."
  exit 1
fi

BACKENDS_CSV=$(IFS=,; echo "${BACKENDS[*]}")
echo "$(date -u +%H:%M:%S) Starting 128MiB prefix_router.py on :8000 across 8 replicas..."
python3 "${SCRIPT_DIR}/"prefix_router.py \
  --host 0.0.0.0 --port 8000 \
  --backends "${BACKENDS_CSV}" \
  --mode least_inflight \
  > "/dev/shm/muse_logs/prefix_router_${LABEL}.log" 2>&1 < /dev/null &
ROUTER_PID=$!
sleep 3
curl -sf -m 5 http://127.0.0.1:8000/health && echo " router_ok pid=${ROUTER_PID}"

echo "$(date -u +%H:%M:%S) 1) Coherence sanity check..."
python3 - <<'PY' > "${OUT_DIR}/coherence_check.json"
import json, urllib.request
req = urllib.request.Request(
    "http://127.0.0.1:8000/v1/chat/completions",
    data=json.dumps({
        "model": "meta-models/Muse-Glimmer-1.5-30B",
        "messages": [{"role": "user", "content": "Explain in 2 crisp sentences why Cloud TPUs use systolic arrays."}],
        "temperature": 0.0,
        "max_tokens": 128,
    }).encode(),
    headers={"Content-Type": "application/json"},
)
resp = json.loads(urllib.request.urlopen(req, timeout=120).read().decode())
print(json.dumps(resp, indent=2))
PY
head -n 25 "${OUT_DIR}/coherence_check.json"

echo "$(date -u +%H:%M:%S) 2) GSM8K 100q accuracy..."
python3 "${SCRIPT_DIR}/run_gsm8k_eval.py" \
  --base-url http://127.0.0.1:8000 \
  --model meta-models/Muse-Glimmer-1.5-30B \
  --num-samples 100 \
  --concurrency 32 \
  --max-tokens 1024 \
  --output "${OUT_DIR}/gsm8k_100q.json"

echo "$(date -u +%H:%M:%S) 3) Needle-in-a-Haystack 32K..500K accuracy..."
python3 "${SCRIPT_DIR}/"run_needle_eval.py \
  --base-url http://127.0.0.1:8000 \
  --model meta-models/Muse-Glimmer-1.5-30B \
  --lengths "32768,65536,131072,262144,500000" \
  --max-tokens 256 \
  --timeout-s 1200 \
  --output "${OUT_DIR}/needle_32k_to_500k.json"

echo "$(date -u +%H:%M:%S) 4) Full 28-case benchmark suite (128..512K + prefix caching)..."
python3 "${SCRIPT_DIR}/"run_muse_glimmer_suite.py \
  --suite all \
  --base-url http://127.0.0.1:8000 \
  --engine vllm-torchtpu \
  --label "${LABEL}" \
  --model meta-models/Muse-Glimmer-1.5-30B \
  --tokenizer "${TOKENIZER_DIR}" \
  --num-chips 8 \
  --max-isl "${MAX_ISL}" \
  --out-dir "${OUT_DIR}"

echo "$(date -u +%H:%M:%S) ALL_DONE ${LABEL}"

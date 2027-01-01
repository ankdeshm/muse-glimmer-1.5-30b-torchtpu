#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Auto-runner for Muse-Glimmer-1.5-30B DFlash2 speculative decoding on v7x-8 Flex (8xTP=2).
# Runs coherence, GSM8K 100q (capturing Prometheus spec acceptance metrics), natural-text
# interactive c=1/c=8/c=64 benchmarks (where DFlash2 achieves real multi-token acceptance),
# Needle-in-a-Haystack, and standard serving suite up to MAX_ISL.
LABEL="${1:?Usage: $0 <label> <tokenizer_dir> <out_dir> [max_isl]}"
TOKENIZER_DIR="${2:?missing tokenizer_dir}"
OUT_DIR="${3:?missing out_dir}"
MAX_ISL="${4:-131072}"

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

echo "$(date -u +%H:%M:%S) Waiting for 8 TP=2 DFlash2 replicas (${LABEL})..."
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
echo "$(date -u +%H:%M:%S) Starting prefix_router.py on :8000 across 8 replicas..."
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

echo "$(date -u +%H:%M:%S) 2) GSM8K 100q accuracy + spec acceptance telemetry..."
python3 "${SCRIPT_DIR}/run_gsm8k_eval.py" \
  --base-url http://127.0.0.1:8000 \
  --model meta-models/Muse-Glimmer-1.5-30B \
  --num-samples 100 \
  --concurrency 32 \
  --max-tokens 1024 \
  --output "${OUT_DIR}/gsm8k_100q.json"

echo "$(date -u +%H:%M:%S) 2b) Natural-text interactive speculative decode benchmark (c=1, 8, 64) + exact Prometheus spec stats..."
python3 - "${OUT_DIR}/natural_text_spec_bench.json" "${BACKENDS_CSV}" <<'PY'
import asyncio, json, re, sys, time, urllib.request
import aiohttp

out_path, backends_csv = sys.argv[1], sys.argv[2]
backends = backends_csv.split(",")

PROMPTS = [
    "Write a thorough, clean Python implementation of a lock-free ring buffer and a multi-producer work-stealing scheduler, including docstrings and edge-case tests.",
    "Derive the closed-form solution of the Black-Scholes PDE step by step, clearly defining every variable, boundary condition, and the Greeks delta, gamma, and vega.",
    "Explain the architecture of a modern distributed key-value store using Raft consensus, WAL compaction, LSM-trees, Bloom filters, and read leases in clear technical prose.",
    "Write a C++20 header-only B+ tree supporting range queries, bulk loading, and custom allocators, then explain its cache-line layout and node split complexity.",
    "Summarize the causes, major turning points, and economic consequences of the Bretton Woods monetary system from 1944 to 1971 with concrete historical dates.",
    "Solve this olympiad math problem step by step: Find all positive integers n such that n^2 + 3n + 11 is divisible by 25, and prove no other solutions exist.",
    "Design a complete PostgreSQL schema and SQL query suite for an event-sourced double-entry accounting ledger supporting multi-currency reconciliation and audit trails.",
    "Explain how flash attention, paged KV caching, and sliding-window attention interact on systolic-array accelerators like TPUs, including memory-bandwidth calculations.",
]

def scrape_spec():
    totals = {"drafts": 0.0, "draft_tokens": 0.0, "accepted_tokens": 0.0}
    per_pos = {}
    for b in backends:
        try:
            txt = urllib.request.urlopen(f"{b}/metrics", timeout=10).read().decode()
        except Exception:
            continue
        for line in txt.splitlines():
            if line.startswith("#") or "spec_decode" not in line:
                continue
            m = re.match(r'^([a-zA-Z0-9_:]+)(?:\{([^}]*)\})?\s+([0-9.eE+-]+)', line)
            if not m:
                continue
            name, labels, val = m.group(1), m.group(2) or "", float(m.group(3))
            if name.endswith("spec_decode_num_drafts_total"):
                totals["drafts"] += val
            elif name.endswith("spec_decode_num_draft_tokens_total"):
                totals["draft_tokens"] += val
            elif name.endswith("spec_decode_num_accepted_tokens_total"):
                totals["accepted_tokens"] += val
            elif "accepted_tokens_per_pos" in name:
                pm = re.search(r'position="(\d+)"', labels)
                if pm:
                    pos = int(pm.group(1))
                    per_pos[pos] = per_pos.get(pos, 0.0) + val
    return totals, per_pos

async def run_conc(conc, nreq, max_tokens=512):
    url = "http://127.0.0.1:8000/v1/chat/completions"
    before, before_pos = scrape_spec()
    sem = asyncio.Semaphore(conc)
    lat_ttft, lat_e2e, out_toks, errors = [], [], [], 0
    t0_all = time.perf_counter()
    timeout = aiohttp.ClientTimeout(total=300)
    async with aiohttp.ClientSession(timeout=timeout) as sess:
        async def one(i):
            nonlocal errors
            payload = {
                "model": "meta-models/Muse-Glimmer-1.5-30B",
                "messages": [{"role": "user", "content": PROMPTS[i % len(PROMPTS)]}],
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            async with sem:
                ts = time.perf_counter()
                first_t = None
                ctok = 0
                try:
                    async with sess.post(url, json=payload) as resp:
                        async for raw in resp.content:
                            s = raw.decode("utf-8", errors="ignore").strip()
                            if not s.startswith("data:"):
                                continue
                            data_str = s[5:].strip()
                            if data_str == "[DONE]":
                                break
                            try:
                                obj = json.loads(data_str)
                            except Exception:
                                continue
                            if first_t is None and obj.get("choices"):
                                delta = obj["choices"][0].get("delta", {})
                                if delta.get("content") or delta.get("reasoning_content"):
                                    first_t = time.perf_counter() - ts
                            if obj.get("usage"):
                                ctok = obj["usage"].get("completion_tokens", ctok)
                    e2e = time.perf_counter() - ts
                    if first_t is not None and ctok > 0:
                        lat_ttft.append(first_t * 1000.0)
                        lat_e2e.append(e2e * 1000.0)
                        out_toks.append(ctok)
                    else:
                        errors += 1
                except Exception:
                    errors += 1
        await asyncio.gather(*(one(i) for i in range(nreq)))
    wall = time.perf_counter() - t0_all
    after, after_pos = scrape_spec()
    d_drafts = after["drafts"] - before["drafts"]
    d_draft_tok = after["draft_tokens"] - before["draft_tokens"]
    d_acc_tok = after["accepted_tokens"] - before["accepted_tokens"]
    mean_acc_len = (1.0 + d_acc_tok / d_drafts) if d_drafts > 0 else 0.0
    acc_rate = (d_acc_tok / d_draft_tok) if d_draft_tok > 0 else 0.0
    tot_out = sum(out_toks)
    tpots = [(e - t) / max(1, n - 1) for e, t, n in zip(lat_e2e, lat_ttft, out_toks)]
    tpots.sort()
    lat_ttft.sort()
    return {
        "concurrency": conc,
        "num_requests": nreq,
        "completed": len(out_toks),
        "failed": errors,
        "wall_s": round(wall, 3),
        "total_output_tokens": tot_out,
        "output_tok_per_s": round(tot_out / max(wall, 1e-6), 2),
        "per_user_tok_per_s": round((1000.0 / (sum(tpots) / len(tpots))) if tpots else 0.0, 2),
        "ttft_p50_ms": round(lat_ttft[len(lat_ttft)//2], 2) if lat_ttft else 0.0,
        "tpot_mean_ms": round(sum(tpots)/len(tpots), 2) if tpots else 0.0,
        "tpot_p50_ms": round(tpots[len(tpots)//2], 2) if tpots else 0.0,
        "spec_drafts": d_drafts,
        "spec_draft_tokens": d_draft_tok,
        "spec_accepted_tokens": d_acc_tok,
        "spec_accept_rate": round(acc_rate, 4),
        "mean_tokens_per_step": round(mean_acc_len, 3),
        "accepted_per_pos_delta": {str(k): round(after_pos.get(k, 0.0) - before_pos.get(k, 0.0), 1) for k in sorted(after_pos)},
    }

async def main():
    results = []
    for conc, nreq in [(1, 8), (8, 24), (64, 128)]:
        r = await run_conc(conc, nreq, max_tokens=512)
        print(f"NAT_SPEC c={conc}: out={r['output_tok_per_s']} tok/s | per_user={r['per_user_tok_per_s']} tok/s | TPOT={r['tpot_mean_ms']}ms | mean_tok/step={r['mean_tokens_per_step']} (acc={r['spec_accept_rate']*100:.1f}%)", flush=True)
        results.append(r)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

asyncio.run(main())
PY

echo "$(date -u +%H:%M:%S) 3) Needle-in-a-Haystack accuracy (up to ${MAX_ISL})..."
NEEDLE_LEN="32768,65536,120000"
if [ "${MAX_ISL}" -ge 500000 ]; then
  NEEDLE_LEN="32768,65536,131072,262144,500000"
fi
python3 "${SCRIPT_DIR}/"run_needle_eval.py \
  --base-url http://127.0.0.1:8000 \
  --model meta-models/Muse-Glimmer-1.5-30B \
  --lengths "${NEEDLE_LEN}" \
  --max-tokens 256 \
  --timeout-s 1200 \
  --output "${OUT_DIR}/needle_eval.json"

echo "$(date -u +%H:%M:%S) 4) Standard benchmark suite up to MAX_ISL=${MAX_ISL}..."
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

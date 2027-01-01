#!/usr/bin/env python3
"""Standard benchmark suite for meta-models/Muse-Glimmer-1.5-30B on Cloud TPU v7x-8.

Covers short, mid, long (32K-128K), ultra-long (256K-512K), and prefix-caching
regimes using the exact same benchmark_serving.py harness.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

SUITES = {
    "core_cold": [
        ("isl128_osl128_c1", 128, 128, 1, 8, 0, 0.0),
        ("isl128_osl128_c64", 128, 128, 64, 192, 0, 0.0),
        ("isl128_osl128_c256", 128, 128, 256, 512, 0, 0.0),
        ("isl512_osl256_c1", 512, 256, 1, 8, 0, 0.0),
        ("isl512_osl256_c64", 512, 256, 64, 192, 0, 0.0),
        ("isl512_osl256_c256", 512, 256, 256, 512, 0, 0.0),
        ("isl1k_osl512_c1", 1024, 512, 1, 8, 0, 0.0),
        ("isl1k_osl512_c64", 1024, 512, 64, 192, 0, 0.0),
        ("isl1k_osl512_c256", 1024, 512, 256, 512, 0, 0.0),
        ("isl1k_osl512_c512", 1024, 512, 512, 1024, 0, 0.0),
        ("isl8k_osl1k_c1", 8192, 1024, 1, 6, 0, 0.0),
        ("isl8k_osl1k_c32", 8192, 1024, 32, 64, 0, 0.0),
        ("isl8k_osl1k_c128", 8192, 1024, 128, 256, 0, 0.0),
    ],
    "long_cold": [
        ("isl32k_osl1k_c1", 32768, 1024, 1, 4, 0, 0.0),
        ("isl32k_osl1k_c16", 32768, 1024, 16, 32, 0, 0.0),
        ("isl32k_osl1k_c64", 32768, 1024, 64, 128, 0, 0.0),
        ("isl64k_osl256_c1", 65536, 256, 1, 4, 0, 0.0),
        ("isl64k_osl256_c16", 65536, 256, 16, 32, 0, 0.0),
        ("isl128k_osl256_c1", 131072, 256, 1, 4, 0, 0.0),
        ("isl128k_osl256_c8", 131072, 256, 8, 16, 0, 0.0),
    ],
    "ultralong_cold": [
        ("isl256k_osl256_c1", 262144, 256, 1, 3, 0, 0.0),
        ("isl256k_osl256_c8", 262144, 256, 8, 16, 0, 0.0),
        ("isl512k_osl256_c1", 520000, 256, 1, 2, 0, 0.0),
        ("isl512k_osl256_c8", 520000, 256, 8, 8, 0, 0.0),
    ],
    "prefix_sweep": [
        ("pc_isl8k_p0_hr0_c64", 8192, 256, 64, 128, 0, 0.0),
        ("pc_isl8k_p6144_hr100_c64", 8192, 256, 64, 128, 6144, 1.0),
        ("pc_isl32k_p0_hr0_c32", 32768, 256, 32, 64, 0, 0.0),
        ("pc_isl32k_p28k_hr100_c32", 32768, 256, 32, 64, 28672, 1.0),
    ],
}


def flush_cache(base_url, engine):
    endpoints = ["/reset_prefix_cache"] if engine == "vllm-torchtpu" else ["/flush_cache"]
    for ep in endpoints:
        try:
            req = urllib.request.Request(
                base_url.rstrip("/") + ep,
                data=b"{}",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            urllib.request.urlopen(req, timeout=10).read()
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=list(SUITES.keys()) + ["all"], default="all")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--engine", choices=["vllm-torchtpu", "sglang-torchtpu"], required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--model", default="meta-models/Muse-Glimmer-1.5-30B")
    ap.add_argument("--tokenizer", default="meta-models/Muse-Glimmer-1.5-30B")
    ap.add_argument("--num-chips", type=int, default=8)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-isl", type=int, default=524288)
    ap.add_argument("--seed-base", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    bench_py = os.path.join(os.path.dirname(os.path.abspath(__file__)), "benchmark_serving.py")

    cases = []
    if args.suite == "all":
        for k in ("core_cold", "long_cold", "ultralong_cold", "prefix_sweep"):
            cases.extend(SUITES[k])
    else:
        cases = list(SUITES[args.suite])

    cases = [c for c in cases if c[1] + c[2] <= args.max_isl]
    ok = 0
    for idx, (name, isl, osl, conc, nreq, pfx, hr) in enumerate(cases, 1):
        out_path = os.path.join(args.out_dir, f"{name}.json")
        print(f"=== [{idx}/{len(cases)}] {name} (isl={isl}, osl={osl}, c={conc}, n={nreq}, pfx={pfx}, hr={hr}) ===", flush=True)
        flush_cache(args.base_url, args.engine)
        time.sleep(1)
        cmd = [
            sys.executable, bench_py,
            "--base-url", args.base_url,
            "--engine", args.engine,
            "--model", args.model,
            "--tokenizer", args.tokenizer,
            "--input-tokens", str(isl),
            "--output-tokens", str(osl),
            "--concurrency", str(conc),
            "--num-requests", str(nreq),
            "--num-chips", str(args.num_chips),
            "--seed", str(args.seed_base + idx),
            "--label", f"{args.label}:{name}",
            "--output", out_path,
        ]
        if pfx > 0:
            cmd.extend(["--prefix-tokens", str(pfx), "--hit-request-rate", str(hr)])
        rc = subprocess.run(cmd).returncode
        if rc == 0 and os.path.exists(out_path):
            d = json.load(open(out_path))
            print(
                f"  -> {d.get('output_tok_s', 0):.2f} tok/s | TTFT={d.get('ttft_ms',{}).get('p50',0):.1f}ms "
                f"| TPOT={d.get('tpot_ms',{}).get('p50',0):.2f}ms | failed={d.get('failed_requests',-1)}",
                flush=True,
            )
            ok += 1
        else:
            print(f"  !! FAILED rc={rc} for {name}", flush=True)
    print(f"SUITE_DONE: {ok}/{len(cases)} succeeded -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()

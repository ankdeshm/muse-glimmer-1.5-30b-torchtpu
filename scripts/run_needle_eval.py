#!/usr/bin/env python3
"""Long-context Needle-in-a-Haystack accuracy evaluation (32K-120K tokens).

Tests exact retrieval of a unique passkey embedded at mid-context across
multiple context lengths (default: 32K, 64K, 96K, 120K tokens) against an
OpenAI-compatible serving endpoint.
"""
import argparse
import json
import time
import urllib.request


def run_needle_case(
    base_url: str,
    model: str,
    target_tokens: int,
    passkey: str,
    depth: float = 0.5,
    timeout_s: int = 600,
    max_tokens: int = 256,
) -> dict:
    # ~10 tokens per filler sentence; calibrate with deterministic filler text.
    sentence = (
        "The telemetry archive records periodic atmospheric pressure and wind "
        "velocity measurements across coastal observation stations. "
    )
    # Approx 18 tokens per sentence -> compute count conservatively so prompt fits
    # near target_tokens without exceeding 131072 context length.
    est_tokens_per_sent = 18.0
    total_sents = max(10, int((target_tokens - 160) / est_tokens_per_sent))
    insert_at = int(total_sents * depth)

    needle = (
        f"\nIMPORTANT RECORD: The secret verification passkey for this document "
        f"is {passkey}. Remember this exact code.\n"
    )
    prefix = sentence * insert_at
    suffix = sentence * (total_sents - insert_at)
    prompt = (
        "You are a precise document reader. Read the archive below and answer "
        "the question at the end with ONLY the exact verification passkey.\n\n"
        f"{prefix}{needle}{suffix}\n\n"
        "Question: What is the exact secret verification passkey stated in the "
        "archive above? Reply with only the passkey."
    )

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed_s = time.perf_counter() - t0

    msg = data["choices"][0]["message"]
    content = (msg.get("content") or "") + " " + (msg.get("reasoning_content") or "")
    usage = data.get("usage", {})
    passed = passkey in content
    return {
        "target_tokens": target_tokens,
        "actual_prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "depth": depth,
        "passkey": passkey,
        "response": (msg.get("content") or "").strip(),
        "passed": passed,
        "latency_s": round(elapsed_s, 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:30000")
    ap.add_argument("--model", required=True)
    ap.add_argument(
        "--lengths",
        default="32768,65536,98304,122880",
        help="Comma-separated target prompt lengths in tokens",
    )
    ap.add_argument("--timeout-s", type=int, default=600)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    passkeys = [
        "ALPHA-7492-DELTA",
        "ORBIT-3816-QUARTZ",
        "COBALT-9204-PRISM",
        "ZENITH-5631-VECTOR",
        "NEBULA-8147-SIGMA",
    ]

    results = []
    for i, target in enumerate(lengths):
        pk = passkeys[i % len(passkeys)]
        res = run_needle_case(
            args.base_url,
            args.model,
            target,
            pk,
            depth=0.5,
            timeout_s=args.timeout_s,
            max_tokens=args.max_tokens,
        )
        print(
            f"[needle target={target}] prompt_toks={res['actual_prompt_tokens']} "
            f"passed={res['passed']} lat={res['latency_s']}s resp={res['response']!r}",
            flush=True,
        )
        results.append(res)

    passed_n = sum(1 for r in results if r["passed"])
    summary = {
        "model": args.model,
        "base_url": args.base_url,
        "passed": passed_n,
        "total": len(results),
        "pass_rate": round(passed_n / max(1, len(results)), 4),
        "cases": results,
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"NEEDLE SUMMARY: {passed_n}/{len(results)} ({summary['pass_rate']:.2%})", flush=True)


if __name__ == "__main__":
    main()

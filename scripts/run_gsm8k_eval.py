#!/usr/bin/env python3
"""GSM8K accuracy evaluator against an OpenAI-compatible vLLM/SGLang endpoint."""

import argparse
import concurrent.futures
import json
import re
import time
import urllib.request


def extract_number(text: str) -> str | None:
    if not text:
        return None
    m = re.findall(r"####\s*(-?\d[\d,\.]*)", text)
    if m:
        return m[-1].replace(",", "").strip().rstrip(".")
    m = re.findall(r"\\boxed\{([^}]+)\}", text)
    if m:
        nums = re.findall(r"-?\d[\d,\.]*", m[-1])
        if nums:
            return nums[-1].replace(",", "").strip().rstrip(".")
    nums = re.findall(r"-?\d[\d,\.]*", text)
    if nums:
        return nums[-1].replace(",", "").strip().rstrip(".")
    return None


def eval_one(item, base_url: str, model: str, max_tokens: int):
    idx, question, gold = item
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Solve the following math problem step by step. "
                    "End your response with '#### <final_number>'.\n\n"
                    f"Question: {question}"
                ),
            }
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        msg = data["choices"][0]["message"]
        text = msg.get("content") or msg.get("reasoning") or ""
        pred = extract_number(text)
        ok = pred is not None and gold is not None and float(pred) == float(gold)
        return {
            "idx": idx,
            "gold": gold,
            "pred": pred,
            "correct": ok,
            "latency_s": round(time.perf_counter() - t0, 3),
            "error": None,
        }
    except Exception as exc:
        return {
            "idx": idx,
            "gold": gold,
            "pred": None,
            "correct": False,
            "latency_s": round(time.perf_counter() - t0, 3),
            "error": str(exc),
        }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", default="meta-models/Muse-Glimmer-1.5-30B")
    p.add_argument("--num-samples", type=int, default=100)
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--output", required=True)
    args = p.parse_args()

    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split=f"test[:{args.num_samples}]")
    items = []
    for i, row in enumerate(ds):
        gold = extract_number(row["answer"])
        items.append((i, row["question"], gold))

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        results = list(
            ex.map(
                lambda it: eval_one(it, args.base_url, args.model, args.max_tokens),
                items,
            )
        )
    elapsed = time.perf_counter() - t0
    correct = sum(1 for r in results if r["correct"])
    errors = sum(1 for r in results if r["error"] is not None)
    acc = 100.0 * correct / len(results)
    out = {
        "model": args.model,
        "base_url": args.base_url,
        "num_samples": len(results),
        "correct": correct,
        "errors": errors,
        "accuracy_pct": round(acc, 2),
        "elapsed_s": round(elapsed, 2),
        "samples": results,
    }
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(
        f"GSM8K_DONE: {correct}/{len(results)} ({acc:.2f}%) | errors={errors} | {elapsed:.1f}s -> {args.output}"
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Capture clean phased XProf traces on a live vLLM-TorchTPU or SGLang-TorchTPU server.

Captures three distinct execution regimes into separate output subdirectories:
  1. decode_c16  : short prompt (isl=512), decode-heavy (osl=192), concurrency=16
  2. decode_c256 : short prompt (isl=512), decode-heavy (osl=192), concurrency=256
  3. prefill_32k : long prompt (isl=32768), prefill-heavy (osl=16), concurrency=8

After each phase, stops the profiler and copies the freshly written .xplane.pb
artifacts into <out_dir>/<phase>/ so each trace is cleanly isolated for
tpu-diagnostics analysis.
"""
import argparse
import asyncio
import glob
import json
import os
import random
import shutil
import time
import urllib.request

import aiohttp


WORDS = [
    "matrix", "tensor", "kernel", "memory", "bandwidth", "latency", "throughput",
    "pipeline", "compiler", "attention", "sparse", "expert", "routing", "dispatch",
    "combine", "sharding", "topology", "compute", "vector", "scalar", "buffer",
    "stream", "block", "chunk", "token", "context", "window", "prefix", "decode",
    "prefill", "batch", "worker", "slice", "fabric", "collective", "gather",
]


def make_prompt(approx_tokens: int, seed: int) -> str:
    rng = random.Random(seed)
    n_words = max(16, int(approx_tokens / 1.05))
    return " ".join(rng.choice(WORDS) for _ in range(n_words))


def post_json(url: str, payload: dict | None, headers: dict[str, str], timeout: int = 30) -> tuple[int, str]:
    body = json.dumps(payload).encode("utf-8") if payload is not None else b"{}"
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="ignore")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="ignore")
    except Exception as e:
        return 0, str(e)


def flush_cache(base_url: str, engine: str, admin_key: str) -> None:
    if engine == "vllm-torchtpu":
        post_json(f"{base_url}/reset_prefix_cache", {}, {"Content-Type": "application/json"})
    else:
        post_json(
            f"{base_url}/flush_cache",
            {},
            {"Content-Type": "application/json", "Authorization": f"Bearer {admin_key}"},
        )


async def fire_load(
    base_url: str,
    model: str,
    isl: int,
    osl: int,
    concurrency: int,
    seed_base: int,
    stop_event: asyncio.Event,
) -> int:
    url = f"{base_url.rstrip('/')}/v1/completions"
    completed = 0
    timeout = aiohttp.ClientTimeout(total=300)
    connector = aiohttp.TCPConnector(limit=max(64, concurrency + 16))
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        async def worker(wid: int):
            nonlocal completed
            idx = 0
            while not stop_event.is_set():
                prompt = make_prompt(isl, seed_base + wid * 1009 + idx * 31)
                idx += 1
                payload = {
                    "model": model,
                    "prompt": prompt,
                    "max_tokens": osl,
                    "temperature": 0.0,
                    "ignore_eos": True,
                }
                try:
                    async with session.post(url, json=payload) as resp:
                        await resp.read()
                        if resp.status == 200:
                            completed += 1
                except Exception:
                    await asyncio.sleep(0.2)

        tasks = [asyncio.create_task(worker(i)) for i in range(concurrency)]
        await stop_event.wait()
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    return completed


def list_xplanes(root: str) -> set[str]:
    return set(glob.glob(os.path.join(root, "**", "*.xplane.pb"), recursive=True))


async def capture_phase(
    phase: str,
    isl: int,
    osl: int,
    conc: int,
    warmup_s: float,
    capture_s: float,
    args,
) -> dict:
    base = args.base_url.rstrip("/")
    headers = {"Content-Type": "application/json"}
    if args.engine == "sglang-torchtpu":
        headers["Authorization"] = f"Bearer {args.admin_key}"

    flush_cache(base, args.engine, args.admin_key)
    await asyncio.sleep(1.0)

    before_files = list_xplanes(args.profile_dir)
    stop_ev = asyncio.Event()
    load_task = asyncio.create_task(
        fire_load(base, args.model, isl, osl, conc, abs(hash(phase)) % 100000, stop_ev)
    )

    print(f"[{phase}] warming up for {warmup_s}s (isl={isl}, osl={osl}, c={conc})...", flush=True)
    await asyncio.sleep(warmup_s)

    phase_prof_dir = os.path.join(args.profile_dir, phase)
    os.makedirs(phase_prof_dir, exist_ok=True)
    start_payload = (
        {"output_dir": phase_prof_dir, "num_steps": 15}
        if args.engine == "sglang-torchtpu"
        else {}
    )
    st, msg = post_json(f"{base}/start_profile", start_payload, headers, timeout=120)
    print(f"[{phase}] /start_profile -> HTTP {st} {msg[:160]}", flush=True)

    await asyncio.sleep(capture_s)

    # Drain client load first so vLLM/SGLang can flush multi-rank XProf traces cleanly without HTTP timeout
    stop_ev.set()
    completed = await load_task
    await asyncio.sleep(2.0)

    st2, msg2 = post_json(f"{base}/stop_profile", {}, headers, timeout=300)
    print(f"[{phase}] /stop_profile -> HTTP {st2} {msg2[:160]}", flush=True)
    await asyncio.sleep(5.0)

    after_files = list_xplanes(args.profile_dir)
    new_files = sorted(after_files - before_files)
    # Also check files inside phase_prof_dir
    if not new_files:
        new_files = sorted(glob.glob(os.path.join(phase_prof_dir, "**", "*.xplane.pb"), recursive=True))

    out_phase = os.path.join(args.out_dir, phase)
    os.makedirs(out_phase, exist_ok=True)
    # Multi-rank hosts write same-basename .xplane.pb where odd ranks are ~2 MB host-only
    # and even/chip-owning ranks are 250-500 MB with full /device:TPU:* planes.
    # Sort ascending by size so the largest (chip-owning TPU device trace) wins for each basename,
    # and prefer TP-0 / rank-0 when sizes are within 5%.
    new_files_ranked = sorted(
        new_files,
        key=lambda p: (os.path.getsize(p), 1 if ("TP-0-" in p or "rank0" in p) else 0),
    )
    best_by_base: dict[str, str] = {}
    for fpath in new_files_ranked:
        best_by_base[os.path.basename(fpath)] = fpath
    copied = []
    for base_name, fpath in sorted(best_by_base.items()):
        dst = os.path.join(out_phase, base_name)
        if os.path.abspath(fpath) != os.path.abspath(dst):
            shutil.copy2(fpath, dst)
        copied.append({"path": dst, "source": fpath, "bytes": os.path.getsize(dst)})
    print(f"[{phase}] completed_reqs={completed}, total_raw={len(new_files)}, kept_xplanes={len(copied)} -> {copied}", flush=True)
    return {
        "phase": phase,
        "isl": isl,
        "osl": osl,
        "concurrency": conc,
        "start_http": st,
        "completed_reqs": completed,
        "xplanes": copied,
    }


async def amain():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--engine", required=True, choices=["sglang-torchtpu", "vllm-torchtpu"])
    ap.add_argument("--model", default="meta-models/Muse-Glimmer-1.5-30B")
    ap.add_argument("--profile-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--admin-key", default="sglang-bench-admin")
    ap.add_argument("--decode-c16", type=int, default=16)
    ap.add_argument("--decode-c256", type=int, default=256)
    ap.add_argument("--prefill-c", type=int, default=8)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    phases = [
        ("decode_c16", 512, 192, args.decode_c16, 4.0, 6.0),
        ("decode_c256", 512, 192, args.decode_c256, 8.0, 8.0),
        ("prefill_32k", 32768, 16, args.prefill_c, 5.0, 12.0),
    ]
    manifest = []
    for phase, isl, osl, conc, warmup_s, capture_s in phases:
        res = await capture_phase(phase, isl, osl, conc, warmup_s, capture_s, args)
        manifest.append(res)
    with open(os.path.join(args.out_dir, "capture_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print("XPROF_CAPTURE_DONE:", os.path.join(args.out_dir, "capture_manifest.json"))


if __name__ == "__main__":
    asyncio.run(amain())

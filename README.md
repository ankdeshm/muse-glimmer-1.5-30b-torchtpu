# Muse-Glimmer-1.5-30B on Cloud TPU (TorchTPU)

Benchmarking, XProf bottleneck analysis, and serving optimization of **`meta-models/Muse-Glimmer-1.5-30B`** (`27.85B` text-only parameters under `--language-model-only`, `~29.8B` total multimodal, 1M native context, Apache 2.0) on **Cloud TPU v7x-8** (`8` chips / `16` TensorCores) across **`vllm-torchtpu`** and **`sglang-torchtpu`**, spanning BF16, Online FP8 (`W8A8`), NVFP4 (`W4A16`), `TP=8` 1M-context serving, and native **DFlash-2** block speculative decoding.

**Headline summary:** Across **10 full configurations** (`296` benchmark JSONs, `0` failed requests, `95–97%` GSM8K, `100%` Needle-in-a-Haystack up to `1M` tokens; `n=1` server launch per config), XProf-guided tuning raised **`vllm-torchtpu`** peak autoregressive throughput **`2.12×`** over BF16 baseline (from `13,960.0` to **`29,562.5 tok/s`** / **`3,695.3 tok/s/chip`** at `1K/512 c=512`) and fixed **`sglang-torchtpu`**'s `c=512` SMEM cliff for a **`3.99×`** jump (`6,176.4 → 24,659.3 tok/s`, with Opt 2 reaching `22,159.0 tok/s` and `-0.89 ms` lower `c=1` TPOT). **SGLang Opt 2** leads `8×TP=2` long-context serving from `32K` to `512K` (**`+45.3%`** throughput and **`1.49×`** faster TTFT at `512K c=8` vs vLLM `8×TP=2`), **`vllm-torchtpu 2×TP=8`** serves verified cold **`1M` context** (`75.20 s` cold TTFT, `13.72 ms` TPOT, `5/5` Needle; `27.44 s` cold `512K` TTFT = **`2.49×`** faster than vLLM `8×TP=2`), and **DFlash-2 speculative decoding** lifts single-user natural-text decode speed to **`397.1 tok/s/user`** on vLLM (**`2.46×`** matched per-user/TPOT speedup vs vLLM FP8 autoregressive) and **`387.1 tok/s/user`** on SGLang (**`3.07×`** matched per-user/TPOT speedup vs SGLang Opt 2).

---

## Model, License, Framework & Hardware

| Component | Details |
| :--- | :--- |
| **Target Model** | [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (Meta Superintelligence Labs, `--language-model-only`: `27.85B` served text parameters including `o_gate`; `~29.8B` total with unused vision tower) |
| **Variants Tested** | BF16 weights (`Muse-Glimmer-1.5-30B`), Online FP8 `W8A8` (`QUANTIZE_ON_LOAD_PREFIXES="self_attn,mlp"` / `--quantization fp8`), Pre-quantized NVFP4 `W4A16` (`Muse-Glimmer-1.5-30B-NVFP4`), DFlash-2 5-layer assistant (`Muse-Glimmer-1.5-30B-assistant`, block size `16`) |
| **Architecture** | Dense hybrid causal LM: **52 layers** in a 3:1 layout (**39 SWA** `window=2048` RoPE `theta=500000` + **13 Full NoPE** `rope_theta=0`), `hidden_size=6656`, `intermediate_size=19968` (SiLU), **16:1 GQA** (`32` Q heads, `2` KV heads, `head_dim=128`), `o_gate` output gating, `vocab_size=202048`, `max_position_embeddings=1,048,576` (`1M`) |
| **License & Usage Terms** | **Apache License 2.0** (`LICENSE` and `USAGE_POLICY.md` at [`huggingface.co/meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B); commercial use, modification, redistribution, and benchmarking permitted under Apache 2.0 with standard attribution; no territorial or company-size restrictions) |
| **Frameworks** | PyTorch/TPU (`torch_tpu`): `vllm-torchtpu` and `sglang-torchtpu`, FP8 KV cache (`fp8` / `fp8_e4m3`), Pallas Ragged Paged Attention (`RPAd`/`RPAm`, `pallas_tpu_rpa_batched` + `pallas_tpu_rpa_v3` for DFlash-2 draft), DVFS P-state 7 |
| **Hardware Evaluated** | **Cloud TPU v7x-8** (`2×2×2` topology: `2` hosts × `4` chips/host = `8` chips / `16` TensorCores; `192 GiB` HBM3E & `7,380 GB/s` per chip / `96 GiB` [`94.74 GiB` usable] per TensorCore; `2,307 TFLOPs` BF16 / `4,614 TFLOPs` FP8 per chip; `64 MiB` VMEM per TensorCore; `1,200 GB/s` bidirectional ICI per chip) [^1][^2]. Topologies evaluated: **`8×TP=2`** (`4` independent 1-chip replicas/host, intra-chip die-to-die link, zero ICI hops) and **`2×TP=8`** (`1` 4-chip host per replica for `1M` context, `--max-num-batched-tokens 16384`) |

---

## Main Results

*Methodology note: Each configuration is an `n=1` deployment with unmeasured run-to-run variance; deltas `<3%` (e.g., DFlash-2 `c=1`/`c=8` vLLM vs. SGLang) are treated as near-ties.*

### 1. Best Configuration by Workload Regime (TPU v7x-8, 8 Chips)

| Workload Regime | Best Measured Config | Output Throughput | Per-Chip | TTFT p50 | TPOT Mean | Comparison vs Baseline |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Peak Autoregressive (`1K/512 c=512`)** | **vLLM FP8 Opt (`8×TP=2`, `bkv=1024`)** | **29,562.5 tok/s** | **3,695.3 tok/s** | 773 ms | 15.23 ms | **`2.12×`** vs vLLM BF16 (`13,960.0`), **`1.83×`** vs vLLM FP8 default `bkv=32768` (`16,164.6`) |
| **Short-Prompt Burst (`128/128 c=256`, Autoreg.)** | **vLLM FP8 Opt (`8×TP=2`, `bkv=1024`)** | **25,385.4 tok/s** | **3,173.2 tok/s** | 206 ms | 8.08 ms | **`2.29×`** vs vLLM BF16 (`11,090.7`), `+14.4%` vs SGLang Opt 2 (`22,188.1`) |
| **Interactive Natural Text (`c=1`, Speculative)** | **vLLM / SGLang FP8 + DFlash-2 (`8×TP=2`)** | **392.3 / 380.1 tok/s** | 49.0 / 47.5 tok/s | 19.4 / 25.9 ms | **2.52 / 2.58 ms** (`397.1 / 387.1` tok/s/u) | **`2.46×`** (vLLM) / **`3.07×`** (SGLang) matched per-user/TPOT speedup vs own FP8 Autoreg. (`161.5 / 126.1 tok/s/u`); engines within `2.6%` (near-tie) |
| **Multi-User Natural Text (`c=64`, Speculative)** | **vLLM / SGLang FP8 + DFlash-2 (`8×TP=2`)** | **10,585.6 / 10,204.8 tok/s** | 1,323.2 / 1,275.6 tok/s | 324.8 / 72.5 ms | 4.45 / 4.92 ms | Measured on `~30`-token natural prompts (`n=128`, `512` out); cf. autoregressive `1K/512 c=64` (`n=192`): `8,506.6` (vLLM) / `7,325.0 tok/s` (SGLang) |
| **Long Context (`32K c=64`, `8×TP=2`)** | **SGLang FP8 Opt 2 (`ps=512`, `small_m=0`)** | **3,945.4 tok/s** | **493.2 tok/s** | 4.17 s | 11.90 ms | **`+18.1%`** vs vLLM FP8 Opt (`3,340.2 tok/s`), **`+69.1%`** vs vLLM BF16 (`2,332.8`) |
| **Ultra-Long Context (`512K c=8`, `8×TP=2`)** | **SGLang FP8 Opt 2 (`ps=512`, `small_m=0`)** | **41.5 tok/s** | **5.2 tok/s** | **45.94 s** | **8.59 ms** | **`+45.3%`** (`1.45×`) throughput & **`1.49×`** faster TTFT vs vLLM FP8 Opt (`28.5 tok/s`, `68.44 s` TTFT) |
| **Cold `1M` Context & Lowest Autoreg. TTFT/TPOT** | **vLLM FP8 `2×TP=8` (`1M`, `bkv=1024`)** | **3.25 tok/s** (`1M` cold) / **233.9 tok/s** (`512/256` cold) | 0.41 / 29.2 tok/s | **75.20 s** (`1M` cold) / **27.44 s** (`512K` cold) | **13.72 ms** (`1M`) / **4.14 ms** (`512`) | **`2.49×`** faster cold `512K` TTFT vs vLLM `8×TP=2` (`68.37 s`), **`1.63×`** vs SGLang Opt 2 (`44.77 s`); **`1.49×`** lower `c=1` decode TPOT vs `8×TP=2` (`6.19 ms`) |

### 2. Full 10-Run Summary Matrix (TPU v7x-8, Zero Failed Requests Across All 296 JSONs)

| # | Engine & Configuration | Topology | Max Ctx | GSM8K (100q) | Needle Pass (Actual Max Tokens) | `1K/512 c=1` (agg `tok/s` / TPOT) | `1K/512 c=512` (agg `tok/s` / TPOT) | `64K c=16` (`tok/s` / TTFT p50) | `512K c=8` (`tok/s` / TTFT p50) |
| :-: | :--- | :--- | :-: | :-: | :-: | ---: | ---: | ---: | ---: |
| 1 | vLLM BF16 Baseline (`fp8` KV) | `8×TP=2` | 512K | 97% | 5/5 (`444.5K`) | 97.2 / 10.14 ms | 13,960.0 / 33.85 ms | 399.8 / 5.67 s | 26.2 / 74.87 s |
| 2 | vLLM Online FP8 (`bkv=32768` default) | `8×TP=2` | 512K | 96% | 5/5 (`444.5K`) | 148.5 / 6.62 ms | 16,164.6 / 29.58 ms | 530.2 / 4.41 s | 28.9 / 68.41 s |
| 3 | **vLLM Online FP8 Opt (`bkv=1024`)** | `8×TP=2` | 512K | 95% | 5/5 (`444.5K`) | 158.6 / 6.19 ms | **29,562.5 / 15.23 ms** | 533.6 / 4.40 s | 28.5 / 68.44 s |
| 4 | vLLM NVFP4 `W4A16` (`bkv=1024`) | `8×TP=2` | 512K | 96% | 5/5 (`444.5K`) | 121.1 / 8.01 ms | 21,656.2 / 19.58 ms | 330.8 / 7.72 s | 22.9 / 85.34 s |
| 5 | **vLLM Online FP8 + DFlash-2 (`k=15`)** | `8×TP=2` | 128K | 96% | 3/3 (`106.7K`) | 392.3* (`397.1/u`) / 2.52 ms* | 36,717.9† / 9.51 ms† | 653.8† / 4.57 s | — |
| 6 | **vLLM Online FP8 `1M` (`bkv=1024`)** | `2×TP=8` | **1M** | 97% | **5/5 (`999.2K`)** | **233.9‡ / 4.14 ms‡** | — (`1K c=64` warm: 7,200.6) | — (`1M c=1` cold: 3.25 / 75.20 s) | — (`512K c=1` cold: 8.60 / 27.44 s) |
| 7 | SGLang FP8 Baseline (`page_size=256`) | `8×TP=2` | 512K | 97% | 5/5 (`502.3K`) | 121.6 / 8.08 ms | 6,176.4 / 80.27 ms | 588.9 / 3.75 s | 36.3 / 52.89 s |
| 8 | SGLang FP8 Opt 1 (`ps=512`, `small_m=1`) | `8×TP=2` | 512K | 95% | 5/5 (`502.3K`) | 111.7 / 8.82 ms | 24,659.3 / 17.43 ms | 588.0 / 3.63 s | 40.7 / 46.49 s |
| 9 | **SGLang FP8 Opt 2 (`ps=512`, `small_m=0`)** | `8×TP=2` | 512K | 96% | 5/5 (`444.5K`) | 123.9 / 7.93 ms | 22,159.0 / 18.70 ms | **611.4 / 3.53 s** | **41.5 / 45.94 s** |
| 10 | **SGLang FP8 + Native DFlash-2 (`k=15`)** | `8×TP=2` | 128K | 95% | 3/3 (`106.7K`) | 380.1* (`387.1/u`) / 2.58 ms* | 30,208.4† / 12.38 ms† | **758.2† / 3.59 s** | — |

*\*Natural-text interactive prompts (`natural_text_spec_bench.json`, `~30` in / `512` out tokens, `c=1`: aggregate `output_tok_per_s`, `per_user_tok_per_s`, and mean TPOT). Synthetic fixed-token prompts inflate speculative acceptance (`1,084.7` / `1,025.2 tok/s` at `1K/512 c=1`); see `APPENDIX.md`. †Synthetic serving suite with DFlash-2 enabled. ‡Run 6 true cold (`hit=0.0`) values: `512/256 c=1` (`233.9 tok/s`, `4.14 ms` TPOT), `512K c=1` cold (`27.44 s` TTFT), `1M c=1` cold (`75.20 s` TTFT); Run 6's `1K/512 c=1` had `49.7%` prefix-cache hits (`236.9 tok/s`, `4.15 ms` TPOT) — see `APPENDIX.md` Section 1A #6.*

### 3. Visual Overview

![Autoregressive Throughput & Latency Scaling](assets/v7x8_throughput_scaling.png)
![Long-Context Scaling 32K to 1M](assets/v7x8_long_context_scaling.png)
![DFlash-2 Speculative Decoding](assets/v7x8_dflash2_speculative.png)
![XProf-Driven Optimization Progression](assets/v7x8_optimization_ladder.png)

---

## How to Reproduce

All launch and benchmark scripts under [`scripts/`](scripts/) resolve repo-relative paths automatically and default to Hugging Face model IDs (override via `MODEL_PATH` / `DRAFT_PATH` for local or GCS-mounted checkpoints).

### 1. vLLM-TorchTPU Online FP8 (`8×TP=2`, `bkv=1024`, Peak Autoregressive)
```bash
# Run on each of the 2 TPU v7x-8 hosts (launches 4 independent 1-chip TP=2 servers on ports 8001..8004)
MODEL_PATH=meta-models/Muse-Glimmer-1.5-30B \
  bash scripts/launch_vllm_fp8_4x_tp2_per_pod.sh 524288 fp8 1024

# Start the multi-replica router on host 0 (replace HOST0_IP / HOST1_IP)
python3 scripts/prefix_router.py --port 8000 --mode least_inflight \
  --backends "http://HOST0_IP:8001,http://HOST0_IP:8002,http://HOST0_IP:8003,http://HOST0_IP:8004,http://HOST1_IP:8001,http://HOST1_IP:8002,http://HOST1_IP:8003,http://HOST1_IP:8004"

# Run the serving suite, GSM8K, and Needle-in-a-Haystack
python3 scripts/run_muse_glimmer_suite.py --suite core_cold \
  --base-url http://127.0.0.1:8000 --engine vllm-torchtpu \
  --label vllm_fp8_8x_tp2_512k_bkv1024 --model meta-models/Muse-Glimmer-1.5-30B \
  --tokenizer meta-models/Muse-Glimmer-1.5-30B --num-chips 8 --out-dir results/local_run
```

### 2. SGLang-TorchTPU Online FP8 Opt 2 (`8×TP=2`, `page_size=512`, `SMALL_M=0`, Long-Context Leader)
```bash
# Run on each of the 2 TPU v7x-8 hosts (serves 4 internal DP replicas of TP=2 on port 30001)
MODEL_PATH=meta-models/Muse-Glimmer-1.5-30B \
  bash scripts/launch_sglang_fp8_opt2_4x_tp2_per_pod.sh

# Start the 2-host router on host 0 (replace HOST0_IP / HOST1_IP)
python3 scripts/prefix_router.py --port 8000 --mode least_inflight \
  --backends "http://HOST0_IP:30001,http://HOST1_IP:30001"
```

### 3. Native DFlash-2 Speculative Decoding (`8×TP=2`, Interactive Leader)
```bash
# vLLM-TorchTPU + DFlash-2 (applies patches/patch_dflash2_tpu.py automatically; route ports 8001..8004 on both hosts)
MODEL_PATH=meta-models/Muse-Glimmer-1.5-30B \
DRAFT_PATH=meta-models/Muse-Glimmer-1.5-30B-assistant \
  bash scripts/launch_vllm_dflash2_4x_tp2_per_pod.sh fp8 131072 fp8 1024 15

# SGLang-TorchTPU + Native DFlash-2 (4 independent TP=2 DP=1 servers/host on ports 30001..30004)
MODEL_PATH=meta-models/Muse-Glimmer-1.5-30B \
DRAFT_PATH=meta-models/Muse-Glimmer-1.5-30B-assistant \
  bash scripts/launch_sglang_fp8_dflash2_4x_tp2_per_pod.sh

# Route all 8 SGLang DFlash-2 endpoints on host 0
python3 scripts/prefix_router.py --port 8000 --mode least_inflight \
  --backends "http://HOST0_IP:30001,http://HOST0_IP:30002,http://HOST0_IP:30003,http://HOST0_IP:30004,http://HOST1_IP:30001,http://HOST1_IP:30002,http://HOST1_IP:30003,http://HOST1_IP:30004"
```

### 4. Ultra-Long `1M` Context (`2×TP=8`, vLLM-TorchTPU)
```bash
# Run on each of the 2 TPU v7x-8 hosts (1 replica per 4-chip host, 1,048,576 context)
MODEL_PATH=meta-models/Muse-Glimmer-1.5-30B \
  bash scripts/launch_vllm_fp8_1x_tp8_1m_per_pod.sh

# Run full automated 1M evaluation (flushes /reset_prefix_cache before every cold cell)
HOST0_IP=<HOST0_IP> HOST1_IP=<HOST1_IP> bash scripts/run_muse_tp8_1m_auto.sh
```

### 5. Regenerate Charts from Raw JSONs
```bash
uv run --with matplotlib --with numpy python3 scripts/generate_charts.py
```

---

## Detailed Analysis & Raw Artifacts

- **[`APPENDIX.md`](APPENDIX.md):** Complete 10-run per-cell tables (including verified cold `*_cold.json` vs. warm prefix-hit cells for Run 6), XProf optimization progressions, what worked vs. what regressed (`SMALL_M=1`, NVFP4 `W4A16` dequant + stack overhead, `bkv=32768 → 1024`, `page_size=256 → 512`, `DRAFT_KV_RING=0` + `pallas_tpu_rpa_v3`), patches, and methodology notes.
- **[`comparisons/v7x-8-vllm-vs-sglang.md`](comparisons/v7x-8-vllm-vs-sglang.md):** Side-by-side `vllm-torchtpu` vs. `sglang-torchtpu` analysis across Autoregressive, Long-Context (`32K–512K`), `1M`, and DFlash-2 speculative serving.
- **[`results/v7x-8/`](results/v7x-8/):** All `296` raw benchmark JSONs and `tpu-agent-suite` roofline + XProf diagnostic reports under [`results/v7x-8/tpu-agent-suite/`](results/v7x-8/tpu-agent-suite/).

---

## References

[^1]: Google Cloud TPU v7x (Ironwood) Architecture & Specifications: https://docs.cloud.google.com/tpu/docs/tpu7x
[^2]: Google Cloud TPU v7x Performance Guide & System Architecture: https://docs.cloud.google.com/tpu/docs/ironwood-performance and https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm

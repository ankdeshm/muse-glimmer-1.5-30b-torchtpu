# XProf Diagnostic Report: SGLang-TorchTPU Run 8 Opt 1 (`meta-models/Muse-Glimmer-1.5-30B`, Online FP8 W8A8 + FP8 KV, `8×TP=2`, `page_size=512`, `512K` Context) on Cloud TPU `v7x-8`

**Profiler:** `xprof 2.24.4` (offline analysis of 4 `.xplane.pb` traces; `captured=false`, zero TPU jobs launched)  
**Model:** `meta-models/Muse-Glimmer-1.5-30B` (`--language-model-only`, 52 dense GQA-16:1 layers = 39 sliding-window `sw=2048` + 13 full NoPE, `hidden_size=6656`, `intermediate_size=19968`, `32 Q / 2 KV heads` [`16 Q / 1 KV` per TP=2 TC], `head_dim=128`, `vocab_size=202048`, gated attention `o_gate` `6656→2048`/TC)  
**Run 8 Opt 1 Launch Recipe (`scripts/launch_sglang_fp8_opt1_4x_tp2_per_pod.sh`):** SGLang-TorchTPU `8×TP=2` (`4` independent 1-chip TP=2 replicas/host × `2` hosts on TPU `v7x-8`, 16 TCs total), `--quantization fp8`, `--kv-cache-dtype fp8_e4m3`, `--attention-backend pallas_tpu_rpa_batched`, `--page-size 512`, `--context-length 524288`, `--chunked-prefill-size 8192`, `--max-running-requests 64`, `--enable-torch-compile`, `--mem-fraction-static 0.85`, `SGLANG_TPU_USE_SEQ_ALONG_LANE_KV=1`, **`SGLANG_TPU_ENABLE_FP8_LINEAR_SMALL_M_KERNEL=1`**, **`SGLANG_TPU_RPA_EXP2_SOFTMAX=1`**, **`SGLANG_TPU_RPA_SKIP_FULL_TILE_MASK=1`**, and 11-flag `LIBTPU_INIT_ARGS` (`--xla_tpu_dvfs_p_state=7`, async collective fusion, latency-hiding scheduler `rerun=10`, collective matmul `post_spmd_conservative`, SparseCore collective offload `=false`).  
**Comparison Baseline (Run 7, `scripts/launch_sglang_fp8_4x_tp2_per_pod.sh`):** Identical serving flags except `--page-size 256`, no `SMALL_M_KERNEL` / `EXP2_SOFTMAX` / `SKIP_FULL_TILE_MASK`, and `LIBTPU_INIT_ARGS="--xla_tpu_dvfs_p_state=7"` only. Baseline op timings verified directly from Run 7 Chrome traces under `results/v7x-8/xprof/sglang_fp8_8x_tp2_512k/` and serving benchmark JSONs under `results/v7x-8/sglang_fp8*_8x_tp2_512k/`.

> **Measured vs. Inferred Discipline:** Every duration, op count, tensor shape, memory footprint, DVFS P-state, and hardware counter below is **measured directly** from the 4 Opt 1 `.xplane.pb` traces via `xprof 2.24.4` (and compared against Run 7 traces and benchmark JSONs). Root causes, projections, and next-run recommendations are explicitly marked **inferred** or **modelled**.

---

## 1. Executive Summary & Answers to the Three Diagnostic Questions

### Question (1): Why `decode_bs1` Regressed by `+0.74 ms/step` (`8.08 → 8.82 ms`) Relative to Run 7 Baseline

**[Measured + Inferred — Airtight Root Cause]:** The `+0.74 ms/step` regression (`8.024 → 8.762 ms` main forward = **`+0.738 ms`**; `8.091 → 8.828 ms` forward-to-forward = **`+0.737 ms`**; benchmark `isl128_osl128_c1` & `isl1k_osl512_c1` p50 TPOT `8.08 → 8.82 ms` = **`+0.74 ms`**) is **100% caused by `SGLANG_TPU_ENABLE_FP8_LINEAR_SMALL_M_KERNEL=1`** (`sglang_tpu/kernels/fp8_linear_small_m.py:58`). Neither `--page-size 512` nor the XLA collective flags caused the regression — both were **net faster** in `decode_bs1`.

`SGLANG_TPU_ENABLE_FP8_LINEAR_SMALL_M_KERNEL=1` replaces standard XLA `convolution fusion` FP8 linears (`fp8_linear.py:411`) with Pallas `tpu_custom_call` kernels for `M ≤ 16`, inflicting a **two-pronged penalty totaling `+0.91 ms/step` net** (even after subtracting `~0.62 ms` saved from skipping online FP8 activation quantization and faster tiny Q/K/V kernels):

1. **Prong A — Pallas `fp8_linear_small_m` kernel bodies are slower than XLA's compiled `convolution fusion` on the three largest GEMM shapes (`+0.835 ms/step` gross):**
   - **MLP Gate+Up (`6656×19968`, 52×):** `2.257 ms` (`43.40 µs/L`, XLA `convolution fusion`, ~3,062 GB/s = 83% HBM BW) → **`2.851 ms` (`54.83 µs/L`, Pallas `small_m`, ~2,424 GB/s = 66% HBM BW)** = **`+0.594 ms` (`+26.3%` slower)**.
   - **Attention `O_proj` (`2048×6656`, 52×):** `0.086 ms` (`1.66 µs/L`, XLA `convolution fusion`) → **`0.246 ms` (`4.73 µs/L`, Pallas `small_m`)** = **`+0.160 ms` (`+185%` slower)**.
   - **MLP Down (`9984×6656`, 52×):** `1.217 ms` (`23.39 µs/L`, XLA `convolution fusion`) → **`1.298 ms` (`24.97 µs/L`, Pallas `small_m`)** = **`+0.081 ms` (`+6.7%` slower)**.
2. **Prong B — `18.7×` explosion in exposed HBM→VMEM `copy-done` DMA stalls (`0.045 ms → 0.840 ms/step`, `+0.795 ms/step`) directly forced by `fp8_linear_small_m`'s `S(1)` VMEM operand constraints:**
   - Every `fp8_linear_small_m` custom call requires its activation, weight (for `6656×2048` and `2048×6656`), and `f32` weight-scale operands in VMEM (`S(1)`). Timeline inspection proves XLA scheduled `copy-start` and `copy-done` **back-to-back with `0.00–0.01 µs` overlap gap** (100% exposed stalls!):
     - `f8e4m3fn[6656,2048] S(1)` (53× `13.63 MB` `o_gate`/Q weights @ `4.91 µs`): **`+0.260 ms/step`**.
     - `f8e4m3fn[2048,6656] S(1)` (52× `13.63 MB` `o_proj` weights @ `4.90 µs`, vs. Run 7 `0.22 µs` / `0.0115 ms` where XLA hid 94% of the DMA behind `RPAd`+`RPAm`): **`+0.243 ms/step`** (`0.255 ms` total; combined with kernel time, `o_proj` alone regressed `5.5×` from `1.88 µs/L` to `10.34 µs/L`).
     - `bf16[1,6656] S(1)` (187× activation copies @ `0.80 µs`): **`+0.150 ms/step`**. Because `RMSNorm` (`fusion.*.x_ref`) writes to HBM and opaque custom calls block fusion, XLA copies the *exact same* `bf16[1,6656]` tensor from HBM to VMEM **three separate times per layer** for Q, K, and V (`copy-done.283/.284/.285`), plus a 4th copy (`copy-done.282`) for `o_gate`.
     - `f32[19968/6656/2048,1] S(1)` (260× scale copies): **`+0.135 ms/step`**.
   - **Self-Contained Smoking Gun Within Run 8 Opt 1 Alone:** In Opt 1 `decode_bs1` (`M=1`, `small_m` ON), FP8 linears + their forced `S(1)` `copy-done` stalls take **`5.579 ms/step`**. In Opt 1 `decode_bs32` (`M=32`, `small_m` OFF — standard XLA `fp8_linear.py:411` runs), all 52L FP8 linears + online ActQuant + weight/scale `copy-done` take only **`4.540 ms/step`** (`-1.039 ms` faster for `32×` more tokens!), making **`decode_bs1` (`8.762 ms` fwd) `0.688 ms` slower than `decode_bs32` (`8.074 ms` fwd)**!
   - **Cross-Benchmark Confirmation:** Across the entire 28-point serving suite, **every** point with `bs/replica ≤ 16` (`c=1, 8, 16, 32, 64, 128`) regressed by `+0.50` to `+0.89 ms` TPOT, whereas `c=256` (`bs=32/replica`, where `small_m` turns off) improved (`9.86 → 9.74 ms`, `-0.12 ms` on `isl128_osl128_c256`).
3. **Why `--page-size 512` and XLA Collective Flags Are Ruled Out [Measured]:**
   - **`--page-size 512` + `exp2_softmax=1` + `skip_full_tile_mask=1`:** **Net `-0.059 ms` FASTER** in `decode_bs1`. Active `RPAd` dropped **`-29.8%`** (`0.580 → 0.407 ms`: `11.15 → 7.95 µs/L` SWA, `11.17 → 7.49 µs/L` Full), partially offset by dead `RPAm` (still invoked 52× on decode-only steps!) growing `+0.113 ms` (`0.732 → 0.845 ms`).
   - **11-Flag `LIBTPU_INIT_ARGS` Collectives:** In `decode_bs1`, 105× `distributed_all_reduce` + 1× LM `all-reduce` ran **`-0.118 ms` FASTER** (`0.436 ms` @ `4.11 µs` → `0.318 ms` @ `2.99 µs`). However, across all 4 phases (including `prefill_32k`), **`analyze_async_overlap` confirms ZERO async collectives** (`all-reduce-start/done`, `reduce-scatter`, `all-gather`) and **ZERO SparseCore offload** (explicitly disabled via `=false`). `torch.distributed.all_reduce` remains a synchronous blocking HLO `all-reduce`.

### Question (2): Verification of `bs=64` `batched_rpa` SMEM Cliff Elimination (`--page-size 512`) & Exact RPA Timings

> **CRITICAL CAPTURE DISCREPANCY IN `decode_bs64/tp0_dp0.xplane.pb` [Measured]:**  
> **`decode_bs64/tp0_dp0.xplane.pb` DID NOT CAPTURE `bs=64`!** Host `step[...]` metadata and HLO custom-call shapes prove that **both `decode_bs32` and `decode_bs64` captured `step[DECODE bs=25]`** (`num_reqs=25`, `padded_total_num_scheduled_tokens=32`), executing the **exact same `bs=32` compiled graph** (`vocab_parallel_embedding_L500_split13_fwd(8624706782313359692)` with `serve.num_seqs=32, serve.total_q_tokens=32, serve.num_page_indices=32800`). They are distinct captures (different request IDs `bd418047...` vs. `10baacf3...` and different KV lengths `292..311` vs. `365..384`), likely because the capture driver sent `100` concurrent prompts to a 4-DP host (`25/DP`) instead of `256` (`64/DP`).

Despite the `decode_bs64` capture hitting the `bs=32` bucket, **two independent measurements verify that `--page-size 512` eliminated the 512 KiB `page_indices` SMEM spill cliff:**
1. **Direct `seqs=64, page_size=512` HLO Proof in Opt 1 `prefill_32k` [Measured]:** Both `RPAd` and `RPAm` in `prefill_32k` compiled with `serve.num_seqs=64, serve.page_size=512, serve.num_page_indices=65600` (`65,600 × 4 B = 256.25 KiB`, halved from Run 7's `131,136 × 4 B = 512.25 KiB > 512 KiB` spill cliff). Idle `RPAd` at `seqs=64, p=512` ran cleanly in **`7.24 µs/L` (SWA) / `6.92 µs/L` (Full)** (`0.373 ms/step`).
2. **End-to-End `c=512` (`bs=64/replica`) Serving Benchmark Proof (`isl1k_osl512_c512.json`) [Measured]:**
   - **Run 7 (`page_size=256`, SMEM spill cliff):** p50 TPOT **`80.32 ms`**, p50 ITL **`78.15 ms`** (matching Run 7 `decode_bs64_cliff` trace `78.108 ms` f2f, `67.78 ms` = `89.8%` in `RPAd`), throughput **`6,176.4 tok/s`**.
   - **Run 8 Opt 1 (`page_size=512`):** p50 TPOT **`17.47 ms`** (**`-62.85 ms`**), p50 ITL **`15.02 ms`** (**`-63.13 ms`**), throughput **`24,659.3 tok/s`** (**`3.993×` speedup**).
   - *Open diagnostic item:* Because `decode_bs64/tp0_dp0.xplane.pb` only reached `bs=25 → bucket 32` (`8.073 ms` fwd), a true `bs=64` (`num_rids > 32`) trace on `tp0_dp0` is still needed to attribute the remaining `+6.76 ms` gap between `isl1k_osl512_c256` ITL (`8.26 ms`) and `isl1k_osl512_c512` ITL (`15.02 ms`).

#### Exact Measured `batched_rpa` Per-Layer and Per-Step Timings (Run 8 Opt 1 vs. Run 7 Baseline)

| Trace / Regime | Compiled `seqs` / `page_size` / `num_page_indices` (SMEM) | Actual `bs` / `kv_len` | Active `RPAd` SWA (39L) | Active `RPAd` Full (13L) | **Total `RPAd` / Step** | Dead/Active `RPAm` SWA (39L) | Dead/Active `RPAm` Full (13L) | **Total `RPAm` / Step** | `rpa_metadata_schedule` (4×) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Run 7 `decode_bs1`** | `1 / p256 / 2,049` (8.0 KiB) | `bs=1` | `11.15 µs/L` (`0.435 ms`) | `11.17 µs/L` (`0.145 ms`) | **`0.580 ms`** | `14.23 µs/L` (`0.555 ms`, dead) | `13.59 µs/L` (`0.177 ms`, dead) | **`0.732 ms`** (dead) | `5.79 µs` (`0.023 ms`) |
| **Run 8 `decode_bs1`** | `1 / p512 / 1,025` (4.0 KiB) | `bs=1`, `kv=275–294` | **`7.95 µs/L`** (`0.310 ms`) | **`7.49 µs/L`** (`0.097 ms`) | **`0.407 ms`** (**`-29.8%`**) | **`16.70 µs/L`** (`0.651 ms`, dead) | **`14.89 µs/L`** (`0.194 ms`, dead) | **`0.845 ms`** (dead, `+15.4%`) | `5.98 µs` (`0.024 ms`) |
| **Run 8 `prefill_32k` dec tail** | `1 / p512 / 1,025` (4.0 KiB) | `bs=1`, `kv=36,006–36,013` | `9.29 µs/L` (`0.362 ms`) | `8.05 µs/L` (`0.105 ms`) | **`0.467 ms`** (`+60 µs` @ 36K) | `16.67 µs/L` (`0.650 ms`, dead) | `14.88 µs/L` (`0.193 ms`, dead) | **`0.843 ms`** (dead) | `6.21 µs` (`0.025 ms`) |
| **Run 7 `decode_bs32`** | `32 / p256 / 65,568` (256.1 KiB) | `bs=20` (`bucket=32`) | `22.18 µs/L` (`0.865 ms`) | `22.16 µs/L` (`0.288 ms`) | **`1.153 ms`** | `8.16 µs/L` (`0.318 ms`, dead) | `6.95 µs/L` (`0.090 ms`, dead) | **`0.408 ms`** (dead) | `5.24 µs` (`0.021 ms`) |
| **Run 8 `decode_bs32`** | `32 / p512 / 32,800` (128.1 KiB) | `bs=25`, `kv=292–311` | **`21.69 µs/L`** (`0.846 ms`) | **`19.20 µs/L`** (`0.250 ms`) | **`1.096 ms`** (**`-4.9%`** w/ `+25%` reqs) | **`5.83 µs/L`** (`0.227 ms`, dead) | **`17.93 µs/L`** (`0.233 ms`, dead) | **`0.460 ms`** (dead) | `5.47 µs` (`0.022 ms`) |
| **Run 7 `decode_bs64_cliff`** | `64 / p256 / 131,136` (**512.25 KiB SPILL!**) | `bs=64` | `1,312.0 µs/L` (`49.46 ms`) | `1,453.9 µs/L` (`18.32 ms`) | **`67.78 ms` (`89.8%`!)** | `12.79 µs/L` (`0.483 ms`, dead) | `11.35 µs/L` (`0.143 ms`, dead) | **`0.626 ms`** (dead) | `8.38 µs` (`0.030 ms`) |
| **Run 8 `decode_bs64`*** | `32 / p512 / 32,800` (128.1 KiB) | **`bs=25`** (`bucket=32`!), `kv=365–384` | **`21.70 µs/L`** (`0.847 ms`) | **`19.20 µs/L`** (`0.250 ms`) | **`1.096 ms`** *(bucket 32!)* | **`5.83 µs/L`** (`0.227 ms`, dead) | **`17.92 µs/L`** (`0.233 ms`, dead) | **`0.460 ms`** (dead) | `5.47 µs` (`0.022 ms`) |
| **Run 7 `prefill_32k` (`8K`)** | `64 / p256 / 131,136` (512.25 KiB) | `bs=1, T=8192` | `22.66 µs/L` (`0.793 ms`, idle) | `22.86 µs/L` (`0.274 ms`, idle) | `1.067 ms` *(idle, 47L)* | `589.15 µs/L` (`20.62 ms`, 35L) | `5,016.35 µs/L` (`60.20 ms`, 12L) | **`80.82 ms`** *(47L)* | — |
| **Run 8 `prefill_32k` Chunk #2 (`8K`)** | `64 / p512 / 65,600` (**256.25 KiB OK**) | `bs=1, T=8192`, `kv=32,768` | **`7.24 µs/L`** (`0.282 ms`, idle) | **`6.92 µs/L`** (`0.090 ms`, idle) | **`0.373 ms`** *(idle, 52L)* | **`561.0 µs/L`** (`21.877 ms`, **`-4.8%`**) | **`4,135.0 µs/L`** (`53.755 ms`, **`-17.6%`**) | **`75.632 ms`** *(full 52L)* | `16.83 µs` (`0.034 ms`) |

*\*`decode_bs64/tp0_dp0.xplane.pb` ran `step[DECODE bs=25]` (`bucket=32`), not `bs=64`; see Section 2.*

---

## 2. Trace Coverage, Hardware Constants, DVFS P-State & Utilization Overview

### 2.1 Coverage & Session Read Metadata [Measured]

Each trace file (`tp0_dp0.xplane.pb`) covers **1 chip (`2` TensorCores: `/device:TPU:0` and `/device:TPU:1` = `1` TP=2 replica out of `8` TP=2 replicas across `16` TCs on `v7x-8`)**, plus `/host:CPU`. Both TensorCores carry symmetric, full XLA op timelines (zero SparseCore op events in any trace because SC collective offload is disabled and TP=2 uses intra-chip die-to-die communication). Coverage over 1 of 8 replicas cannot detect cross-replica load imbalance; intra-replica TP=2 sync latency is fully captured.

| Trace Label | File & Size | Read Time | Devices Traced & Op Event Counts (excl. HW counters) | `LLO` Debug Info (`get_llo_analysis`) | Actual Captured Workload (Host `step[...]` & HLO Modules) |
| :--- | :--- | ---: | :--- | :--- | :--- |
| **`SGLang Opt 1 decode_bs1`** | `decode_bs1/tp0_dp0.xplane.pb` (48.3 MB) | `37.3 s` | `TPU:0`: `86,940`, `TPU:1`: `86,929` | `UNAVAILABLE` (`LLO_DATA_ABSENT`) | `20` pure decode steps, `bs=1`, `padded=1`, `kv=275..294` (`split8_fwd`, `8.762 ms` fwd, `8.828 ms` f2f) |
| **`SGLang Opt 1 decode_bs32`** | `decode_bs32/tp0_dp0.xplane.pb` (53.7 MB) | `46.4 s` | `TPU:0`: `93,880`, `TPU:1`: `93,859` | `UNAVAILABLE` (`LLO_DATA_ABSENT`) | `20` pure decode steps, **`bs=25`**, `padded=32`, `kv=292..311` (`split13_fwd`, `8.074 ms` fwd, `8.175 ms` f2f) |
| **`SGLang Opt 1 decode_bs64`** | `decode_bs64/tp0_dp0.xplane.pb` (53.7 MB) | `48.9 s` | `TPU:0`: `93,880`, `TPU:1`: `93,859` | `UNAVAILABLE` (`LLO_DATA_ABSENT`) | `20` pure decode steps, **`bs=25` (NOT 64!)**, `padded=32`, `kv=365..384` (`split13_fwd`, `8.073 ms` fwd, `8.174 ms` f2f) |
| **`SGLang Opt 1 prefill_32k`** | `prefill_32k/tp0_dp0.xplane.pb` (104.5 MB) | `55.4 s` | `TPU:0`: `48,648`, `TPU:1`: `48,648` | `UNAVAILABLE` (`LLO_DATA_ABSENT`) | `1` partial 8K chunk (`47/52L`, `232.094 ms`) + `1` full 8K chunk (`52L`, `272.256 ms`, `kv=32,768`) + `1` tail `3,237→4096` chunk (`146.120 ms`, `kv=36,005`) + `8` `bs=1` decode steps (`8.824 ms`, `kv=36,006..36,013`) |

### 2.2 Hardware Constants (`get_device_information` / `get_roofline_model`) [Measured]

- **Accelerator:** `TPU v7x` (`2` TensorCores per chip, `has_megacore=0`, `has_merged_vmem=1`, `time_scale_multiplier=1.15785`)
- **Peak FLOP/s (BF16 baseline in roofline):** `1,028,750.0 GFLOP/s` (`1,028.75 TFLOP/s` per TC; FP8 MXU executes at 2× BF16 theoretical rate, confirmed by `1,063.5 TFLOP/s` measured on `prefill_32k` FP8 GEMMs)
- **Peak HBM Bandwidth:** `3,433.0 GiB/s` = **`3,686.16 GB/s`** per TC (`hbm_ridge_point = 279.085 FLOP/byte`)
- **Peak VMEM Bandwidth:** `27,180.0 GiB/s` Read (`29,184.3 GB/s`), `19,932.0 GiB/s` Write (`21,401.8 GB/s`)
- **HBM Capacity (`get_memory_profile`):** `94.74 GiB` per TC; **Peak HBM Usage:** `81.79 GiB` (`decode_bs1`), `81.84 GiB` (`decode_bs32`/`decode_bs64`), `81.89 GiB` (`prefill_32k`) — **`86.33%–86.44%` utilization, `12.85–12.95 GiB` free** (`1.0 GiB` stack + `80.79–80.89 GiB` heap, holding `12,239` Full KV pages [`6.27M` tokens] + `9,785` SWA KV pages [`5.01M` tokens] at `page_size=512`).

### 2.3 DVFS P-State, Hardware Counters (`get_utilization_viewer`) & Cost-Model Roofline (`get_roofline_model` / `get_kpi_metrics`) [Measured]

> **Critical Caveat on Cost Model vs. Hardware Counters:**
> 1. **`get_kpi_metrics` / `get_overview` report `mxu_utilization_percent: null`** because XProf's overview/KPI reducer did not reduce the raw `counters_0` plane into the overview summary, and `get_kernel_utilization` returned `INTERNAL_ERROR: no data returned`. **However, `get_utilization_viewer` DID reduce the hardware counters cleanly**, providing exact measured `Avg MXU Busy`, `MXU E4M3 + E5M2`, `MXU BF16`, `HBM Rd+Wr`, `Vector ALUs`, `Scalar Unit`, and `Clocks Skipped` for every phase!
> 2. **Whole-capture counter denominator:** `get_utilization_viewer` divides active cycles by the free-running TensorCore clock over the sampling window (`476.9M` / `448.6M` / `449.7M` / `1,630.1M` `UNPRIVILEGED_COUNT_CYCLES`), which includes inter-step/capture-tail idle time (e.g., `decode_bs1` active window `176.1 ms` vs. `~210 ms` counter window → active-step HBM BW is `~37%` vs. `30.78%` capture-wide).
> 3. **Cost-model blind spots:** In `decode_bs1`, `get_roofline_model` assigns `derived_flops_fraction=0.9994` (`129,181 GFLOP/s`, `12.56%`) and **misclassifies `decode_bs1` as `Compute`-bound** because the 364 Pallas `fp8_linear_small_m` custom calls carry `0` XLA bytes (`bw=0.00%`). Hardware counters prove `decode_bs1` is **100% HBM-bandwidth bound** (`Avg MXU Busy = 3.45%`, `HBM Rd+Wr = 30.78%`, `HBM Read Ratio = 99.75%`). In `prefill_32k`, `get_roofline_model` (`17.68%` `compute_efficiency`) is a **lower bound** diluted by 50.1% capture idle, 8 decode steps, and `14.27%` opaque `RPAm` custom calls (`Avg MXU Busy = 48.28%` in HW counters).

| Metric (Source Tool) | `decode_bs1` | `decode_bs32` (`bs=25→32`) | `decode_bs64` (`bs=25→32`*) | `prefill_32k` (`8K+4K+dec`) |
| :--- | ---: | ---: | ---: | ---: |
| **Literal DVFS P-State** (`_counters_` `P state`, TPU:0 & TPU:1) | **`7`** (`7.000000`, 23/20 samples) | **`7`** (`7.000000`, 23/20 samples) | **`7`** (`7.000000`, 23/20 samples) | **`7`** (`7.000000`, 12/11 samples) |
| **Ext Throttle / LDIDT Droop Skipped** (`get_utilization_viewer`) | `0.0%` / `0.42%` | `0.0%` / `0.30%` | `0.0%` / `0.30%` | `0.0%` / `1.79%` |
| **HW `Avg MXU Busy`** (`get_utilization_viewer`) | **`3.45%`** (`3.23%` FP8, `0.23%` BF16) | **`4.43%`** (`3.46%` FP8, `0.97%` BF16) | **`4.42%`** (`3.45%` FP8, `0.96%` BF16) | **`48.28%`** (`30.06%` FP8, `18.22%` BF16) |
| **HW `MXU matpush`** (`get_utilization_viewer`) | `15.99%` | `18.52%` | `18.47%` | `8.76%` |
| **HW `HBM Rd+Wr - core 0`** (`get_utilization_viewer`) | **`30.78%`** (`99.75%` Rd) | **`34.49%`** (`98.27%` Rd) | **`34.40%`** (`98.27%` Rd) | **`32.04%`** (`77.93%` Rd / `22.07%` Wr) |
| **HW `Vector ALUs` / `Scalar Unit` / `VPU`** (`get_utilization_viewer`) | `2.00%` / `1.37%` / `0.93%` | `3.55%` / `2.59%` / `2.65%` | `3.55%` / `2.58%` / `2.65%` | `26.90%` / `3.36%` / `17.32%` |
| **HW `ICI (Read)` / `ICI (Write)`** (`get_utilization_viewer`) | `0.0%` / `0.0%` *(intra-chip TP=2)* | `0.0%` / `0.0%` *(intra-chip TP=2)* | `0.0%` / `0.0%` *(intra-chip TP=2)* | `0.0%` / `0.0%` *(intra-chip TP=2)* |
| **Device Duty Cycle** (`get_kpi_metrics`) | `97.8%` | `97.4%` | `97.3%` | `99.9%` |
| **Roofline `bound_by` / Efficiency** (`get_roofline_model`) | `Compute`* (`12.56%`, `derived=0.9994`) | `HBM` (`23.28%`, `798.96 GiB/s`) | `HBM` (`23.27%`, `798.82 GiB/s`) | `Compute` (`17.68%`, lower bound) |
| **Peak HBM Usage / Free** (`get_memory_profile`) | `81.79 GiB` / `12.95 GiB` | `81.84 GiB` / `12.90 GiB` | `81.84 GiB` / `12.90 GiB` | `81.89 GiB` / `12.85 GiB` |
| **Steady-State Fwd / F2F Step Time** (`events_db`, `TPU:0`) | **`8.762 ms`** / **`8.828 ms`** | **`8.074 ms`** / **`8.175 ms`** | **`8.073 ms`** / **`8.174 ms`** | **`272.256 ms`** *(full 8K Chunk #2)* |

---

## 3. Exact Per-Step Op Breakdowns & Run 7 vs. Run 8 Opt 1 Reconciliation

### 3.1 `decode_bs1`: Full Op-by-Op Accounting of the `+0.738 ms/step` Regression (`TPU:0`, `n=20` vs. Run 7 `n=13`) [Measured]

| Op Category | Run 7 Baseline (`ms/step`) | Run 8 Opt 1 (`ms/step`) | Delta (`ms/step`) | Opt 1 Share (`%` of `8.549 ms` ops) | Root Cause / Diagnostic Evidence |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **MLP Gate+Up (`6656×19968`, 52×)** | `2.257` (`43.40 µs/L`) | **`2.851`** (`54.83 µs/L`) | **`+0.594`** | `33.35%` | **Pallas `fp8_linear_small_m` `+26.3%` slower** than XLA `convolution fusion` |
| **MLP Down (`9984×6656`, 52×)** | `1.217` (`23.39 µs/L`) | **`1.298`** (`24.97 µs/L`) | **`+0.081`** | `15.19%` | **Pallas `fp8_linear_small_m` `+6.7%` slower** than XLA `convolution fusion` |
| **Attn `O_proj` (`2048×6656`, 52×)** | `0.086` (`1.66 µs/L`) | **`0.246`** (`4.73 µs/L`) | **`+0.160`** | `2.88%` | **Pallas `fp8_linear_small_m` `+185%` slower** than XLA `convolution fusion` |
| **Attn Q + `o_gate` (`6656×2048`, 104×) + K/V (`6656×128`, 104×)** | `0.692` (`3.33 µs` avg) | `0.384` (`3.12`/`0.58 µs`) | `-0.308` | `4.49%` | Faster tiny kernel bodies (but loses `+0.260 ms` to exposed weight `copy-done`!) |
| **FP8 Online ActQuant (Run 7 only)** | `~0.245` | `0.000` | `-0.245` | `0.00%` | `small_m` consumes `bf16[1,K]` directly (`divide_convert` + `max` skipped) |
| **Exposed HBM→VMEM `copy-done` / `copy-start`** | **`0.045`** (`756` pairs) | **`0.840`** (`895` pairs) | **`+0.795`** | **`9.82%`** | **`18.7×` EXPLOSION (`0.00–0.01 µs` overlap!):** `o_gate` wt `0.260` + `o_proj` wt `0.255` + `3–4×` `bf16[1,6656]` act `0.150` + `f32` scales `0.135` + sched `0.040 ms` |
| *Subtotal: FP8 Dense Linears + Forced VMEM Copies* | *`4.542`* | *`5.619`* | ***`+1.077`*** | *`65.73%`* | **Primary & sole driver of the `+0.74 ms` regression** |
| **Dead `RPAm` (39 SWA + 13 Full, `0` prefill tok)** | `0.732` (`14.23`/`13.59 µs`) | **`0.845`** (`16.70`/`14.89 µs`) | `+0.113` | `9.88%` | **100% wasted** on decode-only steps; p512 early-exit overhead `+15.4%` |
| **Active `RPAd` (39 SWA + 13 Full)** | `0.580` (`11.15`/`11.17 µs`) | **`0.407`** (`7.95`/`7.49 µs`) | **`-0.173`** | `4.77%` | **`--page-size 512` + `exp2_softmax` + `skip_mask` cut `RPAd` `-29.8%`!** |
| **RPA Schedule & Prep** | `0.080` | `0.081` | `+0.001` | `0.94%` | `rpa_metadata_schedule` (4× `5.98 µs`) + wrapper reshape/pad |
| **RMSNorm (`layernorm.py`)** | `0.680` | `0.667` | `-0.013` | `7.80%` | Unfused `multiply_reduce_fusion` + `bf16→f32` norm weight converts |
| **LM Head (`logits_processor.py:1760`)** | `0.466` | `0.471` | `+0.005` | `5.51%` | BF16 `101056×6656` (`78.24%` HBM roofline efficiency) |
| **Collectives (`105×` `distributed_all_reduce` + `1×` LM AR)** | `0.436` (`4.11 µs`) | **`0.318`** (`2.99 µs`) | **`-0.118`** | `3.72%` | Synchronous blocking TP=2 `bf16[1,6656]` AR (0% async, 0% SC) |
| **RoPE, SiLU & Residual/Misc** | `0.303` | `0.141` | `-0.162` | `1.65%` | Minor layout/fusion shifts |
| **Total XLA Ops (`self_time`) / Module Wall Time** | **`7.819` / `8.024 ms`** | **`8.549` / `8.762 ms`** | **`+0.730` / `+0.738 ms`** | **`100.0%`** | **Post-fwd (`argmax`/`index_copy`) `0.042 ms` + gap `0.024 ms` → `8.828 ms` f2f (`8.82 ms` TPOT)** |

### 3.2 `decode_bs32` and `decode_bs64` (Both Captured `bs=25 → bucket 32`, `split13_fwd`, `TPU:0`, `n=20`) [Measured]

Because `SGLANG_TPU_ENABLE_FP8_LINEAR_SMALL_M_KERNEL=1` is **inactive at `M=32`**, both traces run standard XLA `convolution fusion` (`fp8_linear.py:411`), achieving **`8.074 ms` fwd (`8.175 ms` f2f)** on `decode_bs32` and **`8.073 ms` fwd (`8.174 ms` f2f)** on `decode_bs64` — **`0.688 ms` FASTER than `decode_bs1`!**

| Op Category (`split13_fwd`, `T=32`) | `decode_bs32` (`ms/step`) | `decode_bs64`* (`ms/step`) | Share (`%` of `8.040 ms`) | Ops/Step | Key Hardware Behavior |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **FP8 XLA GEMMs (`fp8_linear.py:411`)** | **`4.182`** | **`4.181`** | `52.01%` | `364` | Gate+Up `2.157 ms` (`41.48 µs/L`, **`86.0%` HBM roofline**), Down `1.284 ms` (`24.69 µs/L`), Q/`o_gate`/K/V `0.653 ms`, `O_proj` `0.088 ms` (`1.70 µs/L`!) |
| **Active `RPAd` (39 SWA + 13 Full)** | **`1.096`** | **`1.096`** | `13.63%` | `52` | SWA `0.846 ms` (`21.69 µs/L`), Full `0.250 ms` (`19.20 µs/L`) — `-4.9%` faster than Run 7 despite `+25%` more live seqs |
| **Collectives (`105×` `distributed_all_reduce` + `1×` LM AR)** | **`0.616`** | **`0.615`** | `7.67%` | `106` | `105×` `bf16[32,6656]` @ `5.58 µs` (`0.586 ms`) + `1×` LM `bf16[32,2,101056]` AR (`30.2 µs`); **0% async overlap** |
| **LM Head (`logits_processor.py:1760`)** | `0.523` | `0.523` | `6.51%` | `2` | `fusion` `496.0 µs` (`73.58%` HBM roofline) + bias/softcap |
| **Dead `RPAm` (39 SWA + 13 Full, `0` prefill tok)** | **`0.460`** | **`0.460`** | `5.73%` | `52` | **100% wasted:** Full `0.233 ms` (`17.93 µs/L`) + SWA `0.227 ms` (`5.83 µs/L`) |
| **RMSNorm (`layernorm.py`)** | `0.296` | `0.296` | `3.68%` | `1,007` | `2.25×` faster than `decode_bs1` (`0.667 ms`) due to cleaner XLA fusion at `M=32` |
| **FP8 Online ActQuant (`fp8_linear.py:337–346`)** | `0.295` | `0.295` | `3.67%` | `572` | Unfused `abs_reduce_fusion` + `divide_convert_fusion` |
| **Copy-done (Weights `0.060` + Scales `0.003` + Sched/Misc `0.136`)** | `0.199` | `0.198` | `2.47%` | `1,456` | `97.7%` async overlap (`analyze_async_overlap`) — `4.2×` lower exposed copy overhead than `decode_bs1`! |
| **RoPE & QK-Norm/KV-pack** | `0.131` | `0.131` | `1.62%` | `212` | `utils.py:94`, `base.py:362/369` |
| **Collective Layout Copy (`copy.312` `bf16[32,2,101056]` + reshape)** | `0.058` | `0.058` | `0.72%` | `2` | **`copy.312` = `48.35 µs`** (`VMEM Write` bound at `1.25%` roofline!) on TP=2 logits |
| **RPA Schedule/Prep + Residual/Misc** | `0.184` | `0.185` | `2.29%` | `837` | Includes `rpa_metadata_schedule` `0.022 ms` |
| **Total XLA Ops / Main Module Wall / Post-Fwd + Gap** | **`8.040` / `8.074` / `+0.101 ms`** | **`8.039` / `8.073` / `+0.101 ms`** | **`100.0%`** | **`4,662`** | **Post-fwd (`tt_jit_argmax` `26 µs` + `index_copy`/`index`/`pad` `49 µs`) + gap `26 µs` → `8.175 ms` f2f** |

### 3.3 `prefill_32k`: Complete 52-Layer 8K Chunk #2 (`T=8192`, `kv=32,768`, `272.256 ms`) & Tail 4K Chunk #3 (`146.120 ms`) [Measured]

`prefill_32k` captures `1` mid-execution 8K chunk (`47/52L`, `232.094 ms`, `RPAm_Full=2,992.8 µs/L`), **`1` complete 52-layer 8K chunk (`272.256 ms`, `kv=32,768`)**, `1` complete tail chunk (`3,237→4096` tokens, `146.120 ms`, `kv=36,005`), and `8` `bs=1` decode steps (`8.824 ms`, `kv=36,006..36,013`).

| Op Category (`TPU:0`, `events_db`) | Chunk #2 (`T=8192`, full 52L) | Share (`%`) | Tail Chunk #3 (`3,237→4096`, 52L) | Run 7 8K Ref (`per-op`) & Key Finding |
| :--- | ---: | ---: | ---: | :--- |
| **FP8 XLA GEMMs (`fp8_linear.py:411`)** | **`103.075 ms`** | **`37.86%`** | `57.438 ms` (`39.32%`) | Compute-bound at **`1,063.5 TFLOP/s`** (`6656×19968` `1,027.5 µs/L`, `9984×6656` `555.9 µs/L`, matching Run 7 `1,023.0`/`555.2 µs/L`) |
| **Active `RPAm` Full NoPE (13L, `p512`)** | **`53.755 ms`** | **`19.75%`** | `29.446 ms` (`20.16%`) | **`4,135.0 µs/L`** vs. Run 7 `5,016.4 µs/L` = **`-17.6%` FASTER** (`-11.5 ms/chunk` @ 32K, `-7.36 s` [`-14.2%`] on 512K TTFT!) |
| **FP8 Online ActQuant (`fp8_linear.py:337–346`)** | **`27.485 ms`** | **`10.10%`** | `14.690 ms` (`10.06%`) | Unfused `abs_reduce_fusion` (`15.99 ms`) + `divide_convert_fusion` (`11.47 ms`) |
| **Collectives (`105×` `distributed_all_reduce` + `1×` LM AR)** | **`27.393 ms`** | **`10.06%`** | `14.043 ms` (`9.61%`) | `260.3 µs/call` (`109 MB` `bf16[8192,6656]` → `~419 GB/s`); **0% async overlap, 0% SC offload** (unchanged vs. Run 7 `250.6 µs/call`) |
| **RMSNorm (`layernorm.py`)** | **`25.556 ms`** | **`9.39%`** | `13.188 ms` (`9.03%`) | Combined with unfused ActQuant = **`53.04 ms` (`19.49%` of 8K chunk!)** |
| **Active `RPAm` SWA `sw2048` (39L, `p512`)** | **`21.877 ms`** | **`8.04%`** | `10.309 ms` (`7.06%`) | **`561.0 µs/L`** vs. Run 7 `589.2 µs/L` = **`-4.8%` faster** |
| **RoPE (`utils.py:94`)** | `8.212 ms` | `3.02%` | `3.780 ms` (`2.59%`) | Vector ALU / memory bound |
| **Other (SiLU, reshapes, schedule)** | `3.673 ms` | `1.35%` | `2.084 ms` (`1.43%`) | Includes `muse_glimmer.py:321` reshape `2.54 ms` |
| **LM Head (`logits_processor.py:1760`)** | `0.575 ms` | `0.21%` | `0.578 ms` (`0.40%`) | `bf16[64,6656] × [101056,6656]` (`514 µs`) |
| **Dead Idle `RPAd` (52L, `0` decode tok)** | `0.373 ms` | `0.14%` | `0.379 ms` (`0.26%`) | `7.24`/`6.92 µs/L` (vs. Run 7 `22.7 µs/L` — `-68%` faster!) |
| **Copy / `copy-done`** | `0.252 ms` | `0.09%` | `0.154 ms` (`0.11%`) | Minimal in prefill (`0.09%`) |
| **Total XLA Ops / Module Wall Time** | **`272.226` / `272.256 ms`** | **`100.0%`** | **`146.090` / `146.120 ms`** | **4×8K chunk sum ≈ `~1,089 ms` + overhead → matches `isl32k_osl1k_c1` TTFT `1,097.8 ms` (`-2.8%` vs. Run 7 `1,129.6 ms`)!** |

---

## 4. Top Hot Ops: Provenance, Fusion Context & Verbatim Custom-Call Shapes [Measured]

> Note: Source files under `/sgl-workspace/sglang/...` live inside the remote server container image and are not present on this local analysis host, so `source` carries the exact in-trace `file:line` and `source_file` is omitted.

### 4.1 `decode_bs1` (`vocab_parallel_embedding_L500_split8_fwd(348178345595778543)`, `n=20` steps)

| Trace Name / Family | HLO Op | In-Trace Source (`file:line`) | Per-Call (`µs`) | Fusion & Fused Ops | Verbatim Call Shapes (`operands` → `outputs`) |
| :--- | :--- | :--- | ---: | :--- | :--- |
| `fp8_linear_small_m_6656x19968.67` (52×/step) | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/kernels/fp8_linear_small_m.py:58` *(dispatcher: `fp8_linear.py:583`)* | `54.83` (`54.09–55.51`) | Unfused (`fusion: null`, `fused_with: []`; opaque `tpu_custom_call`) | `in`: `bf16[1,6656]{1,0:T(2,128)(2,1)S(1)}`, `f8e4m3fn[6656,19968]{1,0:T(32,128)(4,1)}`, `f32[1,19968]{1,0:T(1,128)S(1)}` → `out`: `bf16[1,19968]{1,0:T(2,128)(2,1)S(1)}` |
| `fp8_linear_small_m_9984x6656.52` (52×/step) | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/kernels/fp8_linear_small_m.py:58` | `24.97` (`24.17–25.73`) | Unfused (`fusion: null`, `fused_with: []`) | `in`: `bf16[1,9984]{1,0:T(2,128)(2,1)S(1)}`, `f8e4m3fn[9984,6656]{1,0:T(32,128)(4,1)}`, `f32[1,6656]{1,0:T(1,128)S(1)}` → `out`: `bf16[1,6656]{1,0:T(2,128)(2,1)S(1)}` |
| `copy-done.53/.105/.283` (895×/step) | `copy-done` | `empty in trace` | `0.93` (`4.90` on wts) | Unfused (`fusion: null`, `fused_with: []`; standalone async DMA wait, `0.00 µs` overlap!) | N/A (not a custom call; `f8e4m3fn[6656,2048]{1,0:T(32,128)(4,1)S(1)}`, `f8e4m3fn[2048,6656]{1,0:T(32,128)(4,1)S(1)}`, `bf16[1,6656]{1,0:T(2,128)(2,1)S(1)}`) |
| `RPAm-p512-b1-q768-k512-sw2048.39` (39×/step, dead) | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/attention/pallas/batched_rpa/kernel.py:1112` *(dispatcher: `wrapper.py:1027`)* | `16.70` | Unfused (`fusion: null`, `fused_with: []`) | `in` (19): `s32[2]{0:T(128)}`, `s32[1]{0:T(128)S(6)}`, `s32[1025]{0:T(1024)}`, 5×`s32[53248]{0:T(1024)}`, `s32[106496]{0:T(1024)}`, `s32[159744]{0:T(1024)}`, `s32[532480]{0:T(1024)}`, 4×`s32[53248]{0:T(1024)}`, `s32[1]{0:T(128)}`, `bf16[1,1,8,2,128]{4,3,2,1,0:T(2,128)(2,1)}`, `f8e4m3fn[2,32,4,512]{3,2,1,0:T(4,128)(4,1)}`, `f8e4m3fn[9785,2,32,4,512]{4,3,2,1,0:T(4,128)(4,1)}` → `out` (2): `bf16[1,1,8,2,128]{4,3,2,1,0:T(2,128)(2,1)}`, `f8e4m3fn[9785,2,32,4,512]{4,3,2,1,0:T(4,128)(4,1)}` |
| `convolution_reduce_fusion` (1×/step) | `fusion` (`kOutput`) | `/sgl-workspace/sglang/python/sglang/srt/layers/logits_processor.py:1760` | `466.45` | `convolution_reduce_fusion` (`fused_computation`: `convolution`, `reduce`, `multiply`) | N/A (XLA fusion; `bf16[101056]{0:T(1024)(128)(2,1)S(1)}`) |
| `multiply_reduce_fusion.209` (301×/step) | `fusion` (`kLoop`) | `/sgl-workspace/sglang/python/sglang/srt/layers/layernorm.py:1010` | `1.34` | `multiply_reduce_fusion` (`fused_computation.896`: `multiply`, `reduce`) | N/A (XLA fusion) |
| `fp8_linear_small_m_6656x2048.104` (104×/step) | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/kernels/fp8_linear_small_m.py:58` | `3.12` | Unfused (`fusion: null`, `fused_with: []`) | `in`: `bf16[1,6656]{1,0:T(2,128)(2,1)S(1)}`, `f8e4m3fn[6656,2048]{1,0:T(32,128)(4,1)S(1)}`, `f32[1,2048]{1,0:T(1,128)S(1)}` → `out`: `bf16[1,2048]{1,0:T(2,128)(2,1)S(1)}` |
| `distributed_all_reduce.555` (105×/step) | `all-reduce` | `/usr/local/lib/python3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | `2.99` | Unfused (`fusion: null`, `fused_with: []`; sync TP=2 `replica_groups={{0,1}}`) | N/A (`bf16[1,6656]{1,0:T(2,128)(2,1)S(1)}`) |
| `RPAd-p512-b8-q1-k2560-sw2048.39` (39×/step) | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/attention/pallas/batched_rpa/kernel.py:1112` | `7.95` | Unfused (`fusion: null`, `fused_with: []`) | `in` (19): `s32[2]{0:T(128)}`, `s32[1]{0:T(128)S(6)}`, `s32[1025]{0:T(1024)}`, 5×`s32[32768]{0:T(1024)}`, `s32[65536]{0:T(1024)}`, `s32[491520]{0:T(1024)}`, `s32[163840]{0:T(1024)}`, 4×`s32[4096]{0:T(1024)}`, `s32[1]{0:T(128)}`, `bf16[1,1,8,2,128]{4,3,2,1,0:T(2,128)(2,1)}`, `f8e4m3fn[2,32,4,512]{3,2,1,0:T(4,128)(4,1)}`, `f8e4m3fn[9785,2,32,4,512]{4,3,2,1,0:T(4,128)(4,1)}` → `out` (2): `bf16[1,1,8,2,128]{4,3,2,1,0:T(2,128)(2,1)}`, `f8e4m3fn[9785,2,32,4,512]{4,3,2,1,0:T(4,128)(4,1)}` |
| `fp8_linear_small_m_2048x6656.52` (52×/step) | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/kernels/fp8_linear_small_m.py:58` | `4.73` | Unfused (`fusion: null`, `fused_with: []`) | `in`: `bf16[1,2048]{1,0:T(2,128)(2,1)S(1)}`, `f8e4m3fn[2048,6656]{1,0:T(32,128)(4,1)S(1)}`, `f32[1,6656]{1,0:T(1,128)S(1)}` → `out`: `bf16[1,6656]{1,0:T(2,128)(2,1)S(1)}` |
| `RPAm-p512-b1-q768-k512.13` (13×/step, dead) | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/attention/pallas/batched_rpa/kernel.py:1112` | `14.89` | Unfused (`fusion: null`, `fused_with: []`) | Same as SWA `RPAm`, with Full KV cache `f8e4m3fn[12239,2,32,4,512]{4,3,2,1,0:T(4,128)(4,1)}` |
| `RPAd-p512-b8-q1-k2560.13` (13×/step) | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/attention/pallas/batched_rpa/kernel.py:1112` | `7.49` | Unfused (`fusion: null`, `fused_with: []`) | Same as SWA `RPAd`, with Full KV cache `f8e4m3fn[12239,2,32,4,512]{4,3,2,1,0:T(4,128)(4,1)}` |
| `fp8_linear_small_m_6656x128.105` (104×/step) | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/kernels/fp8_linear_small_m.py:58` | `0.58` | Unfused (`fusion: null`, `fused_with: []`) | `in`: `bf16[1,6656]{1,0:T(2,128)(2,1)S(1)}`, `f8e4m3fn[6656,128]{1,0:T(32,128)(4,1)S(1)}`, `f32[1,128]{1,0:T(1,128)S(1)}` → `out`: `bf16[1,128]{1,0:T(2,128)(2,1)S(1)}` |
| `rpa_metadata_schedule.4` (4×/step) | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/attention/pallas/batched_rpa/schedule.py:1000` | `5.98` | Unfused (`fusion: null`, `fused_with: []`) | `in`: `s32[2]{0:T(128)S(1)}`, `s32[1]{0:T(128)S(6)}`, `s32[3]{0:T(128)S(1)}` → `out` (13): `s32[53248..532480]{0:T(1024)S(1)}`, `s32[1]{0:T(128)}` |

### 4.2 `decode_bs32` & `decode_bs64` (`vocab_parallel_embedding_L500_split13_fwd(8624706782313359692)`, `T=32`)

| Trace Name / Family | HLO Op | In-Trace Source (`file:line`) | Per-Call (`µs`) (`bs32` / `bs64`) | Fusion & Fused Ops | Verbatim Call Shapes (for Custom Calls) |
| :--- | :--- | :--- | ---: | :--- | :--- |
| `fusion.78` (52× MLP Gate+Up FP8) | `fusion` (`kOutput`) | `/sgl-workspace/sglang/sglang_tpu/fp8_linear.py:411` | `41.48` / `41.48` | `fusion.78` (`convolution`, `multiply`, `convert` — FP8 GEMM + dequant) | N/A (`bf16[32,19968]`) |
| `fusion.*` (52× MLP Down FP8) | `fusion` (`kOutput`) | `/sgl-workspace/sglang/sglang_tpu/fp8_linear.py:411` | `24.69` / `24.69` | `fusion` (`convolution`, `multiply`, `convert`) | N/A (`bf16[32,6656]`) |
| `RPAd-p512-b8-q1-k2560-sw2048.39` (39×) | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/attention/pallas/batched_rpa/kernel.py:1112` | `21.69` / `21.70` | Unfused (`fusion: null`, `fused_with: []`) | `in` (19): `s32[33]{0:T(128)}`, `s32[32]{0:T(128)}`, `s32[32800]{0:T(1024)}`, 5×`s32[16384]{0:T(1024)}`, `s32[32768]{0:T(1024)}`, `s32[245760]{0:T(1024)}`, `s32[81920]{0:T(1024)}`, 4×`s32[2048]{0:T(1024)}`, `s32[1]{0:T(128)}`, `bf16[1,32,8,2,128]{4,3,2,1,0:T(2,128)(2,1)}`, `f8e4m3fn[2,32,4,512]{3,2,1,0:T(4,128)(4,1)}`, `f8e4m3fn[9785,2,32,4,512]{4,3,2,1,0:T(4,128)(4,1)}` → `out` (2): `bf16[1,32,8,2,128]{4,3,2,1,0:T(2,128)(2,1)}`, `f8e4m3fn[9785,2,32,4,512]{4,3,2,1,0:T(4,128)(4,1)}` |
| `distributed_all_reduce` (105×) | `all-reduce` | `/usr/local/lib/python3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | `5.58` / `5.57` | Unfused (`fusion: null`, `fused_with: []`) | N/A (`bf16[32,6656]{1,0:T(8,128)(2,1)S(1)}`) |
| `fusion` (1× LM Head) | `fusion` (`kOutput`) | `/sgl-workspace/sglang/python/sglang/srt/layers/logits_processor.py:1760` | `496.00` / `496.09` | `fusion` (`convolution`, `multiply`, `convert`) | N/A (`bf16[32,101056]`) |
| `RPAd-p512-b8-q1-k2560.13` (13×) | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/attention/pallas/batched_rpa/kernel.py:1112` | `19.20` / `19.20` | Unfused (`fusion: null`, `fused_with: []`) | Same as SWA `RPAd`, with Full KV `f8e4m3fn[12239,2,32,4,512]{4,3,2,1,0:T(4,128)(4,1)}` |
| `RPAm-p512-b1-q768-k512.13` (13×, dead) | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/attention/pallas/batched_rpa/kernel.py:1112` | `17.93` / `17.92` | Unfused (`fusion: null`, `fused_with: []`) | `in` (19): `s32[33]`, `s32[32]`, `s32[32800]`, sched `s32[34816..348160]`, `s32[1]`, `bf16[1,32,8,2,128]`, `f8e4m3fn[2,32,4,512]`, `f8e4m3fn[12239,2,32,4,512]` → `out` (2) |
| `RPAm-p512-b1-q768-k512-sw2048.39` (39×, dead) | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/attention/pallas/batched_rpa/kernel.py:1112` | `5.83` / `5.83` | Unfused (`fusion: null`, `fused_with: []`) | Same as Full `RPAm`, with SWA KV `f8e4m3fn[9785,2,32,4,512]{4,3,2,1,0:T(4,128)(4,1)}` |
| `copy.312` (1× TP=2 logits layout copy) | `copy` | `/usr/local/lib/python3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | `48.35` / `48.35` | Unfused (`fusion: null`, `fused_with: []`; VMEM Write bound) | N/A (`bf16[32,2,101056]{2,0,1}→{2,1,0}`) |
| `iota_reduce_fusion` (`tt_jit_argmax`, 2×) | `fusion` (`kLoop`) | `empty in trace` | `23.90` / `23.93` | `iota_reduce_fusion` (`iota`, `reduce`, `compare`) | N/A |
| `rpa_metadata_schedule.4` (4×) | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/attention/pallas/batched_rpa/schedule.py:1000` | `5.47` / `5.47` | Unfused (`fusion: null`, `fused_with: []`) | `in`: `s32[33]{0:T(128)S(1)}`, `s32[32]{0:T(128)S(1)}`, `s32[3]{0:T(128)S(1)}` → `out` (13): `s32[34816..348160]{0:T(1024)S(1)}`, `s32[1]{0:T(128)}` |

### 4.3 `prefill_32k` (`vocab_parallel_embedding_L500_split7_fwd(4444997277931690731)`, Chunk #2 `T=8192`)

| Trace Name / Family | HLO Op | In-Trace Source (`file:line`) | Per-Call (`µs`, Chunk #2) | Fusion & Fused Ops | Verbatim Call Shapes (for Custom Calls) |
| :--- | :--- | :--- | ---: | :--- | :--- |
| `multiply_convert_fusion` (156× FP8 GEMMs) | `fusion` (`kOutput`) | `/sgl-workspace/sglang/sglang_tpu/fp8_linear.py:411` | `565.12` (`1,027.5` gate_up, `555.9` down) | `multiply_convert_fusion` (`convolution`, `multiply`, `convert`) | N/A (`1,063.5 TFLOP/s` aggregate) |
| `RPAm-p512-b1-q768-k512.13` (13× Full) | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/attention/pallas/batched_rpa/kernel.py:1112` | **`4,135.04`** (`3,586.8` avg Ch1+2) | Unfused (`fusion: null`, `fused_with: []`) | `in` (19): `s32[65]{0:T(128)}`, `s32[64]{0:T(128)}`, `s32[65600]{0:T(1024)}`, 5×`s32[77440]{0:T(1024)}`, `s32[154880]{0:T(1024)}`, `s32[232320]{0:T(1024)}`, `s32[774400]{0:T(1024)}`, 4×`s32[77440]{0:T(1024)}`, `s32[1]{0:T(128)}`, `bf16[1,8192,8,2,128]{4,3,2,1,0:T(2,128)(2,1)}`, `f8e4m3fn[2,32,4,8192]{3,2,1,0:T(4,128)(4,1)}`, `f8e4m3fn[12239,2,32,4,512]{4,3,2,1,0:T(4,128)(4,1)}` → `out` (2): `bf16[1,8192,8,2,128]{4,3,2,1,0:T(2,128)(2,1)}`, `f8e4m3fn[12239,2,32,4,512]{4,3,2,1,0:T(4,128)(4,1)}` |
| `distributed_all_reduce.555` (105×) | `all-reduce` | `/usr/local/lib/python3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | `260.31` | Unfused (`fusion: null`, `fused_with: []`; sync TP=2) | N/A (`bf16[8192,6656]{1,0:T(8,128)(2,1)}`) |
| `RPAm-p512-b1-q768-k512-sw2048.39` (39× SWA) | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/attention/pallas/batched_rpa/kernel.py:1112` | **`560.95`** | Unfused (`fusion: null`, `fused_with: []`) | Same as Full `RPAm`, with SWA KV `f8e4m3fn[9785,2,32,4,512]{4,3,2,1,0:T(4,128)(4,1)}` |
| `fusion` (210× RMSNorm) | `fusion` (`kLoop`) | `/sgl-workspace/sglang/python/sglang/srt/layers/layernorm.py:1010` | `77.73` | `fusion` (`multiply`, `reduce`, `rsqrt`) | N/A (`f32[8192]{0:T(1024)S(1)}`) |
| `abs_reduce_fusion` + `divide_convert_fusion` (364× ActQuant) | `fusion` (`kLoop`) | `/sgl-workspace/sglang/sglang_tpu/fp8_linear.py:338,346` | `102.47` / `55.14` | `abs_reduce_fusion` (`abs`, `reduce`), `divide_convert_fusion` (`divide`, `clamp`, `convert`) | N/A (`f8e4m3fn[8192,6656]{1,0:T(32,128)(4,1)}`) |
| `RPAd-p512-b8-q1-k2560-sw2048.39` / `.14` (52× idle) | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/attention/pallas/batched_rpa/kernel.py:1112` | `7.24` / `6.92` | Unfused (`fusion: null`, `fused_with: []`) | `in` (19): `s32[65]`, `s32[64]`, `s32[65600]`, sched `s32[2048..245760]`, `s32[1]`, `bf16[1,8192,8,2,128]`, `f8e4m3fn[2,32,4,8192]`, `f8e4m3fn[{9785,12239},2,32,4,512]` → `out` (2) |
| `rpa_metadata_schedule.4` (4×) | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/attention/pallas/batched_rpa/schedule.py:1000` | `16.83` | Unfused (`fusion: null`, `fused_with: []`) | `in`: `s32[65]{0:T(128)S(1)}`, `s32[64]{0:T(128)S(1)}`, `s32[3]{0:T(128)S(1)}` → `out` (13): `s32[77440..774400]{0:T(1024)S(1)}`, `s32[1]{0:T(128)}` |

---

## 5. Ranked Optimization Levers & Guidance for Next SGLang DFlash-2 Run

### 5.1 Ranked Levers per Phase [Measured Shares + Inferred Actions]

| Phase | Rank | Kind | Cost Summary | Share (`%` of step) | Source Tool | Next Step |
| :--- | :---: | :--- | :--- | ---: | :--- | :--- |
| **`decode_bs1`** | 1 | `kernel-block` | `fp8_linear_small_m` Pallas kernels (`4.779 ms`) + forced `S(1)` VMEM `copy-done` stalls (`0.800 ms`) = `5.579 ms` (`+0.74 ms` net regression vs. Run 7!) | **`63.67%`** *(of `8.762 ms` fwd; `55.9%` kernels + `9.4%` copies)* | `events_db` / `analyze_async_overlap` | **Set `SGLANG_TPU_ENABLE_FP8_LINEAR_SMALL_M_KERNEL=0`** immediately → reclaims **`-0.74 to -0.89 ms/step`** across `bs=1..16` (drops `c=1` to `~7.90–8.00 ms` with `page_size=512`!) |
| **`decode_bs1`** | 2 | `kernel-block` | Dead `RPAm` mixed-mode attention (`39× 16.70 µs` SWA + `13× 14.89 µs` Full) invoked on pure decode (`0` prefill tokens) | **`9.64%`** (`0.845 ms`) | `events_db` | Bypass `RPAm` when `num_prefill_tokens == 0` in `batched_rpa/wrapper.py` → saves **`-0.845 ms/step`** (`c=1` drops to `~7.10 ms`!) |
| **`decode_bs1`** | 3 | `kernel-block` | Unfused `RMSNorm` (`layernorm.py`, `0.667 ms`, `2.25×` slower than at `bs=32`) | **`7.61%`** (`0.667 ms`) | `events_db` | Restores tighter XLA fusion once `small_m` custom-call barriers are removed; fuse RMSNorm + FP8 ActQuant |
| **`decode_bs1`** | 4 | `exposed-collective` | `105×` sync blocking TP=2 `distributed_all_reduce` + `1×` LM AR (`0.318 ms`, `0%` async overlap) | **`3.63%`** (`0.318 ms`) | `events_db` / `analyze_async_overlap` | Drop ineffective `LIBTPU_INIT_ARGS` collective-matmul flags (keep `--xla_tpu_dvfs_p_state=7`) |
| **`decode_bs32` & `decode_bs64`*** | 1 | `kernel-block` | Weight-bound XLA FP8 dense GEMMs (`4.182 ms`, `86.0%` HBM roofline on gate_up) + unfused ActQuant (`0.295 ms`) | **`55.45%`** (`4.477 ms` of `8.074 ms` fwd) | `events_db` / `get_roofline_model` | Fuse RMSNorm (`0.296 ms`) + FP8 ActQuant (`0.295 ms`); amortize weight reads via **DFlash-2 speculative decoding** or higher batch (`bs=64`) |
| **`decode_bs32` & `decode_bs64`*** | 2 | `kernel-block` | Active `RPAd` (`1.096 ms`: `21.69`/`19.20 µs/L`) + Dead `RPAm` (`0.460 ms`: `5.83`/`17.93 µs/L`) | **`19.27%`** (`1.556 ms`; **`5.70%` pure dead `RPAm`**) | `events_db` | Bypass dead `RPAm` on decode-only steps (**`-0.460 ms/step`**, `+5.7%` decode throughput) |
| **`decode_bs32` & `decode_bs64`*** | 3 | `exposed-collective` | `105×` sync `distributed_all_reduce` (`0.586 ms`) + LM AR (`0.030 ms`) + `copy.312` logits layout copy (`0.048 ms`) | **`8.35%`** (`0.674 ms`) | `events_db` / `get_roofline_model` | Vocab-parallel greedy argmax before TP=2 LM AR eliminates `copy.312` (`48 µs`) + `all-reduce.106` (`30 µs`) |
| **`decode_bs32` & `decode_bs64`*** | 4 | `recompilation-padding` | `bs=25` live requests padded to compiled `bs=32` bucket (`22%` padded slots) | **`21.9%` slot pad** *(inferred)* | `events_db` | Add `bs=24` or verify true `bs=64` capture (`c=512` across 8 replicas / `c=256` on 4-DP host) |
| **`prefill_32k`** | 1 | `kernel-block` | Compute-bound FP8 dense GEMMs (`103.08 ms`, `1,063.5 TFLOP/s`) + unfused `RMSNorm` (`25.56 ms`) & `FP8 ActQuant` (`27.49 ms`) | **`57.34%`** (`156.12 ms` of `272.26 ms`; **`19.49%` unfused Norm+ActQuant!**) | `events_db` | **Fuse `RMSNorm + FP8 Online ActQuant`** (`53.04 ms`, `19.49%` of 8K chunk) — single largest prefill optimization! |
| **`prefill_32k`** | 2 | `kernel-block` | `RPAm` Full NoPE (`53.76 ms`, `4,135 µs/L`) + SWA (`21.88 ms`, `561 µs/L`) | **`27.78%`** (`75.63 ms`) | `events_db` | Already improved `-17.6%` on Full layers by `--page-size 512` + `exp2_softmax` + `skip_full_tile_mask`; keep all three enabled! |
| **`prefill_32k`** | 3 | `exposed-collective` | `105×` synchronous blocking TP=2 `distributed_all_reduce` (`27.39 ms`, `260.3 µs/call`, `0%` overlap, `0%` SC) | **`10.06%`** (`27.39 ms`) | `events_db` / `analyze_async_overlap` | Test enabling SparseCore AR offload (`--xla_tpu_enable_sparse_core_collective_offload_all_reduce=true` with high min-bytes threshold for `109 MB` prefill payloads) or SPMD RS/AG overlap |

### 5.2 Actionable Guidance for the Next SGLang DFlash-2 Run [Measured + Modelled]

1. **MANDATORY — Turn OFF `SGLANG_TPU_ENABLE_FP8_LINEAR_SMALL_M_KERNEL=0`:**
   - With DFlash-2 `K=15`, `c=1` target verification runs at **`T=16` tokens/step** (`bs=1 × 16`), which triggers `small_m` (`M ≤ 16`). Leaving `SMALL_M_KERNEL=1` on will inflict the exact **`+0.74 to +0.90 ms/step` regression** on every target verify step (and potentially on draft projections). Turning it OFF (`=0`) restores XLA's `86%`-HBM-roofline `convolution fusion` (`4.54 ms/step` at `T=32`, VMEM-prefetched `o_proj` at `1.7 µs/L` instead of `10.3 µs/L`).
2. **Keep `--page-size 512`, `SGLANG_TPU_RPA_EXP2_SOFTMAX=1`, `SGLANG_TPU_RPA_SKIP_FULL_TILE_MASK=1`, and `--xla_tpu_dvfs_p_state=7`:**
   - Proven to eliminate the `bs=64` SMEM spill cliff (`256.25 KiB < 512 KiB`), speed up `RPAd` by `-29.8%` (`bs=1`), and speed up Full-layer `RPAm` by `-17.6%` (`prefill_32k`) — which directly accelerates **DFlash-2 target verification (`q_len=16` routes through `RPAm`!)**.
   - **HBM Headroom Check [Measured]:** Opt 1 leaves **`12.85–12.95 GiB` free HBM per TC** (`81.89 / 94.74 GiB` at `--mem-fraction-static 0.85`). A 5-layer DFlash-2 assistant model adds `~3.05 GiB` in BF16 (or `~1.6 GiB` in FP8) plus draft KV cache, which fits cleanly without reducing `--context-length 524288` if `--mem-fraction-static` is adjusted modestly (e.g., `0.80`).
3. **Skip Dead `RPAd` on DFlash-2 Verify Steps (and Dead `RPAm` on Autoregressive Decode Steps):**
   - Just as dead `RPAm` wastes `0.845 ms/step` (`bs=1`) / `0.460 ms/step` (`bs=32`) in autoregressive decode, DFlash-2 verify steps (`q_len=16`) route to `RPAm`, making all 52 `RPAd` calls dead overhead (`0.37–0.41 ms/step` wasted). Gating the unused RPA branch saves `~0.4–0.85 ms/step`.
4. **Quantize the 5-Layer DFlash-2 Drafter to FP8 & Keep Greedy Argmax/Top-K Vocab-Parallel:**
   - Prior vLLM Run 5 DFlash-2 profiling on this exact model (`muse_glimmer_vllm_fp8_dflash2_k15_xprof.md`) measured **`1.90–2.47 ms/step`** (`21–23%` of total step time) in an unquantized BF16 5L drafter (`2.23–2.69×` slower/layer than Target FP8) plus a `7.48×` `topk` layout cliff (`54.5 → 407.4 µs` at `B ≥ 2`). Ensure SGLang quantizes the DFlash-2 draft layers to FP8 (`W8A8`) and performs vocab-parallel argmax/top-k *before* TP=2 logit reduction to avoid SGLang's `copy.312` (`48.4 µs` at `T=32`, scaling up at `T=16×B`) and `all-reduce.106` (`bf16[T,2,101056]`).
5. **Drop No-Op Async Collective Flags & Fix Future `bs=64` Trace Capture:**
   - Remove the 10 ineffective collective-matmul/LHS flags from `LIBTPU_INIT_ARGS` (keep `--xla_tpu_dvfs_p_state=7`; optionally add `--xla_xprof_register_llo_debug_info=true` only when kernel LLO inspection is requested).
   - For future `bs=64` XProf captures, drive enough concurrency (`c=512` across 8 replicas, or `c=256` directly to one 4-DP host) and confirm `step[DECODE bs=64]` in host trace metadata so `tp0_dp0` actually hits the `bs=64` compiled graph (`split14_fwd`).

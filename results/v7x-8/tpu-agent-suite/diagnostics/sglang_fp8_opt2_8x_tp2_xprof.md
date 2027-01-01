# XProf Diagnostic Report: SGLang-TorchTPU Run 9 Opt 2 (`meta-models/Muse-Glimmer-1.5-30B`, Online FP8 W8A8 + FP8 KV, `8×TP=2`, `SMALL_M=0`, `page_size=512`, `512K` Context) on Cloud TPU `v7x-8`

**Profiler:** `xprof 2.24.4` (offline analysis of 3 `.xplane.pb` traces; `captured=false`, zero TPU jobs launched)  
**Model:** `meta-models/Muse-Glimmer-1.5-30B` (`--language-model-only`, 52 dense GQA-16:1 layers = 39 sliding-window `sw=2048` + 13 full NoPE, `hidden_size=6656`, `intermediate_size=19968`, `32 Q / 2 KV` heads [`16 Q / 1 KV` per TP=2 TC], `head_dim=128`, `vocab_size=202048`, gated attention `o_gate` `6656→2048`/TC)  
**Run 9 Opt 2 Launch Recipe (`scripts/launch_sglang_fp8_opt2_4x_tp2_per_pod.sh`):** SGLang-TorchTPU `8×TP=2` (`4` independent 1-chip TP=2 replicas/host × `2` hosts on TPU `v7x-8`, 16 TCs total), `--quantization fp8`, `--kv-cache-dtype fp8_e4m3`, `--attention-backend pallas_tpu_rpa_batched`, `--page-size 512`, `--context-length 524288`, `--chunked-prefill-size 8192`, `--max-running-requests 64`, `--enable-torch-compile`, `--mem-fraction-static 0.85`, `SGLANG_TPU_USE_SEQ_ALONG_LANE_KV=1`, **`SGLANG_TPU_ENABLE_FP8_LINEAR_SMALL_M_KERNEL=0`**, **`SGLANG_TPU_RPA_EXP2_SOFTMAX=1`**, **`SGLANG_TPU_RPA_SKIP_FULL_TILE_MASK=1`**, and clean **`LIBTPU_INIT_ARGS="--xla_tpu_dvfs_p_state=7"`** (dropping Run 8 Opt 1's 10 extra XLA collective/LHS/SC flags).  
**Comparison Baselines:** Run 8 Opt 1 (`sglang_fp8_opt1_8x_tp2_512k`: `SMALL_M=1` + 11-flag `LIBTPU_INIT_ARGS`, report `muse_glimmer_sglang_fp8_opt1_8x_tp2_xprof.md`) and Run 7 Baseline (`sglang_fp8_8x_tp2_512k`: `--page-size 256`, no RPA opts, `dvfs_p_state=7`). Serving benchmarks compared directly against `results/v7x-8/sglang_fp8*_8x_tp2_512k/*.json`.

> **Measured vs. Inferred Discipline:** Every duration, op count, tensor shape/layout, HBM footprint, async overlap ratio, DVFS P-state sample, and hardware counter below is **measured directly** from the 3 Run 9 Opt 2 `.xplane.pb` traces via `xprof 2.24.4` (and compared against measured Run 8 Opt 1 and Run 7 baselines). Root causes, capture-driver explanations, and next-step projections are explicitly labeled **inferred** or **modelled**.

---

## 1. Executive Summary & Verification of the Three Diagnostic Targets

### Target (1): `decode_bs1` Step Time, XLA FP8 Fusion Efficiency & HBM→VMEM `copy-done` Reduction (`SMALL_M=0`)

**[Measured — Complete Confirmation]:** Setting `SGLANG_TPU_ENABLE_FP8_LINEAR_SMALL_M_KERNEL=0` **eliminated 100% of Run 8 Opt 1's `+0.74 ms/step` regression and beat Run 7 Baseline by `-0.157 ms/step`**, cutting main forward wall time by **`-0.895 ms/step`** (`8.762 → 7.8668 ms`, `p50=7.8669 ms`, range `7.861–7.873 ms`, `n=20`) and forward-to-forward step time by **`-0.895 ms/step`** (`8.828 → 7.9328 ms`, `p50=7.9325 ms`) — matching the serving benchmark drop (`isl1k_osl512_c1` p50 TPOT **`8.82 → 7.93 ms` = `-0.89 ms`**; `isl128_osl128_c1` **`8.82 → 7.92 ms` = `-0.90 ms`**) to `0.00 ms`:

1. **Zero `fp8_linear_small_m` Custom Calls; XLA FP8 `convolution fusion` Restored at `80.5–81.7%` HBM Roofline Efficiency [Measured]:**
   - All `364` FP8 dense linears/step now execute via standard XLA `convolution fusion` (`sglang_tpu/fp8_linear.py:411`, token dim padded to `16`), taking **`4.2449 ms/step`** (`55.46%` of fwd XLA Ops, `53.96%` of `7.867 ms` fwd) vs. Opt 1's **`4.779 ms/step`** in Pallas `fp8_linear_small_m` bodies (**`-0.534 ms` saved in kernel bodies alone**):
     - **MLP Gate+Up (`6656×19968`, 52×):** **`2.2486 ms`** (`43.243 µs/L`, **`80.52%–81.67%` HBM roofline efficiency** in `get_roofline_model`) vs. Opt 1 **`2.851 ms`** (`54.83 µs/L`) = **`-0.602 ms` (`-21.1%` faster)**.
     - **MLP Down (`9984×6656`, 52×):** **`1.2302 ms`** (`23.659 µs/L`) vs. Opt 1 **`1.298 ms`** (`24.97 µs/L`) = **`-0.068 ms` (`-5.2%` faster)**.
     - **Attention `O_proj` (`2048×6656`, 52×):** **`0.0861 ms`** (`1.655 µs/L`) vs. Opt 1 **`0.246 ms`** (`4.73 µs/L`) = **`-0.160 ms` (`-65.0%` / `2.86×` faster)**.
     - **Attention Q+`o_gate` (`6656×2048`, 104×) + K/V (`6656×128`, 104×):** `0.5375 + 0.1424 = 0.6799 ms` (`5.169` / `1.369 µs/L`) vs. Opt 1 `0.384 ms` (`+0.296 ms` kernel body) + restored FP8 online ActQuant (`0.1495 ms`, `624` ops) — overwhelmingly outweighed by the VMEM copy and RMSNorm wins below.
2. **HBM→VMEM `copy-done` Stalls Collapsed `20.7×` (`0.840 → 0.0407 ms/step`, `-0.799 ms` / `-95.2%`) [Measured]:**
   - Direct XLA Ops `copy-done` time dropped from **`0.840 ms/step`** (`895` pairs in Opt 1) to **`0.0407 ms/step`** (`756` `copy-done` @ `0.05 µs` avg; **`0.0477 ms/step`** including `0.0070 ms` `copy-start`, **`-0.792 ms/step` reclaimed**).
   - `analyze_async_overlap` confirms `by_op["copy"]` exposed async window fell **`10.1×`** (`141.88 → 14.05 ms` across 20 steps), **hidden copies jumped `27.4×`** (`460 [2.6%] → 12,589 [83.3%]`), **exposed copies plunged `13.9×`** (`10,020 [56.0%] → 720 [4.8%]`), and total async overlap climbed from **`87.49%` to `95.71%`**.
   - Timeline inspection of Layer 0 (`copy-start.704` → `copy-done.704` for `o_proj` weight `f8e4m3fn[2048,6656]`) shows XLA launching `copy-start.704` **`11.06 µs` ahead** of `copy-done.704`, overlapping `99.98%` of the 13.63 MB DMA behind `o_gate` GEMM (`6.79 µs`) + norm/reshape (`copy-done.704` = `0.002 µs`; 52L average = `0.254 µs/L` / `0.0132 ms/step` vs. Opt 1 `4.90 µs/L` / `0.255 ms/step`, **`19.3×` lower**). All `o_gate`/Q weight (`0.260 ms`), redundant `3–4×` `bf16[1,6656]` activation (`0.150 ms`), and `f32` scale (`0.135 ms`) stalls vanished completely.
   - **Bonus Fusion & HW Efficiency Win:** Removing `small_m`'s opaque custom-call boundaries also cut `RMSNorm` (`layernorm.py`) by **`-0.195 ms/step`** (`0.667 → 0.4716 ms`, **`-29.3%`**), lifted capture-wide HW `HBM Rd+Wr` by **`+2.87 pp`** (`30.78% → 33.65%`, `99.72%` Rd) and `Avg MXU Busy` (`3.45% → 3.93%`), and restored accurate `get_roofline_model` classification (**`bound_by: "HBM"`**, `23.78%` efficiency, `816.32 GiB/s` vs. Opt 1's misclassified `Compute`).
   - **36K-KV Decode Tail Confirmed (`prefill_32k` tail, 8 steps at `kv=36,007..36,014`):** `bs=1` decode forward dropped **`8.824 → 7.921–7.930 ms`** (mean `7.940 ms` incl. one `8.051 ms` step = **`-0.884 ms/step`**), reconciling `isl32k_osl1k_c1` TPOT (`8.88 → 7.99 ms`, `-0.89 ms`) and `isl512k_osl256_c1` TPOT (`9.45 → 8.55 ms`, `-0.90 ms`).
3. **New Diagnostic Discovery — Countervailing `+0.255 ms/step` `distributed_all_reduce` Shift (`0.318 → 0.5729 ms`) [Measured + Inferred]:**
   - In Opt 2 `decode_bs1`, the 105× `bf16[1,6656]` TP=2 `distributed_all_reduce` ops rose from Opt 1's **`0.3135 ms`** (`2.986 µs/call`: Attn AR `3.13 µs`, MLP AR `2.85 µs`) to **`0.5685 ms`** (`5.414 µs/call`, bimodal: **Attn AR `6.748 µs`** vs. **MLP AR `4.249 µs`**; `+0.255 ms/step`). Both `TPU:0` (`6.583 µs`) and `TPU:1` (`6.830 µs`) enter within `0.33 µs` of each other, ruling out core skew. Similarly, `RPAd_SWA` rose `+1.73 µs/L` (`7.95 → 9.68 µs/L`, `+0.068 ms/step`, with one outlier layer `RPAd.56` at `15.60 µs`).
   - *Inferred:* Two Opt 2 changes co-occurred here: (a) dropping the 10 `LIBTPU_INIT_ARGS` flags (Opt 1's `2.99 µs` AR was `-1.12 µs` faster than Run 7's `4.11 µs` which also used only `dvfs_p_state=7`) and (b) XLA's background HBM weight prefetching overlapping attention/AR windows. Re-testing the non-SC subset of `LIBTPU_INIT_ARGS` (e.g., LHS `rerun=10` / collective fusion) could potentially recover **`~0.25 ms/step`** (`7.93 → ~7.68 ms` TPOT).

### Target (2): `decode_bs64` Capture Audit (`bs=64` vs. `bs=25→32`) & Exact `RPAd` Verification

> **CRITICAL CAPTURE DISCREPANCY IN `decode_bs64/tp0_dp0.xplane.pb` [Measured]:**  
> **NO — `decode_bs64/tp0_dp0.xplane.pb` DID NOT CAPTURE TRUE `bs=64`!** Just as in Run 8 Opt 1, host `step[...]` metadata proves **all 20 captured steps (`40` trace records) ran `step[DECODE bs=25]`** (`num_rids=25`, `num_reqs=25`, `padded_total_num_scheduled_tokens=32`, `min_kv_length=430..449`), executing the **`bs=32` compiled graph** `vocab_parallel_embedding_L500_split13_fwd(15845799321896692104)`. Verbatim HLO custom-call shapes prove **`s32[33]` (`num_seqs+1=33`), `s32[32]` (`num_seqs=32`), `s32[32800]` (`num_page_indices=32,800` = `128.125 KiB`), and `bf16[1,32,8,2,128]`** — **NOT** `serve.num_seqs=64` / `num_page_indices=65600` (`256.25 KiB`). *(Inferred from `capture_phased_xprof.py` + `dp=4` per host: sending `c=100` prompts to a 4-DP host distributes `25` requests per DP replica.)*

- **Measured `decode_bs64` (`bs=25 → bucket 32`, `n=20`) Active `RPAd` & Step Time [Measured]:**
  - Main forward: **`8.0789 ms`** (`p50=8.0790 ms`, range `8.074–8.084 ms`), F2F: **`8.1800 ms`** (`p50=8.1804 ms`), matching Opt 1 `decode_bs64` (`8.073 ms` fwd / `8.174 ms` f2f) within `+6 µs` (because `SMALL_M` was already inactive at `M=32`).
  - **Active `RPAd` (`bs=25 → bucket 32`, `kv=430..449`):** **`1.0973 ms/step`** (`13.64%` of fwd XLA Ops) = **`39× 21.737 µs/L` (`0.8477 ms`) SWA** + **`13× 19.197 µs/L` (`0.2496 ms`) Full** (identical to Opt 1's `1.096 ms`: `21.70` / `19.20 µs/L`).
  - **Dead `RPAm` (`0` prefill tokens):** **`0.4604 ms/step`** (`5.72%` of fwd XLA Ops) = **`13× 17.915 µs/L` (`0.2329 ms`) Full** + **`39× 5.833 µs/L` (`0.2275 ms`) SWA**.
  - **FP8 XLA GEMMs (`T=32`):** **`4.1742 ms/step`** (`51.89%`; MLP Gate+Up `41.384 µs/L` at **`85.90%–86.22%` HBM roofline efficiency**; MLP Down `24.666 µs/L`; `O_proj` `1.694 µs/L`).
- **Verification of `seqs=64, page_size=512, num_page_indices=65600` (`256.25 KiB < 512 KiB`) & `c=512` Cliff Elimination [Measured]:**
  - **Direct HLO Shape Proof in `prefill_32k` (`split7_fwd`):** Both `RPAm` and `RPAd` compile with verbatim operands **`s32[65]{0:T(128)}`, `s32[64]{0:T(128)}`, `s32[65600]{0:T(1024)}`** (`65,600 × 4 B = 256.25 KiB < 512 KiB` SMEM limit, halving Run 7's `512.25 KiB` spill), and idle `RPAd` runs cleanly at **`6.865 µs/L` (SWA) / `7.025 µs/L` (Full)** (`0.3590 ms/step`).
  - **End-to-End `c=512` (`bs=64/replica`) Serving Benchmark (`isl1k_osl512_c512.json`):** Opt 2 holds **`18.66 ms` TPOT / `16.02 ms` ITL / `22,159.0 tok/s`** (**`3.59×`** faster than Run 7's SMEM-cliff `80.32 ms` TPOT / `78.15 ms` ITL / `6,176.4 tok/s`; vs. Opt 1's `17.47 ms` TPOT / `15.02 ms` ITL / `24,659.3 tok/s`).
  - **Unmeasured Gap:** Exact active `RPAd` latency at live `bs=64` (`step[DECODE bs=64]`, `padded=64`) remains unmeasured in XProf because `decode_bs64` hit `bs=25 → bucket 32`. Future `bs=64` captures must send **`c >= 256` directly to one 4-DP host** (or `c >= 512` across 8 replicas) with `osl >= 256` and confirm `num_rids=64` in host trace metadata.

### Target (3): `prefill_32k` Chunk Time, Full `RPAm` Time, HW MXU/HBM Utilization & Literal DVFS `P State = 7`

**[Measured — All Confirmed & Improved]:**
- **Full 52-Layer 8K Chunk #2 (`T=8192`, `kv=32,768`):** **`270.482 ms`** (`270.427 ms` XLA Ops) vs. Opt 1 **`272.256 ms`** (**`-1.774 ms` / `-0.65%` faster**), reconciling `isl32k_osl1k_c1` TTFT improving **`1,097.82 → 1,084.09 ms` (`-13.73 ms`, `-1.25%`)** and `-45.52 ms` (`-4.03%`) vs. Run 7 (`1,129.61 ms`). Partial Chunk #1 (`47/52L`): `231.541 ms` (vs. Opt 1 `232.094 ms`); Tail Chunk #3 (`3,238→4096`): `146.938 ms` (vs. Opt 1 `146.120 ms`).
- **Active `RPAm` Full NoPE (13L) & SWA (39L) in Chunk #2:**
  - **Full `RPAm` (`RPAm-p512-b1-q768-k512`, 13L):** **`53.8981 ms`** (`19.93%` of chunk, **`4,146.01 µs/L`**), matching Opt 1 (`53.755 ms` / `4,135.0 µs/L`, `+0.27%`) and sustaining the **`-17.35%` speedup** vs. Run 7 (`5,016.4 µs/L`, which cut 512K TTFT from `51.81 s` to `44.77 s`, `-13.6%`).
  - **SWA `RPAm` (`RPAm-p512-b1-q768-k512-sw2048`, 39L):** **`21.3635 ms`** (`7.90%`, **`547.78 µs/L`**), **`-2.35%` faster** than Opt 1 (`21.877 ms` / `561.0 µs/L`) and **`-7.03%` faster** than Run 7 (`589.2 µs/L`).
- **HW MXU & HBM Utilization (`get_utilization_viewer`, TPU:0, capture-wide):**
  - **`Avg MXU Busy = 49.05%`** (`30.53%` FP8 `E4M3+E5M2`, `18.52%` BF16; **`+0.77 pp`** over Opt 1 `48.28%`).
  - **`HBM Rd+Wr - core 0 = 32.62%`** (`77.85%` Read / `22.15%` Write; **`+0.58 pp`** over Opt 1 `32.04%`).
  - `Vector ALUs = 27.49%`, `Scalar Unit = 3.33%`, `VPU = 17.85%`, `Ext Throttle = 0.0%`, `LDIDT Droop = 1.78%`.
- **Literal DVFS `P State = 7` Confirmed Across All 3 Traces (`_counters_` `P state`):**
  - `decode_bs1`: `TPU:0` = **`7`** (`23/23` samples), `TPU:1` = **`7.0`** (`20/20` samples), `0` SW DVFS throttle clocks/events.
  - `decode_bs64`: `TPU:0` = **`7`** (`23/23` samples), `TPU:1` = **`7.0`** (`20/20` samples), `0` SW DVFS throttle clocks/events.
  - `prefill_32k`: `TPU:0` = **`7`** (`12/12` samples), `TPU:1` = **`7.0`** (`11/11` samples), `0` SW DVFS throttle clocks/events.

---

## 2. Trace Coverage, Hardware Constants & Summary Metrics

### 2.1 Coverage & Session Read Metadata [Measured]

Each trace (`tp0_dp0.xplane.pb`) covers **1 TPU v7x chip (`2` TensorCores: `/device:TPU:0` and `/device:TPU:1` = `1` TP=2 replica out of `8` replicas / `16` TCs on `v7x-8`)**, plus `/host:CPU`. Both TensorCores carry symmetric, full XLA op timelines (`TPU:1` records anonymous `region.*` symbols while executing identical op counts and timings). Coverage over 1 of 8 DP replicas cannot observe cross-replica imbalance; intra-replica TP=2 sync latency is fully captured. In `prefill_32k` only, dropping Opt 1's explicit SC offload `=false` flag enabled `8` tiny SparseCore gather-offload ops on `/device:TPU:0 SparseCore 0` (`gather_offload_custom_fusion.7/.9`, `355 µs` in 8K Chunk #2, `165 µs` in 4K Chunk #3; `0` SC collective offload).

| Trace Label | File & Size | Read Time | Devices Traced & XLA Op Event Counts (excl. HW counters) | `LLO` Debug Info (`get_llo_analysis`) | Actual Captured Workload (Host `step[...]` & HLO Modules) |
| :--- | :--- | ---: | :--- | :--- | :--- |
| **`SGLang Opt 2 decode_bs1`** | `decode_bs1/tp0_dp0.xplane.pb` (`52.2 MB`) | `53.2 s` | `/device:TPU:0`: `98,800`, `/device:TPU:1`: `98,789` (0 SC ops; excl. `94,039` `counters_0`) | `UNAVAILABLE` (`LLO_DATA_ABSENT`) | `20` pure decode steps, `bs=1`, `padded=1`, `kv=281..300` (`split8_fwd`, **`7.867 ms`** fwd, **`7.933 ms`** f2f) |
| **`SGLang Opt 2 decode_bs64`** | `decode_bs64/tp0_dp0.xplane.pb` (`50.9 MB`) | `59.5 s` | `/device:TPU:0`: `93,880`, `/device:TPU:1`: `93,859` (0 SC ops; excl. `94,039` `counters_0`) | `UNAVAILABLE` (`LLO_DATA_ABSENT`) | `20` pure decode steps, **`bs=25` (NOT 64!)**, `padded=32`, `kv=430..449` (`split13_fwd`, **`8.079 ms`** fwd, **`8.180 ms`** f2f) |
| **`SGLang Opt 2 prefill_32k`** | `prefill_32k/tp0_dp0.xplane.pb` (`107.1 MB`) | `67.8 s` | `/device:TPU:0`: `55,049`, `/device:TPU:1`: `55,049`; SparseCore `0` (`TPU:0`): `8` `Sparse Core Ops` + `4` `TEC 0` (sparse; gather-only) | `UNAVAILABLE` (`LLO_DATA_ABSENT`) | `1` partial 8K chunk (`47/52L`, `231.541 ms`) + `1` full 8K chunk (`52L`, **`270.482 ms`**, `kv=32,768`) + `1` tail `3,238→4096` chunk (`146.938 ms`, `kv=36,006`) + `8` `bs=1` decode steps (`7.921–8.051 ms`, `kv=36,007..36,014`) |

### 2.2 Hardware Constants (`get_device_information` / `get_roofline_model`) [Measured]

- **Accelerator:** `TPU v7x` (`2` TensorCores/chip, `has_megacore=0`, `has_merged_vmem=1`, `time_scale_multiplier=1.15785`)
- **Peak FLOP/s (BF16 roofline baseline):** `1,028,750.0 GFLOP/s` (`1,028.75 TFLOP/s` per TC; FP8 MXU runs up to 2× BF16 theoretical rate, reaching `1,041.46 TFLOP/s` aggregate across all 364 FP8 GEMMs in 8K prefill Chunk #2)
- **Peak HBM Bandwidth:** `3,433.0 GiB/s` = **`3,686.16 GB/s`** per TC (`hbm_ridge_point = 279.085 FLOP/byte`, verified via `1,028,750 / 3,686.16 = 279.085`)
- **Peak VMEM Bandwidth:** `27,180.0 GiB/s` Read (`29,184.3 GB/s`), `19,932.0 GiB/s` Write (`21,401.8 GB/s`)
- **HBM Capacity (`get_memory_profile`):** `94.74 GiB` per TC; **Peak HBM Usage:** `81.80 GiB` (`decode_bs1`, `12.94 GiB` free), `81.85 GiB` (`decode_bs64`, `12.89 GiB` free), `81.90 GiB` (`prefill_32k`, `12.84 GiB` free) — `86.34%–86.45%` utilization (`1.0 GiB` stack + `80.80–80.90 GiB` heap).

### 2.3 Consolidated Utilization, DVFS, Memory & Roofline Table (Run 9 Opt 2 vs. Run 8 Opt 1) [Measured]

> **What the Cost Model Cannot See:**
> 1. `get_kpi_metrics` and `get_overview` return `mxu_utilization_percent: null` (`mxu_utilization_status.status: "unavailable"`) because the overview/KPI reducer did not reduce the raw `counters_0` plane, and `get_kernel_utilization` exits 1 (`INTERNAL_ERROR: no data returned`). **`get_utilization_viewer` DOES reduce `counters_0` cleanly**, supplying exact hardware MXU, HBM, Vector ALU, Scalar Unit, and throttle readings (capture-wide free-running clock denominator).
> 2. Pallas custom calls (`RPAd`, `RPAm`, `rpa_metadata_schedule`) carry 0 XLA cost-model FLOPs/bytes (`has_opaque_custom_calls: true` in decode; `custom_call_share_pct: 12.09%` in `prefill_32k`). Consequently, `get_roofline_model` / `get_kpi_metrics` `compute_efficiency_percent` (`15.08%` / `16.05%` / `18.11%`) and `hbm_bw_utilization_percent` (`23.78%` / `23.33%` / `12.99%`) are **cost-model lower bounds** diluted by capture idle (`50.1%–51.6%`) and unmodelled custom calls. Never substitute `compute_efficiency_percent` for HW MXU utilization.

| Metric (Source Tool) | Opt 2 `decode_bs1` (vs. Opt 1) | Opt 2 `decode_bs64` (`bs=25→32`*, vs. Opt 1) | Opt 2 `prefill_32k` (vs. Opt 1) |
| :--- | ---: | ---: | ---: |
| **Literal DVFS `P State`** (`_counters_` `P state`, TPU:0 / TPU:1) | **`7`** (`23/20`, same) | **`7`** (`23/20`, same) | **`7`** (`12/11`, same) |
| **Ext Throttle / LDIDT Droop Skipped** (`get_utilization_viewer`) | `0.0%` / `0.14%` (vs. `0.42%`) | `0.0%` / `0.29%` (vs. `0.30%`) | `0.0%` / `1.78%` (vs. `1.79%`) |
| **HW `Avg MXU Busy`** (`get_utilization_viewer`) | **`3.93%`** (`3.68%` FP8, `0.25%` BF16; vs. `3.45%`) | **`4.46%`** (`3.48%` FP8, `0.97%` BF16; vs. `4.42%`) | **`49.05%`** (`30.53%` FP8, `18.52%` BF16; vs. `48.28%`) |
| **HW `MXU matpush`** (`get_utilization_viewer`) | `18.10%` (vs. `15.99%`) | `18.65%` (vs. `18.47%`) | `8.60%` (vs. `8.76%`) |
| **HW `HBM Rd+Wr - core 0`** (`get_utilization_viewer`) | **`33.65%`** (`99.72%` Rd; **+2.87 pp** vs. `30.78%`) | **`34.79%`** (`98.19%` Rd; vs. `34.40%`) | **`32.62%`** (`77.85%` Rd; **+0.58 pp** vs. `32.04%`) |
| **HW `Vector ALUs` / `Scalar Unit` / `VPU`** (`get_utilization_viewer`) | `1.34%` / `1.23%` / `1.05%` | `3.58%` / `2.60%` / `2.67%` | `27.49%` / `3.33%` / `17.85%` |
| **HW `ICI (Read)` / `ICI (Write)` / `SC Vector`** (`get_utilization_viewer`) | `0.0%` / `0.0%` / `0.0%` | `0.0%` / `0.0%` / `0.0%` | `0.0%` / `0.0%` / `0.02%` |
| **Device Duty Cycle** (`get_kpi_metrics`) | `96.4%` (vs. `97.8%`) | `97.6%` (vs. `97.3%`) | `99.8%` (vs. `99.9%`) |
| **Roofline `bound_by` / Efficiency / `hbm_bw`** (`get_roofline_model`) | **`HBM`** (`23.78%`, `816.32 GiB/s`, `OI=126.7`) | **`HBM`** (`23.33%`, `800.97 GiB/s`, `OI=133.6`) | **`Compute`** (`18.11%` LB, `445.86 GiB/s`, `OI=342.0`) |
| **Peak HBM Usage / Free** (`get_memory_profile`) | `81.80 GiB` / `12.94 GiB` | `81.85 GiB` / `12.89 GiB` | `81.90 GiB` / `12.84 GiB` |
| **Async Copy Overlap (`by_op["copy"]`)** (`analyze_async_overlap`) | **`92.87%`** (`12,589` hidden / `720` exp vs. `460` / `10,020`!) | **`96.44%`** (`9,930` hidden / `460` exp) | **`99.51%`** (`3,795` hidden / `472` exp) |
| **Steady-State Fwd / F2F Step Time** (`events_db`, `TPU:0`) | **`7.867 ms` / `7.933 ms`** (**`-0.895 ms`** vs. `8.762`/`8.828`) | **`8.079 ms` / `8.180 ms`** (vs. `8.073`/`8.174`) | **`270.482 ms`** *(full 8K Chunk #2, **`-1.774 ms`** vs. `272.256`)* |

---

## 3. Exact Per-Step & Per-Chunk Op Breakdowns (Run 9 Opt 2 vs. Run 8 Opt 1 & Run 7)

### 3.1 `decode_bs1`: Complete Accounting of the `-0.895 ms/step` Speedup (`TPU:0`, `n=20`) [Measured]

| Op Category | Run 7 Base (`ms/step`) | Run 8 Opt 1 (`SMALL_M=1`) | **Run 9 Opt 2 (`SMALL_M=0`)** | Delta Opt 2 vs. Opt 1 | Opt 2 Share (`%` of `7.655 ms` fwd ops) | Diagnostic Evidence |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **MLP Gate+Up (`6656×19968`, 52×)** | `2.257` | `2.851` (`54.83 µs/L`) | **`2.2486`** (`43.24 µs/L`) | **`-0.6024`** | `29.38%` | XLA `convolution fusion` (`80.5–81.7%` HBM roofline!) |
| **MLP Down (`9984×6656`, 52×)** | `1.217` | `1.298` (`24.97 µs/L`) | **`1.2302`** (`23.66 µs/L`) | **`-0.0678`** | `16.07%` | XLA `convolution fusion` |
| **Attn `O_proj` (`2048×6656`, 52×)** | `0.086` | `0.246` (`4.73 µs/L`) | **`0.0861`** (`1.66 µs/L`) | **`-0.1599`** | `1.12%` | **`2.86×` faster** than Pallas `small_m` |
| **Attn Q+`o_gate` (104×) + K/V (104×)** | `0.692` | `0.384` | **`0.6799`** (`5.17`/`1.37 µs/L`) | `+0.2959` | `8.88%` | Restored XLA fusions (no forced weight/act VMEM stalls) |
| **FP8 Online ActQuant (`fp8_linear.py:337–346`)** | `~0.245` | `0.000` | **`0.1495`** (`624` ops) | `+0.1495` | `1.95%` | `divide_convert` `0.0945` + `abs_max` `0.0550 ms` |
| **HBM→VMEM `copy-done` + `copy-start`** | `0.045` | **`0.840`** (`895` pairs) | **`0.0477`** (`0.0407` done + `0.0070` start) | **`-0.7923`** | **`0.62%`** | **`20.7×` drop in `copy-done`!** (`o_proj` wt `0.255 → 0.0132 ms`) |
| *Subtotal: FP8 Dense Linears + ActQuant + VMEM Copies* | *`4.542`* | *`5.619`* | ***`4.4420`*** | ***`-1.1770`*** | *`58.03%`* | **Total net savings from `SMALL_M=0` on FP8 + DMA path!** |
| **Dead `RPAm` (39 SWA + 13 Full, `0` prefill tok)** | `0.732` | `0.845` (`16.70`/`14.89 µs`) | **`0.8414`** (`16.56`/`15.05 µs`) | `-0.0036` | **`10.99%`** | **100% wasted on decode-only steps** (`0.6457` SWA + `0.1957` Full) |
| **Collectives (`105×` TP=2 AR + `1×` LM AR)** | `0.436` | `0.318` (`2.99 µs`) | **`0.5729`** (`5.41 µs` avg) | **`+0.2549`** | **`7.49%`** | Bimodal: Attn AR `6.75 µs`, MLP AR `4.25 µs` (0.33 µs skew) |
| **Active `RPAd` (39 SWA + 13 Full)** | `0.580` | `0.407` (`7.95`/`7.49 µs`) | **`0.4758`** (`9.68`/`7.57 µs`) | `+0.0688` | `6.22%` | `-18.0%` faster than Run 7; SWA `0.3774` + Full `0.0984 ms` |
| **RMSNorm (`layernorm.py`)** | `0.680` | `0.667` | **`0.4716`** (`888` ops) | **`-0.1954`** | `6.16%` | **`-29.3%` faster** after removing `small_m` fusion barriers! |
| **LM Head (`logits_processor.py:1760`)** | `0.466` | `0.471` | **`0.4712`** (`465.9 µs` conv) | `+0.0002` | `6.16%` | BF16 `101056×6656` (`78.33%` HBM roofline) |
| **RPA Schedule (`0.0238`) + Prep/Pack (`0.1140`)** | `0.080` | `0.081` | **`0.1378`** | `+0.0568` | `1.80%` | `rpa_metadata_schedule` (4× `5.95 µs`) + KV pack/reshape |
| **RoPE (`0.0801`) + SiLU/Residual/Misc (`0.1615`)** | `0.303` | `0.141` | **`0.2416`** | `+0.1006` | `3.16%` | Includes `muse_glimmer.py:321` gate/reshape |
| **Total Fwd XLA Ops / Main Module Wall / F2F** | **`7.819` / `8.024` / `8.091`** | **`8.549` / `8.762` / `8.828`** | **`7.6546` / `7.8668` / `7.9328`** | **`-0.894` / `-0.895` / `-0.895`** | **`100.0%`** | **Post-fwd (`0.0436 ms`: `argmax`/`index`/`index_copy`) + gap (`0.0224 ms`) → `7.933 ms` f2f (`7.93 ms` TPOT!)** |

### 3.2 `decode_bs64` (`bs=25 → bucket 32`, `split13_fwd`, `TPU:0`, `n=20`) vs. Run 8 Opt 1 [Measured]

| Op Category (`split13_fwd`, `T=32`) | Opt 1 `decode_bs64`* (`ms/step`) | **Opt 2 `decode_bs64`* (`ms/step`)** | Share (`%` of `8.044 ms` fwd ops) | Ops/Step | Key Hardware Behavior |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **FP8 XLA GEMMs (`fp8_linear.py:411`)** | `4.181` | **`4.1742`** | **`51.89%`** | `364` | Gate+Up `2.1520 ms` (`41.38 µs/L`, **`85.9–86.2%` HBM roofline**), Down `1.2826 ms` (`24.67 µs/L`), Q/`o_gate`/K/V `0.6514 ms`, `O_proj` `0.0881 ms` (`1.69 µs/L`) |
| **Active `RPAd` (39 SWA + 13 Full, `bs=25→32`)** | `1.096` | **`1.0973`** | **`13.64%`** | `52` | SWA `0.8477 ms` (`21.74 µs/L`), Full `0.2496 ms` (`19.20 µs/L`); `kv=430..449` |
| **Collectives (`105×` TP=2 AR + `1×` LM AR)** | `0.615` | **`0.6250`** | `7.77%` | `106` | `bf16[32,6656]` AR + LM `bf16[32,2,101056]` AR (`5.90 µs` avg; **0% async overlap**) |
| **LM Head (`logits_processor.py:1760`)** | `0.523` | **`0.5339`** | `6.64%` | `3` | `fusion` `495.5 µs` (**`73.65%` HBM roofline**) + softcap/scale |
| **Dead `RPAm` (39 SWA + 13 Full, `0` prefill tok)** | `0.460` | **`0.4604`** | **`5.72%`** | `52` | **100% wasted:** Full `0.2329 ms` (`17.92 µs/L`) + SWA `0.2275 ms` (`5.83 µs/L`) |
| **RMSNorm (`layernorm.py`)** | `0.296` | **`0.2964`** | `3.68%` | `1,007` | Clean XLA fusion at `M=32` |
| **FP8 Online ActQuant (`fp8_linear.py:337–346`)** | `0.295` | **`0.2954`** | `3.67%` | `572` | Unfused `abs_reduce_fusion` + `divide_convert_fusion` |
| **Copy (`copy` `0.1154` + `copy-done` `0.0772` + `copy-start` `0.0062`)** | `0.198` | **`0.1988`** | `2.47%` | `1,456` | `97.70%` async overlap (`analyze_async_overlap`); standalone `f8e4m3fn[32,1,256]` KV copy `0.1154 ms` |
| **RoPE (`0.1263`) + Other/SiLU/Misc (`0.1191`)** | `0.250` | **`0.2454`** | `3.05%` | `835` | `utils.py:94`, `base.py:369`, `muse_glimmer.py:321` |
| **Logits Layout Copy (`copy.312` `bf16[32,2,101056]`)** | `0.058` | **`0.0499`** | `0.62%` | `2` | **`copy.312` = `48.08 µs`** (**`1.26%` VMEM Write roofline!**) |
| **RPA Schedule (`0.0219`) + Prep/Pack (`0.0460`)** | `0.068` | **`0.0679`** | `0.84%` | `213` | `rpa_metadata_schedule` (4× `5.47 µs`) |
| **Total Fwd XLA Ops / Main Module Wall / F2F** | **`8.039` / `8.073` / `8.174`** | **`8.0444` / `8.0789` / `8.1800`** | **`100.0%`** | **`4,662`** | **Post-fwd (`0.0754 ms`: `argmax` `26.2 µs` + `index`/`pad`) + gap (`0.0257 ms`) → `8.180 ms` f2f** |

### 3.3 `prefill_32k`: Complete 52-Layer 8K Chunk #2 (`T=8192`, `kv=32,768`) & Tail 4K Chunk #3 [Measured]

| Op Category (`TPU:0`, `events_db`) | Opt 1 Chunk #2 (`8K`) | **Opt 2 Chunk #2 (`8K`, 52L)** | Share (`%`) | Opt 2 Tail Chunk #3 (`4K`) | Delta Opt 2 vs. Opt 1 (`8K`) & Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **FP8 XLA GEMMs (`fp8_linear.py:411`)** | `103.075 ms` | **`102.2755 ms`** | **`37.81%`** | `58.2101 ms` (`39.62%`) | **`-0.800 ms`**; **`1,041.46 TFLOP/s`** (`106.52 TFLOP`; Gate+Up `1,026.7 µs/L`, Down `556.0 µs/L`) |
| **Active `RPAm` Full NoPE (13L, `p512`)** | `53.755 ms` | **`53.8981 ms`** | **`19.93%`** | `29.3546 ms` (`19.98%`) | **`4,146.01 µs/L`** (`+0.143 ms` vs. Opt 1; **`-17.35%`** vs. Run 7 `5,016.4 µs/L`) |
| **FP8 Online ActQuant (`fp8_linear.py:337–346`)** | `27.485 ms` | **`27.4716 ms`** | **`10.16%`** | `15.0699 ms` (`10.26%`) | Unfused `abs_reduce_fusion` + `divide_convert_fusion` |
| **Collectives (`105×` TP=2 AR + `1×` LM AR)** | `27.393 ms` | **`27.0528 ms`** | **`10.00%`** | `13.7307 ms` (`9.34%`) | **`-0.340 ms`** (`255.22 µs/call` vs. Opt 1 `260.3 µs/call`; 0% async overlap, 0% SC AR) |
| **RMSNorm (`layernorm.py`)** | `25.556 ms` | **`25.7116 ms`** | **`9.51%`** | `13.5243 ms` (`9.20%`) | Combined unfused **RMSNorm + ActQuant = `53.183 ms` (`19.66%` of 8K chunk!)** |
| **Active `RPAm` SWA `sw2048` (39L, `p512`)** | `21.877 ms` | **`21.3635 ms`** | **`7.90%`** | `9.8157 ms` (`6.68%`) | **`547.78 µs/L`** (**`-0.514 ms` / `-2.35%`** vs. Opt 1; **`-7.03%`** vs. Run 7) |
| **RoPE (`rotary_embedding`)** | `8.212 ms` | **`7.9983 ms`** | `2.96%` | `3.7893 ms` (`2.58%`) | `-0.214 ms` |
| **Other (SiLU, reshapes, misc)** | `3.673 ms` | **`3.3066 ms`** | `1.22%` | `2.1638 ms` (`1.47%`) | `-0.366 ms` |
| **LM Head (`logits_processor.py`)** | `0.575 ms` | **`0.6004 ms`** | `0.22%` | `0.6008 ms` (`0.41%`) | Includes `copy.314` (`bf16[64,2,101056]`, `84.1 µs`) |
| **Dead Idle `RPAd` (52L, `seqs=64, p512, pi=65600`)** | `0.373 ms` | **`0.3590 ms`** | `0.13%` | `0.3597 ms` (`0.24%`) | `6.87 µs/L` SWA + `7.03 µs/L` Full (`256.25 KiB < 512 KiB` verified!) |
| **Copy / `copy-done` + `rpa_metadata_schedule`** | `0.286 ms` | **`0.3893 ms`** | `0.14%` | `0.2635 ms` (`0.18%`) | `0.3216 ms` DMA + `0.0677 ms` schedule |
| **Total XLA Ops / Module Wall Time** | **`272.226` / `272.256 ms`** | **`270.427` / `270.482 ms`** | **`100.0%`** | **`146.882` / `146.938 ms`** | **`-1.774 ms` (`-0.65%`) faster 8K chunk; `isl32k_osl1k_c1` TTFT `1,097.8 → 1,084.1 ms`!** |

---

## 4. Top Hot Ops: Provenance, Fusion Context & Verbatim Custom-Call Shapes [Measured]

> Note: Source files under `/sgl-workspace/sglang/...` reside in the remote server container image and are absent on this offline host, so `source` carries the verbatim in-trace `file:line` and `source_file` is omitted. For fusions where `get_hlo_text` truncated before the fused sub-computation body (~195 KB), the fusion name and `kind` (`kOutput`/`kLoop`) are verified from `get_kernel_stats` / `get_hlo_neighborhood` and `fused_with` notes when sub-body ops were inferred from HLO category/name or unavailable.

### 4.1 `decode_bs1` (`vocab_parallel_embedding_L500_split8_fwd(5126802654566879433)`, `n=20`)

| Trace Name / Family | HLO Op | In-Trace Source (`file:line`) | Per-Call (`µs`) | Fusion & Fused Ops | Verbatim Call Shapes (`operands` → `outputs`) |
| :--- | :--- | :--- | ---: | :--- | :--- |
| `fusion.90` (52× MLP Gate+Up FP8) | `fusion` (`kOutput`) | `/sgl-workspace/sglang/sglang_tpu/fp8_linear.py:411` | `43.24` (`40.98–46.46`) | `fusion.90` (`kOutput` `convolution fusion`; `calls=%fused_computation.142`, sub-body truncated in `get_hlo_text`) | N/A (`f8e4m3fn[16,6656] × f8e4m3fn[6656,19968] → bf16[16,19968]`, `80.5–81.7%` HBM roofline) |
| `fusion.*` (52× MLP Down FP8) | `fusion` (`kOutput`) | `/sgl-workspace/sglang/sglang_tpu/fp8_linear.py:411` | `23.66` (`23.07–25.37`) | `fusion` (`kOutput` `convolution fusion`; sub-body truncated) | N/A (`f8e4m3fn[16,9984] × f8e4m3fn[9984,6656] → f32[16,6656]`) |
| `RPAm-p512-b1-q768-k512-sw2048.47` (39×, dead) | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/attention/pallas/batched_rpa/kernel.py:1112` *(dispatcher: `wrapper.py:1027`)* | `16.56` | Unfused (`fusion: null`, `fused_with: []`) | `in` (19): `s32[2]{0:T(128)}`, `s32[1]{0:T(128)S(6)}`, `s32[1025]{0:T(1024)}`, 5×`s32[53248]{0:T(1024)}`, `s32[106496]{0:T(1024)}`, `s32[159744]{0:T(1024)}`, `s32[532480]{0:T(1024)}`, 4×`s32[53248]{0:T(1024)}`, `s32[1]{0:T(128)}`, `bf16[1,1,8,2,128]{4,3,2,1,0:T(2,128)(2,1)}`, `f8e4m3fn[2,32,4,512]{3,2,1,0:T(4,128)(4,1)}`, `f8e4m3fn[9785,2,32,4,512]{4,3,2,1,0:T(4,128)(4,1)}` → `out` (2): `bf16[1,1,8,2,128]{4,3,2,1,0:T(2,128)(2,1)}`, `f8e4m3fn[9785,2,32,4,512]{4,3,2,1,0:T(4,128)(4,1)}` |
| `distributed_all_reduce.625` (105× TP=2 AR) | `all-reduce` | `/usr/local/lib/python3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | `5.41` (`6.75` Attn, `4.25` MLP) | Unfused (`fusion: null`, `fused_with: []`; sync `replica_groups={{0,1}}`) | N/A (`bf16[1,6656]{1,0:T(2,128)(2,1)S(1)}`) |
| `convolution_reduce_fusion` (1× LM Head) | `fusion` (`kOutput`) | `/sgl-workspace/sglang/python/sglang/srt/layers/logits_processor.py:1760` | `465.92` | `convolution_reduce_fusion` (`kOutput`, `calls=fused_computation.156`) | N/A (`bf16[101056]{0:T(1024)(128)(2,1)S(1)}`, `78.33%` HBM roofline) |
| `RPAd-p512-b8-q1-k2560-sw2048.56` (39×, active) | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/attention/pallas/batched_rpa/kernel.py:1112` *(dispatcher: `wrapper.py:1027`)* | `9.68` (`15.60` outlier L23) | Unfused (`fusion: null`, `fused_with: []`) | `in` (19): `s32[2]{0:T(128)}`, `s32[1]{0:T(128)S(6)}`, `s32[1025]{0:T(1024)}`, 5×`s32[32768]{0:T(1024)}`, `s32[65536]{0:T(1024)}`, `s32[491520]{0:T(1024)}`, `s32[163840]{0:T(1024)}`, 4×`s32[4096]{0:T(1024)}`, `s32[1]{0:T(128)}`, `bf16[1,1,8,2,128]{4,3,2,1,0:T(2,128)(2,1)}`, `f8e4m3fn[2,32,4,512]{3,2,1,0:T(4,128)(4,1)}`, `f8e4m3fn[9785,2,32,4,512]{4,3,2,1,0:T(4,128)(4,1)}` → `out` (2): `bf16[1,1,8,2,128]{4,3,2,1,0:T(2,128)(2,1)}`, `f8e4m3fn[9785,2,32,4,512]{4,3,2,1,0:T(4,128)(4,1)}` |
| `RPAm-p512-b1-q768-k512.23` (13×, dead) | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/attention/pallas/batched_rpa/kernel.py:1112` | `15.05` | Unfused (`fusion: null`, `fused_with: []`) | Same as SWA `RPAm`, with Full KV `f8e4m3fn[12239,2,32,4,512]{4,3,2,1,0:T(4,128)(4,1)}` |
| `RPAd-p512-b8-q1-k2560.20` (13×, active) | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/attention/pallas/batched_rpa/kernel.py:1112` | `7.57` | Unfused (`fusion: null`, `fused_with: []`) | Same as SWA `RPAd`, with Full KV `f8e4m3fn[12239,2,32,4,512]{4,3,2,1,0:T(4,128)(4,1)}` |
| `rpa_metadata_schedule.5` / `.4` (4×) | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/attention/pallas/batched_rpa/schedule.py:1000` | `5.35` / `6.64` (`5.95` avg) | Unfused (`fusion: null`, `fused_with: []`) | `in` (3): `s32[2]{0:T(128)S(1)}`, `s32[1]{0:T(128)S(6)}`, `s32[3]{0:T(128)S(1)}` → `out` (13): `s32[32768..491520]{0:T(1024)S(1)}` (`RPAd`) / `s32[53248..532480]{0:T(1024)S(1)}` (`RPAm`), `s32[1]{0:T(128)}` |

### 4.2 `decode_bs64` (`vocab_parallel_embedding_L500_split13_fwd(15845799321896692104)`, **`bs=25 → bucket 32`**, `n=20`)

| Trace Name / Family | HLO Op | In-Trace Source (`file:line`) | Per-Call (`µs`) | Fusion & Fused Ops | Verbatim Call Shapes (`operands` → `outputs`) |
| :--- | :--- | :--- | ---: | :--- | :--- |
| `fusion.79` (52× MLP Gate+Up FP8) | `fusion` (`kOutput`) | `/sgl-workspace/sglang/sglang_tpu/fp8_linear.py:411` | `41.38` | `fusion.79` (`kOutput` `convolution fusion`) | N/A (`f8e4m3fn[32,6656] × [6656,19968] → bf16[32,19968]`, `85.9–86.2%` HBM roofline) |
| `RPAd-p512-b8-q1-k2560-sw2048.39` (39×, active) | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/attention/pallas/batched_rpa/kernel.py:1112` | `21.74` | Unfused (`fusion: null`, `fused_with: []`) | `in` (19): `s32[33]{0:T(128)}`, `s32[32]{0:T(128)}`, `s32[32800]{0:T(1024)}`, 5×`s32[16384]{0:T(1024)}`, `s32[32768]{0:T(1024)}`, `s32[245760]{0:T(1024)}`, `s32[81920]{0:T(1024)}`, 4×`s32[2048]{0:T(1024)}`, `s32[1]{0:T(128)}`, `bf16[1,32,8,2,128]{4,3,2,1,0:T(2,128)(2,1)}`, `f8e4m3fn[2,32,4,512]{3,2,1,0:T(4,128)(4,1)}`, `f8e4m3fn[9785,2,32,4,512]{4,3,2,1,0:T(4,128)(4,1)}` → `out` (2): `bf16[1,32,8,2,128]{4,3,2,1,0:T(2,128)(2,1)}`, `f8e4m3fn[9785,2,32,4,512]{4,3,2,1,0:T(4,128)(4,1)}` |
| `RPAd-p512-b8-q1-k2560.14` (13×, active) | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/attention/pallas/batched_rpa/kernel.py:1112` | `19.20` | Unfused (`fusion: null`, `fused_with: []`) | Same as SWA `RPAd`, with Full KV `f8e4m3fn[12239,2,32,4,512]{4,3,2,1,0:T(4,128)(4,1)}` |
| `RPAm-p512-b1-q768-k512.14` (13×, dead) | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/attention/pallas/batched_rpa/kernel.py:1112` | `17.92` | Unfused (`fusion: null`, `fused_with: []`) | `in` (19): `s32[33]{0:T(128)}`, `s32[32]{0:T(128)}`, `s32[32800]{0:T(1024)}`, sched `s32[34816..348160]{0:T(1024)}`, `s32[1]{0:T(128)}`, `bf16[1,32,8,2,128]{4,3,2,1,0:T(2,128)(2,1)}`, `f8e4m3fn[2,32,4,512]{3,2,1,0:T(4,128)(4,1)}`, `f8e4m3fn[12239,2,32,4,512]{4,3,2,1,0:T(4,128)(4,1)}` → `out` (2) |
| `RPAm-p512-b1-q768-k512-sw2048.39` (39×, dead) | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/attention/pallas/batched_rpa/kernel.py:1112` | `5.83` | Unfused (`fusion: null`, `fused_with: []`) | Same as Full `RPAm`, with SWA KV `f8e4m3fn[9785,2,32,4,512]{4,3,2,1,0:T(4,128)(4,1)}` |
| `distributed_all_reduce` (106×) | `all-reduce` | `/usr/local/lib/python3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | `5.90` | Unfused (`fusion: null`, `fused_with: []`) | N/A (`bf16[32,6656]`) |
| `fusion` (1× LM Head) | `fusion` (`kOutput`) | `/sgl-workspace/sglang/python/sglang/srt/layers/logits_processor.py:1760` | `495.50` | `fusion` (`kOutput` `convolution fusion`) | N/A (`bf16[1,32,101056]`, `73.65%` HBM roofline) |
| `copy.312` (1× TP=2 logits layout copy) | `copy` | `/sgl-workspace/sglang/sglang_tpu/all_gather_via_all_reduce.py:72` | `48.08` | Unfused (`fusion: null`, `fused_with: []`; `1.26%` VMEM Write roofline) | N/A (`bf16[32,2,101056]`) |
| `rpa_metadata_schedule.4` / `.5` (4×) | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/attention/pallas/batched_rpa/schedule.py:1000` | `5.47` | Unfused (`fusion: null`, `fused_with: []`) | `in` (3): `s32[33]{0:T(128)S(1)}`, `s32[32]{0:T(128)S(1)}`, `s32[3]{0:T(128)S(1)}` → `out` (13) |

### 4.3 `prefill_32k` (`vocab_parallel_embedding_L500_split7_fwd(16067886108851865698)`, Chunk #2 `T=8192`)

| Trace Name / Family | HLO Op | In-Trace Source (`file:line`) | Per-Call (`µs`, Chunk #2) | Fusion & Fused Ops | Verbatim Call Shapes (`operands` → `outputs`) |
| :--- | :--- | :--- | ---: | :--- | :--- |
| `multiply_convert_fusion.20` (364× FP8 GEMMs) | `fusion` (`kOutput`) | `/sgl-workspace/sglang/sglang_tpu/fp8_linear.py:411` | `280.98` (`1,026.7` gate_up, `556.0` down) | `multiply_convert_fusion` (`kOutput` `convolution fusion`) | N/A (`1,041.46 TFLOP/s` aggregate across 364 ops) |
| `RPAm-p512-b1-q768-k512.16` (13× Full, active) | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/attention/pallas/batched_rpa/kernel.py:1112` | **`4,146.01`** (`3,581.5` Ch1+2 avg) | Unfused (`fusion: null`, `fused_with: []`) | `in` (19): **`s32[65]{0:T(128)}`**, **`s32[64]{0:T(128)}`**, **`s32[65600]{0:T(1024)}`**, 5×`s32[77440]{0:T(1024)}`, `s32[154880]{0:T(1024)}`, `s32[232320]{0:T(1024)}`, `s32[774400]{0:T(1024)}`, 4×`s32[77440]{0:T(1024)}`, `s32[1]{0:T(128)}`, `bf16[1,8192,8,2,128]{4,3,2,1,0:T(2,128)(2,1)}`, `f8e4m3fn[2,32,4,8192]{3,2,1,0:T(4,128)(4,1)}`, `f8e4m3fn[12239,2,32,4,512]{4,3,2,1,0:T(4,128)(4,1)}` → `out` (2): `bf16[1,8192,8,2,128]{4,3,2,1,0:T(2,128)(2,1)}`, `f8e4m3fn[12239,2,32,4,512]{4,3,2,1,0:T(4,128)(4,1)}` |
| `distributed_all_reduce.671` (106×) | `all-reduce` | `/usr/local/lib/python3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | `255.22` | Unfused (`fusion: null`, `fused_with: []`; sync TP=2) | N/A (`bf16[8192,6656]{1,0:T(8,128)(2,1)}`) |
| `RPAm-p512-b1-q768-k512-sw2048.60` (39× SWA, active) | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/attention/pallas/batched_rpa/kernel.py:1112` | **`547.78`** | Unfused (`fusion: null`, `fused_with: []`) | Same as Full `RPAm`, with SWA KV `f8e4m3fn[9785,2,32,4,512]{4,3,2,1,0:T(4,128)(4,1)}` |
| `abs_reduce_fusion` + `divide_convert_fusion` (572× ActQuant) | `fusion` (`kLoop`) | `/sgl-workspace/sglang/sglang_tpu/fp8_linear.py:338,346` | `48.03` avg | `abs_reduce_fusion` / `divide_convert_fusion` (`kLoop`) | N/A (`27.472 ms` total in Chunk #2) |
| `RPAd-p512-b8-q1-k2560-sw2048` / `RPAd-p512-b8-q1-k2560` (52× idle) | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/attention/pallas/batched_rpa/kernel.py:1112` | `6.87` / `7.03` | Unfused (`fusion: null`, `fused_with: []`) | `in` (19): `s32[65]{0:T(128)}`, `s32[64]{0:T(128)}`, `s32[65600]{0:T(1024)}`, sched `s32[2048..245760]{0:T(1024)}`, `s32[1]{0:T(128)}`, `bf16[1,8192,8,2,128]{4,3,2,1,0:T(2,128)(2,1)}`, `f8e4m3fn[2,32,4,8192]{3,2,1,0:T(4,128)(4,1)}`, `f8e4m3fn[{9785,12239},2,32,4,512]{4,3,2,1,0:T(4,128)(4,1)}` → `out` (2) |
| `rpa_metadata_schedule.6` / `.7` (4×) | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/attention/pallas/batched_rpa/schedule.py:1000` | `16.93` avg (`53.62` / `3.11`) | Unfused (`fusion: null`, `fused_with: []`) | `in` (3): `s32[65]{0:T(128)S(1)}`, `s32[64]{0:T(128)S(1)}`, `s32[3]{0:T(128)S(1)}` → `out` (13) |

---

## 5. Ranked Optimization Levers [Measured Shares + Inferred Actions]

| Phase | Rank | Kind | Cost Summary | Share (`%` of step) | Source Tool | `pct_of_roofline` | Next Step |
| :--- | :---: | :--- | :--- | ---: | :--- | ---: | :--- |
| **`decode_bs1`** | 1 | `kernel-block` | Weight-bound XLA FP8 dense GEMMs (`4.245 ms`, `364` ops) + FP8 online ActQuant (`0.150 ms`) — now clean at `80.5–81.7%` HBM roofline after `SMALL_M=0` | **`55.86%`** (`4.394 ms` of `7.867 ms` fwd) | `query_events_db`, `get_roofline_model` | `81.1` | Amortize weight reads via **DFlash-2 speculative decoding** (`SMALL_M=0` is mandatory since `T=16` verify hits `M≤16`!) and fuse RMSNorm + FP8 ActQuant |
| **`decode_bs1`** | 2 | `kernel-block` | Dead `RPAm` mixed-mode attention (`39× 16.56 µs` SWA + `13× 15.05 µs` Full = `0.841 ms`) executed on pure decode (`0` prefill tokens) | **`10.70%`** (`0.841 ms`) | `query_events_db` | — | Bypass `RPAm` when `num_prefill_tokens == 0` in `batched_rpa/wrapper.py` → reclaims **`-0.841 ms/step`** (`7.93 → ~7.09 ms` TPOT!) |
| **`decode_bs1`** | 3 | `exposed-collective` | `105×` sync blocking TP=2 `distributed_all_reduce` (`0.569 ms`; Attn `6.75 µs`, MLP `4.25 µs`) + `1×` LM AR (`0.0045 ms`), `+0.255 ms` slower than Opt 1 | **`7.28%`** (`0.573 ms`) | `query_events_db`, `analyze_async_overlap` | — | Bisect which non-SC `LIBTPU_INIT_ARGS` flag gave Opt 1 its `2.99 µs` AR latency (e.g., LHS `rerun=10` / collective fusion) → up to **`-0.25 ms/step`** |
| **`decode_bs1`** | 4 | `kernel-block` | Active `RPAd` (`39× 9.68 µs` SWA + `13× 7.57 µs` Full = `0.476 ms`) + `RMSNorm` (`0.472 ms`) + LM Head (`0.471 ms`, `78.3%` HBM roofline) | **`6.05%`** (`0.476 ms` `RPAd`) | `query_events_db` | — | Investigate L23 `RPAd.56` (`15.60 µs`) outlier & fuse RMSNorm + FP8 ActQuant |
| **`decode_bs64`*** | 1 | `kernel-block` | Weight-bound XLA FP8 dense GEMMs (`4.174 ms`, `85.9–86.2%` HBM roofline on gate_up) + unfused ActQuant (`0.295 ms`) | **`55.32%`** (`4.470 ms` of `8.079 ms` fwd) | `query_events_db`, `get_roofline_model` | `86.0` | Fuse RMSNorm (`0.296 ms`) + FP8 ActQuant (`0.295 ms`); amortize weights via batching (`bs=64`) or DFlash-2 |
| **`decode_bs64`*** | 2 | `kernel-block` | Active `RPAd` (`1.097 ms`: `21.74`/`19.20 µs/L`) + Dead `RPAm` (`0.460 ms`: `5.83`/`17.92 µs/L`) at `bs=25 → bucket 32` | **`19.28%`** (`1.558 ms`; **`5.70%` dead `RPAm`**) | `query_events_db` | — | Gate dead `RPAm` on decode-only steps (**`-0.460 ms/step`**); capture true `bs=64` (`c≥256`/host) to measure live `bs=64` `RPAd` |
| **`decode_bs64`*** | 3 | `exposed-collective` | `105×` sync TP=2 `distributed_all_reduce` + LM AR (`0.625 ms`, `0%` overlap) + `copy.312` logits layout copy (`0.048 ms`, `1.26%` VMEM Write roofline) | **`8.35%`** (`0.675 ms`) | `query_events_db`, `get_roofline_model` | — | Perform vocab-parallel greedy argmax before TP=2 logits AR to remove `copy.312` (`48 µs`) + LM AR (`30 µs`) |
| **`decode_bs64`*** | 4 | `recompilation-padding` | `bs=25` live sequences padded into compiled `bs=32` bucket (`21.9%` padded slots) | **`21.9%`** *(slot pad, inferred)* | `query_events_db` | — | Re-capture `decode_bs64` with `c≥256` per 4-DP host (`c≥512` cluster-wide) and verify `step[DECODE bs=64]` |
| **`prefill_32k`** | 1 | `kernel-block` | Compute-bound FP8 dense GEMMs (`102.28 ms`, `1,041.5 TFLOP/s`) + unfused `FP8 ActQuant` (`27.47 ms`) & `RMSNorm` (`25.71 ms`) | **`57.47%`** (`155.46 ms` of `270.48 ms`; **`19.66%` unfused Norm+ActQuant!**) | `query_events_db` | — | **Fuse `RMSNorm + FP8 Online ActQuant`** (`53.18 ms`, `19.66%` of 8K chunk) — #1 unexploited prefill lever |
| **`prefill_32k`** | 2 | `kernel-block` | Active `RPAm` Full NoPE (`53.90 ms`, `4,146 µs/L`) + SWA (`21.36 ms`, `548 µs/L`) | **`27.83%`** (`75.26 ms`) | `query_events_db` | — | Keep `--page-size 512` + `exp2_softmax=1` + `skip_full_tile_mask=1` (`-17.4%` Full / `-7.0%` SWA vs. Run 7) |
| **`prefill_32k`** | 3 | `exposed-collective` | `106×` synchronous blocking TP=2 `distributed_all_reduce` (`27.05 ms`, `255.2 µs/call`, `0%` async overlap, `0%` SC offload) | **`10.00%`** (`27.05 ms`) | `query_events_db`, `analyze_async_overlap` | — | Evaluate SparseCore AR offload with high min-bytes threshold (for `109 MB` prefill ARs) or SPMD RS/AG overlap |

---

## 6. Cross-Run Summary & Saved Raw Tool Outputs

- **Opt 2 Serving Benchmark Verdict (vs. Opt 1 & Run 7):** Turning `SMALL_M=0` + keeping `page_size=512`, `exp2_softmax=1`, `skip_full_tile_mask=1`, and `dvfs_p_state=7` makes **Run 9 Opt 2 the clear autoregressive champion** across `c=1..256` and `128..512K` context: `isl1k_osl512_c1` TPOT `8.08 (R7) → 8.82 (Opt 1) → 7.93 ms (Opt 2)`, `isl32k_osl1k_c1` TTFT `1,129.6 → 1,097.8 → 1,084.1 ms` & TPOT `8.14 → 8.88 → 7.99 ms`, `isl512k_osl256_c1` TTFT `51,812 → 44,451 → 44,768 ms` & TPOT `8.73 → 9.45 → 8.55 ms`, `isl1k_osl512_c512` TPOT `80.32 (cliff) → 17.47 → 18.66 ms` (`3.59×` vs. R7), `needle_32k_to_500k = 100%`.
- **Measured With:** `xprof 2.24.4` (`xprof_cli`).

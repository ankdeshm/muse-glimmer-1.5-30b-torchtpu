# XProf Diagnostic Report: `meta-models/Muse-Glimmer-1.5-30B` Run 5 Patched DFlash2 Speculative Decoding (`K=15`, Online FP8 Target, `8×TP=2`, `bkv=1024`) vs. Run 3 Online FP8 Baseline on Cloud TPU `v7x-8`

**Profiler:** `xprof 2.24.4` (offline read, `captured=false`, zero TPU jobs launched)  
**Target Workload:** `meta-models/Muse-Glimmer-1.5-30B` (`--language-model-only`, 52 dense GQA-16:1 layers = 39 SWA `window=2048` + 13 Full NoPE, `D=6656`, `D_ff=19968`, `32 Q / 2 KV heads`, `head_dim=128`, `vocab=202048`, `o_gate` `+1.418B` params)  
**Draft Model (Run 5):** `meta-models/Muse-Glimmer-1.5-30B-assistant` (5-layer DFlash2 block-parallel drafter, `D=6656`, `D_ff=19968`, `32 Q / 8 KV heads` [`16 Q / 4 KV` per TC], `head_dim=128`, `sw_2048`, shared `embed_tokens` + shared `lm_head`, 5-layer target feature fusion `fc: 33280→6656`, context KV proj `6656→5120`, TPU-patched `DFlashGroupedConv` + `CandidateSelector`)  
**Run 5 Deployment (`launch_vllm_dflash2_4x_tp2_per_pod.sh` + `patch_dflash2_tpu.py`):** `vllm-torchtpu v0.34.0` overlay, `8×TP=2` (`4` independent 1-chip TP=2 replicas/host × `2` hosts on `tpu7x-8`, `16` TCs), `QUANTIZE_ON_LOAD_PREFIXES="self_attn,mlp"`, `VLLM_TPU_RPA_DECODE_MAX_BKV=1024`, `--kv-cache-dtype fp8`, `--max-model-len 131072`, `--max-num-batched-tokens 8192`, `--max-num-seqs 64`, `--gpu-memory-utilization 0.80`, `--enable-prefix-caching`, `LIBTPU_INIT_ARGS="--xla_tpu_dvfs_p_state=7"`, `--speculative-config '{"method":"dflash","num_speculative_tokens":15,"draft_sample_method":"greedy","enable_adaptive_verification":false}'`  
**Comparison Baseline (Run 3):** Online FP8 + `bkv=1024` autoregressive serving (`--max-model-len 524288`, `--gpu-memory-utilization 0.85`; prior report `muse_glimmer_vllm_fp8_8x_tp2_bkv1024_xprof.md`, verified directly via `xprof 2.24.4`).

> **Measured vs. Inferred / Modelled Discipline:** Every op duration, step period, barrier stall, tensor shape, HBM allocation, and hardware counter below is **measured directly** from the Run 5 and Run 3 `.xplane.pb` traces via `xprof 2.24.4` (and benchmark JSONs under `results/v7x-8/`). Root-cause explanations, concurrency scaling projections, and optimization headroom estimates are explicitly marked **inferred** or **modelled**.

---

## 1. Executive Summary & Headline Findings

1. **Exact Per-Step Device Anatomy of Patched DFlash2 (`K=15`, `15` XLA Modules/Step) [Measured]:**
   - **Uncontended `c=1` (`T=16`, `B=1`, `decode_c1_natural` `st=8` & `decode_c8_natural` `st=66`):** **`8.101–8.105 ms/step`** total wall time = **`5.244–5.251 ms` (`64.8%`)** Target 52L FP8 verify forward + **`0.487 ms` (`6.0%`)** Target BF16 LM Head + **`0.081 ms` (`1.0%`)** Spec Bonus & Rejection Sampler + **`0.246 ms` (`3.0%`)** DFlash Context Feature Fusion & Draft KV Update + **`1.897–1.900 ms` (`23.4%`)** 5L DFlash2 Drafter + **`0.064 ms` (`0.8%`)** 9 metadata/layout helpers + **`0.080 ms` (`1.0%`)** inter-module PJRT dispatch gaps.
   - **Steady-State `c=8/replica` (`T=128`, `B=8`, `decode_c8_natural` `st=3..31`, `n=29`):** **`11.947 ms/step`** total wall time = **`7.771 ms` (`65.1%`)** Target 52L FP8 verify forward + **`0.724 ms` (`6.1%`)** Target BF16 LM Head + **`0.458 ms` (`3.8%`)** Spec Bonus (`358.6 µs`) & Rejection Sampler (`99.8 µs`) + **`0.385 ms` (`3.2%`)** DFlash Context Fusion & Draft KV Update + **`2.470 ms` (`20.7%`)** 5L DFlash2 Drafter + **`0.055 ms` (`0.5%`)** 9 metadata/layout helpers + **`0.082 ms` (`0.7%`)** PJRT gaps (**`0.000 ms` barrier stalls, `98.2%` duty cycle**).
   - **Target 52L verify takes only `+1.93 ms` over Run 3's `6.17 ms` `c=1` step (`8.105 ms` total) while producing `3.242` tokens/step**, slashing `c=1` TPOT **`2.44×` (`6.15 → 2.52 ms/tok`, `162.6 → 397.1 tok/s/user`)** because verifying `16` tokens rides inside the exact same HBM-bound `T=16` weight-read floor (`5.25 ms` Target fwd, actually **`-0.39 ms` faster** than Run 3's `5.64 ms` `T=16` due to short natural context and `RPAm` vs `RPAd` at `p_128`).

2. **Four Major Hardware Bottlenecks Caught Red-Handed Inside DFlash2 [Measured + Inferred]:**
   - **Smoking Gun #1 — 100% of the 5-Layer DFlash2 Drafter + `fc` + Context KV Proj Runs in Unquantized BF16:** `QUANTIZE_ON_LOAD_PREFIXES="self_attn,mlp"` quantized all 52 Target layers to native FP8 (`W8A8`), but **did not quantize the DFlash2 assistant model**. Hardware counters prove **`MXU BF16` jumped `7.3×` in share** vs. Run 3 (`decode_c8_natural`: **`8.08%` BF16 = `46.3%` of all MXU cycles** vs. `1.11%` = `6.4%` in Run 3 `decode_c64`). Unquantized BF16 draft linears (5L MLP Gate+Up `486–588 µs` [`2.23×` slower/layer than Target FP8], 5L MLP Down `264–284 µs` [`2.38×` slower/layer], 5L QKV `90 µs`, 5L `o_proj` `62–72 µs` [`7.3×` slower/layer than Target VMEM-prefetched FP8 `o_proj`], 10× `DFlashGroupedConv` `1664×6656` proj `55–58 µs`, `fc` `6656×33280` `154–180 µs`, context KV `5120×6656` `26–30 µs`) burn **`1,141 µs` (`14.1%` of `c=1`)** and **`1,298 µs` (`10.9%` of `c=8`)** per step — plus **`4,317 µs`** on 8K prefill and **`+3.05 GiB/TC`** HBM.
   - **Smoking Gun #2 — `7.48×` XLA Layout Cliff in `CandidateSelector` `topk.3` (`54.5 µs → 407.4 µs` starting at `B=2`!):** At `B=1` (`bf16[15,101024]`), XLA gives `topk.3` (`logits_processor.py:53`, `custom_call_target="TopK"`) vocab-minor layout **`{1,0:T(8,128)(2,1)S(1)}`** (`6.23 MiB` VMEM, **`54.5 µs`**). At **`B=2, 4, 8`** (`bf16[30/60/120, 101024]`), XLA flips the layout to **batch-minor `{0,1:T(8,128)(2,1)S(1)}`** — padding `30`, `60`, and `120` rows identically to `128` lanes (`30.87 MiB` VMEM, **`407.4 µs`** for ALL three buckets!). This single op consumes **`16.7%` of the `c=8` drafter (`18.0%` at `B=2`)** and scales as `⌈15B/128⌉ × 407 µs` (**`~1.63 ms/step`** at `c=32/rep` = `c=256` fleet).
   - **Smoking Gun #3 — Full-Vocab `bf16[128, 202048]` (`51.7 MB`) Materialization & 4-Way Shuffle for Greedy Verification (`690 µs` Post-GEMM Tax at `c=8`, `~2.4 ms` at `c=32/rep`):** Beyond the `479 µs` Target LM Head GEMM, `compute_logits_mul` spends **`231 µs`** on AllGather + `reshape.9` + `sparse-core-data-format-call` + softcap, `spec_bonus_and_target_logits_index_select` spends **`359 µs`** slicing/gathering/re-concatenating `51.7 MB` logits across 4 chunks, and `rejection_sampler` spends **`100 µs`** running `iota_reduce_fusion` greedy `argmax` (`84.8 µs`) over `[128, 202048]` — despite `temperature=0` only needing local vocab-parallel `argmax` (`512 B` vs `51.7 MB`). Meanwhile the `1.25 GiB/TC` BF16 `lm_head` is read **twice** per step (`952 µs` at `c=1`, `958 µs` GEMM at `c=8`).
   - **Smoking Gun #4 — Dead-Output 5-Layer `RPAm` Attention Inside `DFlash Context+KV Update` (`5.730 ms = 49.5%` of 8K Prefill Overhead!):** HLO graph inspection (`hlo_nb_dflash_ctx_rpam.json`) proves that `tt_jit_pallas_L1350C0` (`15606874509539611567`) runs **5 full `8K` causal FlashAttention kernels** (`RPAm-p_128-bq_512_256-bkv_2048_512-sw_2048`, `1.146 ms × 5 = 5.730 ms`) whose attention output (`get-tuple-element index=0`) has **zero consumers** — it computes `Q@K^T@V` solely as a side effect to scatter `K, V` into the draft KV cache (`index=1`)! Combined with running `Target LM Head + 5L Drafter` (`2.41 ms`) on intermediate non-final chunks, this reconciles `100%` of the `+10.2 ms` `8K` TTFT delta (`279.4 → 289.6 ms`) and `+54.2 ms` `32K` TTFT delta (`1,241.5 → 1,295.7 ms`: `4 × 13.53 ms = 54.12 ms`, **`0.08 ms` error**).

3. **Exact Reconciliation of Every Natural-Text & Synthetic Benchmark Point + `decode_c1_natural` `84.5%` Duty Cycle Root Cause [Measured + Inferred]:**
   - **`c=1` (`2.52 ms/tok`, `397.1 tok/s/user`, `3.242 tok/step` → `8.170 ms/step`):** Uncontended TPU device step = **`8.105 ms`** (`2.500 ms/tok`, **`0.02 ms/tok` / `0.8%` match**; also matches synthetic `isl128_osl128_c1` `itl_mean = 8.07 ms` to `0.03 ms` and `isl8k_osl1k_c1` `itl_mean = 8.51 ms` vs `prefill_8k` decode `8.560 ms` to `0.05 ms`).
   - **Why `decode_c1_natural` itself read `84.5%` duty cycle & `9.454 ms/step` mean (`41.96 ms` `TPU:0` + `34.83 ms` `TPU:1` `barrier-cores`):** Profiling captured `474K` (`rank0`) + `360K` (`rank1`) Python host tracer events, inflating per-step Python CPU dispatch (`execute_model` `5.07 ms` + `sample_tokens` `4.03 ms` = `~9.1–9.5 ms/step`) **above** the `8.10 ms` `c=1` device step! Steps `0..33` show `rank1` lagging `rank0` by `0.33–1.72 ms` (`TPU:0` stalls inside `barrier-cores` for exactly `-skew0-1`); at step `34..56` the skew flips and `rank0` lags `rank1` by `1.27–2.04 ms` (`TPU:1` stalls in `barrier-cores` while `TPU:0` sits idle in the inter-module gap). At `c=8/rep` (`11.95 ms > 9.1 ms`), host dispatch stays completely hidden (`0.000 ms` barriers, `98.2%` duty). *Crucial warning (Inferred):* even unprofiled (`~5–6 ms` host CPU for 15 module dispatches), optimizing `c=1` device time from `8.1 ms → ~6.0 ms` will hit the Python host-dispatch wall unless the 15 per-step XLA modules are fused!
   - **`c=16` fleet (`c=2/rep`, `2.55 ms/tok`, `391.8 tok/s/user`, `3.458 tok/step` → `8.818 ms/step`):** Matches `decode_c8_natural` `T=32` (`B=2`) bucket = **`8.746 ms/step`** (`2.529 ms/tok`, **`0.021 ms/tok` / `0.8%` match**)!
   - **`c=64` fleet (`c=8/rep`, `4.45 ms/tok`, `224.7 tok/s/user`, `3.145 tok/step` → `13.995 ms/step`):** Steady-state `T=128` (`B=8`) decode = **`11.947 ms/step`** (`3.799 ms/tok` pure decode floor). The `+2.05 ms/step` (`+17.1%`) benchmark delta comes from: (a) Wave 1/2 prompt prefill interleaving (`128` reqs at `c=64`, `ttft_p50 = 324.8 ms` vs `27.6 ms` at `c=16`; a measured `T=512` mixed prefill step at `st=2` takes **`19.116 ms`**, `+7.17 ms`), (b) `prefix_router` least-inflight bursts placing `9+` reqs on a replica (jumping `T=128 → T=256` bucket), and (c) KV length growth + SSE streaming overhead across 64 streams.

---

## 2. Traces Read, Device Coverage & Profiler Visibility Limits

### 2.1 Traces Analyzed (`xprof 2.24.4`, Offline Read)

| Trace Label | Path Read | Files & Sizes | Observed Load in Trace (`events_db`) | Read Wall Time | `TPU:0` Span |
| :--- | :--- | :--- | :--- | ---: | ---: |
| `Run5 DFlash2 K=15 decode_c1_natural` | `.../vllm_fp8_dflash2_k15_8x_tp2_bkv1024/decode_c1_natural` | `rank0` (`136 MB`, TPU:0+1+host), `rank1` (`6.9 MB`, host-only) | `57` `T=16` (`B=1`) verify+draft steps + `1` `T=64` initial step (natural text) | `30.3 s` | `548.91 ms` |
| `Run5 DFlash2 K=15 decode_c8_natural` | `.../vllm_fp8_dflash2_k15_8x_tp2_bkv1024/decode_c8_natural` | `rank0` (`283 MB`, TPU:0+1+SC+host), `rank1` (`11 MB`, host-only) | `68` steps draining `B=8→1`: `1` `T=512` pf + `42` `T=128` (`B=8..5`) + `12` `T=64` (`B=4..3`) + `10` `T=32` (`B=2`) + `3` `T=16` (`B=1`) | `69.7 s` | `754.61 ms` |
| `Run5 DFlash2 K=15 prefill_8k` | `.../vllm_fp8_dflash2_k15_8x_tp2_bkv1024/prefill_8k` | `rank0` (`144 MB`, TPU:0+1+SC+host), `rank1` (`2.4 MB`, host-only) | `1` `T=8192` Chunk 0 (`250.0 ms`) + `1` `T=1024` Chunk 1 (`30.8 ms`) + `5` `T=16` `8K c=1` decode steps | `39.4 s` | `343.29 ms` |
| `Run3 Online FP8 bkv1024 baseline` | `.../vllm_fp8_8x_tp2_bkv1024/{decode_c1,decode_c64,prefill_32k}` | 3 phased subdirs (`299 / 398 / 227 MB`, `rank0` TPU:0+1+SC+host) | `decode_c1` (`278×T=16`), `decode_c64` (`259×T=64`, `4×T=8192`), `prefill_32k` (`40×T=8192`, `68×T=16` @ `32K`) | `33.2 s` *(re-verified)* | `1,794 / 3,661 / 12,478 ms` |

### 2.2 Device & Engine Coverage (`events_db_info`, `analyze_async_overlap`)

| Trace | Devices Traced | `TPU:0` XLA Op Count (`self_ms`) | `TPU:1` XLA Op Count (`self_ms`) | `rank1` File Contents | SparseCore (`TPU:0 SC0`) | Slice Coverage Note |
| :--- | :--- | ---: | ---: | :--- | :--- | :--- |
| `Run5 decode_c1_natural` | `TPU:0`, `TPU:1`, `cpu:0` (r0+r1) | **`336,022`** (`461.58 ms`) | **`336,022`** (`461.58 ms`) | Host-only (`cpu:0`, `360,320` events, 0 TPU planes) | `0.00 ms` (`0` ops) | `2/16` slice TCs (`100%` of TP=2 replica 0; replicas 1–7 untraced). Exact 1:1 op symmetry across TPU:0/1. |
| `Run5 decode_c8_natural` | `TPU:0`, `TPU:1`, `TPU:0/1 SC0/1`, `cpu:0` | **`425,870`** (`737.64 ms`) | **`425,870`** (`737.67 ms`) | Host-only (`cpu:0`, `630,111` events, 0 TPU planes) | `5.74 ms` (`514` ops, `99.94%` concurrent w/ TC) | `2/16` slice TCs (`100%` of replica 0). SC offloads `T=128` LM Head data-format & `T=512` AllReduce. |
| `Run5 prefill_8k` | `TPU:0`, `TPU:1`, `TPU:0/1 SC0/1`, `cpu:0` | **`42,477`** (`340.22 ms`) | **`42,477`** (`340.21 ms`) | Host-only (`cpu:0`, `150,409` events, 0 TPU planes) | `33.18 ms` (`207` ops, `99.992%` concurrent w/ TC) | `2/16` slice TCs (`100%` of replica 0). SC offloads `T=8192` AllReduce & `fc` data-format. |
| `Run3 baseline (3 phases)` | `TPU:0`, `TPU:1`, `TPU:0/1 SC0/1`, `cpu:0` | `1,172,604` / `1,104,309` / `518,055` | `1,172,604` / `1,104,309` / `518,055` | N/A (single `rank0` file/phase) | `0` / `129.9` / `1,299.1 ms` | `2/16` slice TCs (`100%` of replica 0; replicas 1–7 independent DP). |

### 2.3 What the Profiler Cost Model Cannot See [Measured Status]

1. **LLO Static Analysis Absent (`status: UNAVAILABLE`, `reason: LLO_DATA_ABSENT`):** Run 5 launched with `LIBTPU_INIT_ARGS="--xla_tpu_dvfs_p_state=7"` (without `--xla_xprof_register_llo_debug_info=true`), so `get_llo_analysis` returns `UNAVAILABLE / LLO_DATA_ABSENT` on all traces. All Pallas `RPAd`/`RPAm`/`RPAp` custom calls and XLA `TopK` custom calls are timed accurately on the device timeline and captured in hardware performance counters (`get_utilization_viewer`), and reported as opaque kernel blocks.
2. **Opaque Custom-Call Lower Bounds (`flops_provenance = "opaque_custom_call"`):** XLA attributes 0 FLOPs and 0 bytes to Pallas RPA custom calls (`custom_call_share_pct` = `10.8%` in `decode_c8_natural`, `18.34%` in `prefill_8k`). All `get_kpi_metrics` / `get_roofline_model` `roofline_utilization`, `compute_efficiency_percent`, and `hbm_bw_utilization_percent` figures are **strict lower bounds**.
3. **Unreduced MXU Counter Field & `TPU:1` Drafter HLO Symbol Quirk:** `get_kpi_metrics` reports `mxu_utilization_percent: null` (counters unreduced in overview table), whereas `get_utilization_viewer` on `rank0` cleanly reports full TPU v7x hardware counters (`MXU0/1`, `MXU E4M3+E5M2`, `MXU BF16`, `Vector ALUs`, `HBM Rd+Wr`, `ICI`). Also, `get_top_hlo_ops` on `rank0` attributes `TPU:1`'s `dflash2` drafter time (`101.2 ms` in `decode_c8_natural`) under `IDLE` because `TPU:1`'s compiled drafter HLO symbol was not merged into rank0's HLO proto table; `events_db` proves `TPU:1` executes the exact same `48,140` / `63,246` / `5,810` drafter ops (`108.89 / 161.09 / 13.37 ms`) symmetrically with `TPU:0`.
4. **Offline Read (`source_file` Omitted & `sol_analyzer` Omitted):** No TPU jobs were launched, so `introspect_kernel.py` was not run against a live image and `source_file` is omitted from JSON `hot_ops`/`levers` (in-image paths from trace metadata are reported verbatim in `source` and prose). Because the request did not supply `sol_context` and DFlash2 speculative multi-token verify + 5L drafter is outside single-model autoregressive `sol_analyzer`, `sol_gaps` is omitted (Run 3's prior `sol_e2e_gaps.json` is referenced for baseline context only).

---

## 3. Exact 100%-Accounting Per-Step Device Time Split (`decode_c1_natural` & `decode_c8_natural`)

### 3.1 Full Module-by-Module Step Split Across All Concurrency Buckets (`TPU:0`, `events_db`)

Every DFlash2 decode step executes **`15` separate XLA modules** in strict sequence. Measured p50 per-step breakdown across every bucket observed in `decode_c1_natural`, `decode_c8_natural`, and `prefill_8k`:

| Pipeline Stage / XLA Module(s) | `c=1` Uncontended (`T=16`, `B=1`, `st=8`) | `c=1` All 56 Steps (w/ Capture Skew) | `c=2` (`T=32`, `B=2`, `c8 st=56..65`) | `c=4` (`T=64`, `B=4`, `c8 st=45..51`) | **`c=8` Steady (`T=128`, `B=8`, `c8 st=3..31`)** | `8K c=1` (`T=16`, `pf8k st=2..5`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **1. Target 52L FP8 Verify Fwd** (`ir_ops_L70C0`) | **`5,250.5 µs`** (`64.8%`) | `5,948.8 µs` mean *(incl. `740 µs` b0)* | `5,367.9 µs` (`61.4%`) | `6,462.4 µs` (`63.9%`) | **`7,771.3 µs`** (`65.1%`) | `5,638.4 µs` (`65.9%`) |
| **2. Target BF16 LM Head** (`compute_logits_mul`) | **`487.6 µs`** (`6.0%`) | `486.6 µs` (`5.2%`) | `568.8 µs` (`6.5%`) | `599.4 µs` (`5.9%`) | **`724.3 µs`** (`6.1%`) | `486.6 µs` (`5.7%`) |
| **3. Spec Bonus & Target Logits** (`tpu_runner:10914`) | `61.2 µs` (`0.8%`) | `61.5 µs` (`0.7%`) | `89.2 µs` (`1.0%`) | `144.6 µs` (`1.4%`) | **`358.6 µs`** (`3.0%`) | `61.3 µs` (`0.7%`) |
| **4. Rejection Sampler** (`rejection_sampler.py`) | `19.8 µs` (`0.2%`) | `19.9 µs` (`0.2%`) | `32.6 µs` (`0.4%`) | `64.9 µs` (`0.6%`) | **`99.8 µs`** (`0.8%`) | `20.0 µs` (`0.2%`) |
| **5. DFlash Context Fusion + Draft KV Update** (`pallas_L1350C0`) | **`245.8 µs`** (`3.0%`) | `246.3 µs` (`2.6%`) | `270.8 µs` (`3.1%`) | `328.5 µs` (`3.3%`) | **`385.1 µs`** (`3.2%`) | `279.4 µs` (`3.3%`) |
| **6. DFlash Block Layout** (`dflash_L1323C0`) | `18.1 µs` (`0.2%`) | `18.4 µs` (`0.2%`) | `11.5 µs` (`0.1%`) | `10.0 µs` (`0.1%`) | `10.2 µs` (`0.1%`) | `18.5 µs` (`0.2%`) |
| **7. 5L DFlash2 Drafter** (`dflash2_L62C0_selector_walk`) | **`1,896.5 µs`** (`23.4%`) | `1,924.2 µs` (`20.4%`) | **`2,278.6 µs`** (`26.1%`) | **`2,371.1 µs`** (`23.5%`) | **`2,469.5 µs`** (`20.7%`) | `1,930.9 µs` (`22.6%`) |
| **8. Metadata & Async Helpers** (`8` tiny modules) | `45.5 µs` (`0.6%`) | `45.5 µs` (`0.5%`) | `45.8 µs` (`0.5%`) | `45.5 µs` (`0.5%`) | `44.5 µs` (`0.4%`) | `45.4 µs` (`0.5%`) |
| **9. Inter-Module PJRT / Host Idle Gap** | `80.3 µs` (`1.0%`) | **`703.1 µs`** mean (`7.4%`) | `80.6 µs` (`0.9%`) | `84.2 µs` (`0.8%`) | `82.2 µs` (`0.7%`) | `79.7 µs` (`0.9%`) |
| **TOTAL WALL STEP TIME** | **`8.105 ms`** (`100%`) | **`9.454 ms`** mean (`9.519` p50) | **`8.747 ms`** (`100%`) | **`10.113 ms`** (`100%`) | **`11.947 ms`** (`100%`) | **`8.560 ms`** (`100%`) |
| *High-Level 3-Way Split (Target / Draft+Ctx / Rej+Meta+Gap)* | **`70.8% / 26.7% / 2.5%`** | `68.1% / 23.2% / 8.8%` | `67.9% / 29.3% / 2.8%` | `69.8% / 26.8% / 3.4%` | **`71.1% / 24.0% / 4.9%`** | `71.6% / 26.0% / 2.4%` |

*Note on `B=5..8` scaling inside `T=128`:* Within the same compiled `T=128` bucket, draining from `B=8` (`st=3..31`, `11.947 ms`) → `B=7` (`st=32..34`, `11.852 ms`) → `B=5` (`st=35..44`, `11.635 ms`) trims Target `RPAm` by **`~96 µs` per dropped active sequence** across 52 layers while Drafter (`2,469.6 µs`) and LM Head (`724.6 µs`) stay completely flat.

---

### 3.2 Inside the Target 52L Verify Forward Pass (`ir_ops_L70C0`, `TPU:0`, `events_db`)

| Target 52L Component | `decode_c1` (`T=16`, `B=1`) | `decode_c8` (`T=32`, `B=2`) | `decode_c8` (`T=64`, `B=4`) | **`decode_c8` (`T=128`, `B=8`)** | `prefill_8k` Dec (`T=16`, `8K`) | vs. Run 3 `decode_c1` (`T=16`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **MLP Gate+Up FP8 (`52L`, `6656×19968`)** | `2,260.1 µs` (`43.5%`) | `2,151.1 µs` (`40.3%`) | `2,398.2 µs` (`37.5%`) | **`2,273.0 µs`** (`29.7%`) | `2,255.7 µs` (`40.2%`) | `2,278 µs` — identical HBM floor (`~3,040 GB/s`) |
| **MLP Down FP8 (`52L`, `9984×6656`)** | `1,153.6 µs` (`22.2%`) | `1,158.4 µs` (`21.7%`) | `1,239.8 µs` (`19.4%`) | **`1,316.6 µs`** (`17.2%`) | `1,153.8 µs` (`20.6%`) | `1,152 µs` — flat up to `T=32`, `+14%` at `T=128` |
| **TP=2 D2D AllReduce (`105` calls)** | `442.2 µs` (`8.5%`) | `464.7 µs` (`8.7%`) | `587.1 µs` (`9.2%`) | **`764.9 µs`** (`10.0%`) | `445.4 µs` (`7.9%`) | `429 µs` (`c=1`), `590 µs` (`T=64`) |
| **Attn `o_gate` FP8 (`52L`, `6656×2048`)** | `385.4 µs` (`7.4%`) | `388.8 µs` (`7.3%`) | `369.7 µs` (`5.8%`) | `390.3 µs` (`5.1%`) | `384.7 µs` (`6.9%`) | `365 µs` (unprefetched HBM) |
| **Attn QKV + `o_proj` FP8 (`52L`, VMEM-prefetched)** | `116.1 + 87.6 = 203.7 µs` | `108.6 + 87.3 = 195.9 µs` | `108.0 + 90.7 = 198.7 µs` | `288.8 + 120.1 = 408.9 µs` | `116.1 + 87.4 = 203.5 µs` | `o_proj` stays VMEM-prefetched (`1.68 µs/L`)! |
| **Online FP8 ActQuant (`util.py:316/323/326`)** | `113.3 µs` (`2.2%`) | `156.0 µs` (`2.9%`) | `273.0 µs` (`4.3%`) | **`593.3 µs`** (`7.7%`) | `113.2 µs` (`2.0%`) | Scales linearly w/ `T` (`+480 µs` from `T=16→128`) |
| **Active `RPAm` (`39 SWA + 13 Full`, `p_128`)** | `174.4 + 57.3 = 231.7 µs` | `241.1 + 77.6 = 318.7 µs` | `428.1 + 134.1 = 562.2 µs` | **`790.1 + 236.7 = 1,026.8 µs`** (`13.4%`) | **`374.6 + 262.6 = 637.2 µs`** | Verifying `q_len=16` runs `RPAm` (not `RPAd`)! |
| **DEAD Idle `RPAd` (`39 SWA + 13 Full`, `0` dec tok)** | **`73.4 + 24.5 = 97.9 µs`** (`1.9%`) | `115.7 + 38.6 = 154.3 µs` | `202.8 + 66.5 = 269.3 µs` | **`199.1 + 66.3 = 265.4 µs`** (`3.5%`) | `73.4 + 24.5 = 97.9 µs` | **100% pure waste** on spec-verify steps (`q_len=16`)! |
| **RMSNorm + QK-Norm + RoPE + Glue/Layout/Aux** | `313.1 µs` (`6.0%`) | `346.0 µs` (`6.5%`) | `494.3 µs` (`7.7%`) | `617.3 µs` (`8.1%`) | `313.7 µs` (`5.6%`) | Target DFlash aux hidden tap = only **`8.6–17.4 µs`**! |
| **Target `XLA Ops` Sum (excl. `barrier-cores`)** | **`5,201.1 µs`** | **`5,333.9 µs`** | **`6,392.3 µs`** | **`7,656.5 µs`** | **`5,604.9 µs`** | Module overhead ~`35–112 µs` (excl. `c1` skew) |

---

### 3.3 Inside the 5-Layer DFlash2 Draft Model (`dflash2_L62C0_selector_walk_cat`) + DFlash Context/KV (`pallas_L1350C0`)

#### A. 5-Layer DFlash2 Drafter (`dflash2_L62C0_selector_walk_cat`) — 100%-Accounting Breakdown (`TPU:0`, `events_db`)

| Drafter Sub-Component | `c=1` (`T=16`, `B=1`) | `c=2` (`T=32`, `B=2`) | `c=4` (`T=64`, `B=4`) | **`c=8` (`T=128`, `B=8`)** | Precision & Diagnostic Finding |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **5L Draft MLP Gate+Up (`6656×19968`)** | **`486.0 µs`** (`25.9%`) | `507.4 µs` (`22.4%`) | `517.1 µs` (`21.9%`) | **`587.5 µs`** (`24.1%`) | **UNQUANTIZED BF16** (`97.2–117.5 µs/L` vs Target FP8 `43.5 µs/L` = **`2.23–2.69×` slower/L**!) |
| **Draft Shared LM Head (`6656×101024`)** | **`465.5 µs`** (`24.8%`) | `474.2 µs` (`20.9%`) | `475.8 µs` (`20.2%`) | **`479.2 µs`** (`19.6%`) | **UNQUANTIZED BF16** (`1.25 GiB/TC` read a **2nd time** every step!) |
| **5L Draft MLP Down (`9984×6656`)** | **`264.4 µs`** (`14.1%`) | `286.3 µs` (`12.6%`) | `288.4 µs` (`12.2%`) | **`283.7 µs`** (`11.6%`) | **UNQUANTIZED BF16** (`52.9–56.7 µs/L` vs Target FP8 `22.2 µs/L` = **`2.38×` slower/L**!) |
| **`CandidateSelector`: `topk.3` (`k=16`, `101K` vocab)** | **`54.5 µs`** (`2.9%`) | **`407.4 µs`** (`18.0%`) | **`407.3 µs`** (`17.3%`) | **`407.4 µs`** (`16.7%`) | **`7.48×` CLIFF AT `B≥2`!** Layout flips `{1,0}` (`6.2 MiB`) → `{0,1}` (`30.9 MiB` padded to 128 lanes)! |
| **`CandidateSelector`: Walk + SC Embed Gather + Proj** | `58.2 µs` (`3.1%`) | `63.7 µs` (`2.8%`) | `85.1 µs` (`3.6%`) | **`89.5 µs`** (`3.7%`) | 15-step serial gather/argmax (`dflash2.py:58–62`) + 2× SC `bf16[202048,256]` embeds (`20.8 µs`) |
| **`DFlashGroupedConv`: FP32 `[T,416,16]` Conv + Reshape** | **`136.2 µs`** (`7.3%`) | `122.0 µs` (`5.4%`) | `127.4 µs` (`5.4%`) | **`145.4 µs`** (`6.0%`) | TPU FP32 replacement (`dflash2_layers.py:71/83`, `ir_ops.py:87`) w/ BF16↔FP32 copy/reshape overhead |
| **`DFlashGroupedConv`: 10× Linear Proj (`6656×1664`)** | `58.0 µs` (`3.1%`) | `64.2 µs` (`2.8%`) | `68.2 µs` (`2.9%`) | `55.2 µs` (`2.3%`) | **UNQUANTIZED BF16** (`10 × 21.125 MiB = 211.25 MiB/TC` read every step) |
| **5L Draft Attn QKV (`6656×3072`) + O Proj (`2048×6656`)** | `90.4 + 61.8 = 152.2 µs` | `95.8 + 68.8 = 164.6 µs` | `97.9 + 69.7 = 167.6 µs` | `89.6 + 71.5 = 161.1 µs` | **UNQUANTIZED BF16** (`o_proj` `12.4–14.3 µs/L` = **`7.3×` slower/L** than Target VMEM FP8 `o_proj`!) |
| **5L Draft Attn `RPAp` Kernel + Wrapper (`p_128`)** | **`41.0 µs`** (`2.2%`) | `43.7 µs` (`1.9%`) | `59.3 µs` (`2.5%`) | **`84.9 µs`** (`3.5%`) | `RPAp-p_128-bq_{8,64}-bkv_2048_512-sw_2048` (`19.4 µs` c1 / `51.3 µs` c8 pure kernel) — very fast! |
| **Draft TP=2 Collectives (`14` calls: AR + AG)** | `80.7 µs` (`4.3%`) | `85.4 µs` (`3.8%`) | `93.4 µs` (`4.0%`) | `85.4 µs` (`3.5%`) | 10 layer ARs + 4 grouped-conv/candidate collectives |
| **Draft Norms + RoPE + Embed + KV Quant + Misc** | `80.6 µs` (`4.3%`) | `49.0 µs` (`2.2%`) | `70.1 µs` (`3.0%`) | `61.1 µs` (`2.5%`) | Includes `dynamic-slice` / layout copies |
| **TOTAL 5L DRAFTER `XLA Ops` SUM** | **`1,877.3 µs`** | **`2,267.9 µs`** | **`2,359.9 µs`** | **`2,440.3 µs`** | Module spans: `1,898 / 2,279 / 2,371 / 2,470 µs` |

*Summary of the 3 named DFlash2 Drafter subsystems (including their linear projections):*
- **Draft MLP (5L BF16 Gate+Up + Down):** **`750.4 µs` (`40.0%` of drafter)** in `c=1` / **`871.2 µs` (`35.7%`)** in `c=8`.
- **Candidate Head (Shared BF16 LM Head + `topk.3` + `CandidateSelector` walk/gather):** **`578.2 µs` (`30.8%`)** in `c=1` → jumps to **`976.1 µs` (`40.0%` of drafter!)** in `c=8` due to the `topk.3` `{0,1}` layout cliff!
- **`DFlashGroupedConv` (FP32 `[T,416,16]` conv + 10× BF16 `1664×6656` proj):** **`194.2 µs` (`10.3%`)** in `c=1` / **`200.6 µs` (`8.2%`)** in `c=8`.
- **Draft Attention (5L BF16 QKV/O + 5L `RPAp` + RoPE/KV):** **`196.2 µs` (`10.5%`)** in `c=1` / **`252.8 µs` (`10.4%`)** in `c=8` (pure `RPAp` kernel is only `19.4 / 51.3 µs`!).

#### B. DFlash Context Feature Fusion + Draft KV Update (`pallas_L1350C0`) & Rejection Sampling

| Component | `c=1` (`T=16`) | `c=8` (`T=128`) | `prefill_8k` (`T=8192`) | Root Cause / Waste |
| :--- | ---: | ---: | ---: | :--- |
| **Target 5L Feature Fusion `fc` (`bf16[T,33280]×[6656,33280]`)** | **`154.0 µs`** (`62.8%`) | **`180.0 µs`** (`47.5%`) | **`3,678.0 µs`** (`31.8%`) | **Unquantized BF16 `422.5 MiB` matrix** read every step! |
| **Context KV Proj (`dflash.py:1160`, `bf16[T,6656]×[5120,6656]`)** | `26.2 µs` (`10.7%`) | `30.0 µs` (`7.9%`) | `638.9 µs` (`5.5%`) | Unquantized BF16 (`65 MiB` matrix) |
| **5× DEAD-OUTPUT `RPAm` (Draft KV write side-effect!)** | `24.3 µs` (`9.9%`) | `82.9 µs` (`21.9%`) | **`5,730.2 µs`** (`49.5%`) | **Output `index=0` has ZERO consumers!** Runs full causal attn just to write KV! |
| **10× Idle `RPAp` + `RPAd` + Wrapper/RoPE/Slices** | `40.8 µs` (`16.6%`) | `85.7 µs` (`22.6%`) | `1,532.6 µs` (`13.2%`) | `5× RPAp` + `5× RPAd` launch overhead + `dynamic-update-slice` |
| **`spec_bonus_and_target_logits` + `rejection_sampler`** | `60.6 + 19.8 = 80.4 µs` | **`342.1 + 99.7 = 441.8 µs`** | `9.1 µs` (`argmax`) | At `c=8`, shuffles/gathers **`51.7 MB` `bf16[128,202048]`** 4× + greedy `argmax` (`84.8 µs`)! |

---

## 4. Exact Step-Time Reconciliation vs. Natural-Text & Synthetic Benchmarks

### 4.1 Complete Reconciliation Table (`c=1` through `c=256` Fleet + `8K`/`32K` Context)

| Benchmark Point (Measured JSON) | Mean Tok/Step | Bench TPOT (Per-User tok/s) | Bench Implied Step (ms) | XProf Measured Pure Device Step (ms) | Predicted TPOT (`Step / Tok`) | Delta & Exact Physical Explanation |
| :--- | :---: | :---: | ---: | ---: | :---: | :--- |
| **Natural Text `c=1`** (`c=1/rep`) | `3.242` | **`2.52 ms`** (`397.1`) | **`8.170 ms`** | **`8.105 ms`** (`c1 st=8`; `8.101` `c8 st=66`) | **`2.500 ms`** (`400.0`) | **`+0.020 ms/tok` (`+0.065 ms/step`, `0.8%`)** — exact match! *(Trace capture itself read `9.454 ms` only due to Python profiler overhead; see *4.2.)* |
| **Natural Text `c=8`** (`c=1/rep`) | `3.241` | **`2.53 ms`** (`395.8`) | **`8.200 ms`** | **`8.105 ms`** (`T=16`, `B=1`) | **`2.501 ms`** (`399.9`) | **`+0.029 ms/tok` (`1.1%`)** — 8 independent replicas, zero cross-replica traffic |
| **Natural Text `c=16`** (`c=2/rep`) | `3.458` | **`2.55 ms`** (`391.8`) | **`8.818 ms`** | **`8.746 ms`** (`c8 st=56..65`, `T=32`) | **`2.529 ms`** (`395.4`) | **`+0.021 ms/tok` (`0.8%`)** — exact match! Higher acceptance (`3.458`) offsets `+0.64 ms` step rise (incl. `+0.353 ms` `topk.3` cliff)! |
| **Natural Text `c=64`** (`c=8/rep`) | `3.145` | **`4.45 ms`** (`224.7`) | **`13.995 ms`** | **`11.947 ms`** (`c8 st=3..31`, `T=128`) | **`3.799 ms`** *(pure dec)* | **`+2.05 ms/step` (`+0.65 ms/tok`)** from: (1) Wave 1/2 prefill stalls (`128` reqs, `ttft_p50=324.8 ms`; measured `T=512` mixed step `st=2 = 19.12 ms`, `+7.17 ms`), (2) least-inflight `9`-req burst hitting `T=256`, (3) KV growth & SSE queue. |
| **Natural Text `c=128`** (`c=16/rep`) | `3.461` | **`5.28 ms`** (`189.6`) | **`18.274 ms`** | *Modelled `T=256` (`~17–18 ms`)* | *`~5.0–5.2 ms`* | Interpolates smoothly between measured `T=128` (`11.95 ms`) and `T=512` (`~29 ms`). |
| **Natural Text `c=256`** (`c=32/rep`) | `3.477` | **`8.50 ms`** (`117.6`) | **`29.555 ms`** | *Modelled `T=512` (`15.17 ms` fwd + `~14 ms`)* | *`~8.4–8.6 ms`* | Measured `T=512` Target fwd (`15.17 ms`, `c8 st=2`) + linear scaling of `topk.3` (`4×407 = ~1.63 ms`), `spec_bonus` (`~1.4 ms`), `LM Head` (`~1.5 ms`), `Drafter` (`~5–7 ms`) + prefill mix! |
| **Synthetic `isl128_osl128_c1`** | `9.17` | `0.92 ms` | **`8.07 ms`** *(ITL)* | **`8.105 ms`** (`T=16`, `B=1`) | **`8.105 ms`** | **`0.035 ms` (`0.4%`) match**! |
| **Synthetic `isl8k_osl1k_c1`** | `15.13` | `0.57 ms` | **`8.51 ms`** *(ITL)* | **`8.560 ms`** (`prefill_8k st=2..5`) | **`8.560 ms`** | **`0.050 ms` (`0.6%`) match**! (`+0.455 ms` over short `c=1` = `+0.405 ms` Target `RPAm` + `+0.034 ms` Draft `RPAp` + `+0.034 ms` DFlash ctx KV!) |

### 4.2 Root Cause of `decode_c1_natural` `84.5%` Duty Cycle & `barrier-cores` Skew [Measured]

Why did `decode_c1_natural` average **`9.454 ms/step`** (`duty_cycle = 84.5%`) in XProf while unprofiled `c=1` runs at **`8.17 ms/step`** (`8.105 ms` TPU device)?
- **Host CPU Trace Proof (`rank0` & `rank1` `cpu:0`):** Under `torch.profiler`, Python function tracing records `474,300` (`rank0`) and `360,320` (`rank1`) events per `~0.6s`, slowing Python dispatch on each TP worker to **`execute_model = 5.07 ms` (`_prepare_inputs = 2.33 ms`) + `sample_tokens = 4.03 ms` (`dflash.py:709 propose = 1.86 ms`) = `~9.10–9.50 ms/step`** — exceeding the `8.105 ms` `c=1` TPU device step!
- **Exact Phase Flip Across the 58 Steps:**
  - **`st=0..33` (`rank1` lags `rank0` by `0.33–1.72 ms`):** `TPU:0` launches Target Forward first and stalls inside **`barrier-cores`** (`b0 = 0.325..1.724 ms`, matching `-skew0-1` to **`0.001 ms`**!), inflating `Target 52L Fwd` from `5.23 ms → 6.14–6.96 ms` while `TPU:0` inter-module gap stays `0.080 ms`.
  - **`st=8` (zero skew, `-0.001 ms`):** `b0 = 0.000 ms`, `b1 = 0.000 ms`, `gap = 0.080 ms` → exposes exact true **`8.105 ms`** TPU device step.
  - **`st=34..56` (`rank0` lags `rank1` by `1.27–2.04 ms`):** Roles reverse! `TPU:1` stalls in `barrier-cores` (`b1 = 1.270..2.044 ms`), while `TPU:0` finishes clean (`fwd = 5.23 ms`, `b0 = 0.000 ms`) and sits idle in the inter-module gap (`gap = 1.35..2.13 ms`).
- **Implication for Further Optimization (Inferred):** At `c=8/rep` (`11.95 ms > 9.1 ms`), even profiled Python dispatch is 100% hidden (`b0 = b1 = 0.000 ms`, `98.2%` duty). At `c=1`, unprofiled Python dispatch (`~5–6 ms` for 15 module calls) currently hides under `8.10 ms` (`+0.065 ms` margin), **but cutting `c=1` device time below `~6.0 ms` will expose Python host dispatch (`execute_model` + `dflash.py:709` + 15× `ExecutionTask::Run`) as the new `c=1` floor** unless the 15 per-step XLA modules are fused.

---

## 5. `prefill_8k` Comparison vs. Run 3 Online FP8 Baseline

### 5.1 Direct `T=8192` Chunk 0 Comparison (`0 → 8,192` Tokens) [Measured]

| `T=8192` Prefill Component (`TPU:0`, `events_db`) | Run 3 FP8 Baseline (`prefill_32k` Chunk 0) | Run 5 DFlash2 (`prefill_8k` `st=0`) | Delta (Run 5 − Run 3) | Diagnostic Verdict |
| :--- | ---: | ---: | ---: | :--- |
| **Target 52L FP8 GEMMs** (Gate+Up, Down, QKV, O, `o_gate`) | `100.43 ms` | `100.75 ms` | `+0.32 ms` (`+0.3%`) | Identical native FP8 MXU (`~2,120 TF/s`) |
| **Target 39 SWA `RPAm` + 13 Full `RPAm`** | `35.26 + 15.27 = 50.53 ms` | `35.52 + 14.55 = 50.07 ms` | `-0.46 ms` (`-0.9%`) | Full `RPAm` slightly faster w/ `p_128` |
| **Target TP=2 D2D AllReduce (`105` calls, SC-offloaded)** | `30.17 ms` | `30.55 ms` | `+0.38 ms` | Identical SC-offloaded D2D AR |
| **Target Online FP8 ActQuant (`util.py`)** | `28.83 ms` | `29.19 ms` | `+0.36 ms` | Identical online FP8 quantization |
| **Target Norms + RoPE + Layout/Misc + Idle `RPAd`** | `40.05 ms` | `39.16 ms` | `-0.89 ms` | Target aux hidden tap adds only **`+0.079 ms`**! |
| **Subtotal: Target 52L Forward (`T=8192`)** | **`250.01 ms`** | **`249.97 ms`** *(mod)* | **`-0.04 ms` (`-0.02%`)** | **Zero regression inside Target 52L prefill!** |
| **Target BF16 LM Head + `argmax`** | `0.48 ms` | `0.49 ms` | `+0.01 ms` | Run on Chunk 0 even before tail chunk `st=1` |
| **NEW: DFlash Context Fusion + Draft KV (`15606874509539611567`)** | `0.00 ms` | **`11.60 ms`** | **`+11.60 ms`** | **`5.73 ms` (49.5%) DEAD-OUTPUT 5L `RPAm`** + **`3.68 ms` BF16 `fc`** + `0.64 ms` BF16 KV + `1.53 ms` misc |
| **NEW: 5L DFlash2 Drafter (`9728758633063198957`)** | `0.00 ms` | **`1.93 ms`** | **`+1.93 ms`** | **Wasted on non-final intermediate chunks!** |
| **NEW: Helpers + PJRT Gaps** | `0.05 ms` | `0.11 ms` | `+0.06 ms` | — |
| **TOTAL `T=8192` CHUNK WALL TIME** | **`250.54 ms`** | **`264.10 ms`** | **`+13.56 ms` (`+5.41%`)** | **Reconciles `8K` TTFT (`+10.2 ms`) & `32K` TTFT (`4×13.53 = +54.12 ms` vs `+54.2 ms` meas!)** |

*Tail Chunk (`st=1`, `T=1024`, `34.56 ms`):* `30.80 ms` Target fwd + `0.49 ms` LM Head + `1.21 ms` DFlash Context+KV (`0.487 ms` `fc` + `0.352 ms` dead `RPAm` + `0.37 ms` rest) + `1.93 ms` 5L Drafter (`+3.14 ms` DFlash tax). Eliminating dead-output `RPAm` (`-5.73 ms/8K`), quantizing `fc`/KV to FP8 (`-2.1 ms/8K`), and skipping intermediate-chunk LM Head + Drafter (`-2.41 ms/chunk`) cuts `13.56 ms/chunk` down to **`~3.3 ms/chunk` (`-76%` prefill overhead, restoring `32K` TTFT to within `+13 ms` = `+1.0%` of Run 3!)**.

---

## 6. HBM Footprint Audit & Hardware Utilization (`MXU / HBM BW / ICI`)

### 6.1 Exact HBM Footprint Per TensorCore (`get_memory_profile` & `get_peak_allocations`, `94.74 GiB` Capacity)

| HBM Component (`TP=2`, per TC) | Buffer Pattern (`get_peak_allocations`) | Exact Shape | Run 5 DFlash2 (MiB / GiB) | Run 3 FP8 Baseline (GiB) | Delta & Finding |
| :--- | :--- | :--- | ---: | ---: | :--- |
| **Unified Hybrid FP8 KV Cache (`5` pools)** | `param.* (5 × 11,794.75 MiB)` | Target `f8e4m3fn[188716,128,1,4,128]` / Draft `f8e4m3fn[94358,128,2,4,128]` | `58,973.75 MiB` (**`57.59 GiB`**) | `65.82 GiB` (`13` pools, `p_256`) | **`-8.23 GiB`** (`-4.74` from `gpu_mem_util 0.85→0.80`, `-3.05` BF16 draft weights, `-0.41` stack). Target & Draft alias the **same 5 physical HBM pools** (`p_128`, Draft pages `2×` wider)! |
| **Target 52L FP8 Weights** (MLP + QKV + O + `o_gate`) | `52×126.75 + 52×63.375 + 104×13 + 52×14.625 MiB` | `f8e4m3fn` (`self_attn,mlp` quantized `0.50×`) | `11,999.00 MiB` (`11.72 GiB`) | `11.72 GiB` | Identical to Run 3 |
| **Shared BF16 `embed_tokens` + `lm_head` + 1M RoPE** | `2 × 1,282.53 MiB` + `256.00 MiB` | `bf16[101024,6656]` × 2 + `bf16[1048576,128]` | `2,821.06 MiB` (`2.75 GiB`) | `2.75 GiB` | **Zero duplication:** DFlash2 shares Target `embed_tokens`, `lm_head`, and RoPE! |
| **NEW: DFlash2 5L Draft Weights (UNQUANTIZED BF16)** | `5×253.5` (Gate+Up) + `5×126.75` (Down) + `10×21.125` (Conv) + `5×39` (QKV) + `5×26` (O) | All `bf16` (5 layers, `D=6656`, `D_ff=19968`) | `2,437.50 MiB` (`2.38 GiB`) | `0.00 GiB` | **FP8 quantization frees `~1.19 GiB/TC`!** |
| **NEW: DFlash2 `fc` + Context KV Proj (BF16)** | `param.11 (422.5 MiB)` + `param.13 (65.0 MiB)` | `bf16[6656,33280]` + `bf16[5120,6656]` | `487.50 MiB` (`0.48 GiB`) | `0.00 GiB` | **FP8 quantization frees `~0.24 GiB/TC`!** |
| **NEW: `CandidateSelector` Tables (BF16)** | `2 × 98.66 MiB` + `3.25 MiB` | `2 × bf16[202048,256]` + `bf16[6656,256]` | `200.56 MiB` (`0.20 GiB`) | `0.00 GiB` | Total extra DFlash2 weights = **`3,125.6 MiB` (`3.05 GiB/TC`, `6.10 GiB/chip`)** |
| **Activations / Workspace + Stack Reservation** | `stack = 1.27 GiB` (`+0.41 GiB` vs R3 `0.86 GiB`) | `T=8192` adds `~0.67 GiB` heap over `decode_c1` | `~2.46–3.13 GiB` (`1.27` stack) | `1.29–1.53 GiB` (`0.86` stack) | `15.29–15.95 GiB` free (`83.2%–83.9%` of `94.74 GiB` cap) |
| **TOTAL PEAK HBM / TC (`get_memory_profile`)** | `decode_c1` / `decode_c8` / `prefill_8k` | — | **`78.78 / 78.97 / 79.45 GiB`** | **`81.58 / 81.82 / 81.77 GiB`** | Matches `--gpu-memory-utilization 0.80` vs `0.85` (`~15.3–16.0 GiB` free headroom!) |

### 6.2 Hardware Utilization Comparison (`get_utilization_viewer` / `get_kpi_metrics` / `get_roofline_model`)

| Hardware / Roofline Metric | Run 5 `decode_c1_natural` | Run 5 `decode_c8_natural` | Run 5 `prefill_8k` | Run 3 `decode_c1` | Run 3 `decode_c64` | Run 3 `prefill_32k` | Key Diagnostic Takeaway |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`duty_cycle_percent`** (`get_kpi_metrics`) | **`84.5%`** | **`98.2%`** | **`99.2%`** | `96.5%` | `99.6%` | `98.5%` | `c1` capture `15.5%` idle = Python profiler skew (`*4.2`) |
| **HW `Avg MXU Busy`** (`get_utilization_viewer`) | **`3.92%`** | **`17.47%`** | **`33.32%`** | `4.84%` | `17.21%` | `37.44%` | `c8` (`B=8`) already matches Run 3 `c64` (`B=64`) MXU! |
| **— `MXU E4M3 + E5M2` (Native FP8)** | `3.13%` (`79.8%`) | **`9.39%`** (`53.7%`) | `25.59%` (`76.8%`) | `4.70%` (`97.1%`) | `16.10%` (`93.6%`) | `25.97%` (`69.4%`) | Target 52L stays native FP8 |
| **— `MXU BF16`** | **`0.80%`** (`20.4%`) | **`8.08%`** (**`46.3%`!**) | `7.73%` (`23.2%`) | `0.14%` (`2.9%`) | `1.11%` (`6.4%`) | `11.47%` (`30.6%`) | **Proves unquantized BF16 DFlash2 drafter + `fc` + 2× LM Head!** |
| **HW `HBM Rd+Wr - core 0`** (`Read %`) | **`37.94%`** (`99.7%` R) | **`36.44%`** (`97.3%` R) | **`31.32%`** (`78.4%` R) | `38.09%` (`99.6%`) | **`28.99%`** (`88.1%`) | `28.35%` (`75.0%`) | `c8` HBM BW is **`+7.45 pp` (`1.26×`) higher** than Run 3 `c64`! |
| **HW `Vector ALUs` / `VPU`** | `2.06% / 1.60%` | `10.46% / 7.65%` | `20.65% / 15.05%` | `1.75% / 1.25%` | `11.13% / 7.55%` | `26.09% / 19.62%` | Balanced VPU load; no `bkv=32768` VPU cliff |
| **HW `Vmem Loads` / `Vmem Stores`** | `10.38% / 1.69%` | **`17.33% / 8.97%`** | `17.78% / 13.37%` | `9.72% / 1.38%` | `12.64% / 6.49%` | `20.09% / 18.27%` | Elevated `c8` VMEM traffic from `30.9 MiB` `{0,1}` `topk.3` + `spec_bonus` |
| **HW `Scalar Unit` / `Avg XLU Busy`** | `1.34% / 0.62%` | `3.17% / 3.43%` | `2.53% / 6.81%` | `0.86% / 0.18%` | `3.88% / 2.32%` | `2.31% / 9.38%` | Elevated `c1` Scalar Unit (`+56%`) from 15-step `CandidateSelector` walk |
| **HW `ICI (Read / Write)`** | **`0.0% / 0.0%`** | **`0.0% / 0.0%`** | **`0.0% / 0.0%`** | `0.0% / 0.0%` | `0.0% / 0.0%` | `0.0% / 0.0%` | **Zero off-chip ICI traffic** (`100%` intra-chip D2D at `TP=2`) |
| **HW `SC Vector Issue` / `LDIDT Droop`** | `0.0% / 0.25%` | `0.15% / 1.68%` | `1.70% / 1.97%` | `0.0% / 0.25%` | `0.81% / 0.77%` | `1.91% / 2.65%` | Zero thermal/external throttle (`0.0%`) across all traces |
| **Cost-Model `roofline_utilization`** *(LB)* | `47.22%` (HBM) | `42.66%` (HBM) | `35.75%` (Compute) | `59.27%` (HBM) | `35.25%` (HBM) | `33.57%` (Compute) | Strict lower bound (`opaque_custom_call`) |

---

## 7. Ranked Remaining Levers to Push DFlash2 Even Further on TPU `v7x`

Ranked by measured share in **decode** (comparing `decode_c1_natural` uncontended `8.105 ms` for per-user latency and `decode_c8_natural` steady `11.947 ms` for serving throughput, alongside `prefill_8k`):

| Rank | Kind | Bottleneck Lever & Measured Cost | Share (`c1` / `c8` / `pf8k`) | `source_tool` | Projected Gain [Inferred / Modelled] | Actionable Next Step |
| :-: | :--- | :--- | :---: | :--- | :--- | :--- |
| **1** | `other` | **Unquantized BF16 5L DFlash2 Drafter + `fc` + Context KV Proj:** `1,141 µs` (`c1`) / `1,298 µs` (`c8`) / `4,317 µs` (`pf8k`), driving `46.3%` BF16 MXU share in `c8` and `+2.86 GiB/TC` extra HBM (`5L MLP Gate+Up/Down` + `QKV/O` + `10× ConvLinear` + `fc` + `ctx KV`). | **`14.1%`** (`c1`) / **`10.9%`** (`c8`) / `1.6%` (`pf8k`) | `query_events_db, get_utilization_viewer` | **`-0.55 to -0.65 ms/step`** dec (`c1` `8.10→~7.50 ms` = **`~432 tok/s/user`!**), **`-2.1 ms`** 8K pf, **`+1.4 GiB/TC`** KV | Extend `QUANTIZE_ON_LOAD_PREFIXES` (or online FP8 hook in `DFlash2Proposer.load_model()`) to quantize DFlash2 `layers.*.{self_attn,mlp}`, `fc`, and `ctx KV` to native v7x FP8 `W8A8` (verify acceptance rate parity on natural-text bench). |
| **2** | `other` | **Double BF16 `lm_head` Read + Full-Vocab `[T,202048]` Materialization in Verification (`compute_logits` + `spec_bonus` + `rejection_sampler` + Draft LM Head):** `1,034 µs` (`c1`: `952 µs` 2× LM Head + `81 µs` spec/rej) / **`1,662 µs`** (`c8`: `958 µs` 2× LM Head + **`690 µs`** post-GEMM AllGather/reshape/4-way gather/argmax on `51.7 MB` logits!), scaling to `~3.8 ms` at `c=32/rep`. | **`12.8%`** (`c1`) / **`13.9%`** (`c8`) | `query_events_db, get_hlo_neighborhood` | **`-0.55 to -0.60 ms/step`** at `c8` (`~-2.2 ms` at `c=256` fleet) from vocab-parallel greedy argmax; **`-0.40 ms`** more if `lm_head` FP8 | (a) Implement **vocab-parallel greedy `argmax`** inside `compute_logits_mul` / `rejection_sampler` when `temperature=0` (avoiding `AllGather` + 4-way gather of `bf16[128,202048]`, saving `~0.6 ms` at `c8` and `~2.2 ms` at `c256`!); (b) test FP8 `lm_head` subject to GSM8K/Needle parity. |
| **3** | `kernel-block` | **Target Verify Attention `RPAm` (`1,027 µs` `c8` / `232 µs` `c1`) + DEAD Idle `RPAd` (`265 µs` `c8` / `98 µs` `c1`):** Active `RPAm-p_128-bq_64_64-bkv_2048_512` (`790 µs` SWA + `237 µs` Full) + `100%` wasted `RPAd` (`0` decode tokens on pure spec-verify steps!). *(Offline trace: in-image dispatcher `/dev/shm/vllm_torchtpu_dflash2_src/vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925`, `source_file` not introspected.)* | `4.1%` (`c1`) / **`10.8%`** (`c8`) / `19.0%` (`pf8k`) | `query_events_db, get_hlo_stats` | **`-0.10 to -0.27 ms/step`** immediately (skip dead `RPAd`); further gains from `bq=16` verify-tuned RPA | Skip `RPAd` on pure spec-verify steps (`num_decode_tokens == 0`, instant `-0.10 ms` `c1` / `-0.27 ms` `c8`); tune `RPAm` `bq` tile (`bq_16_16` vs `bq_64_64` at `T=128`) for `q_len=16` spec verification. |
| **4** | `sharding-overhead` | **`TP=2` Intra-Chip D2D AllReduce (`105` Target + `14` Draft = `119` sync calls/step) + `2×` Target FP8 KV Head-Packing Pad:** `523 µs` (`c1`) / `850 µs` (`c8`) / **`30.55 ms`** (`pf8k`), plus `2×` wasted Target KV HBM footprint/BW (`h_kv=1 → p_kv=4`). | **`6.5%`** (`c1`) / **`7.1%`** (`c8`) / **`11.6%`** (`pf8k`) | `query_events_db, get_peak_allocations` | Eliminates `100%` of AR (`-0.85 ms` `c8`, `-30.5 ms` `pf8k`) + `2×` fleet replicas at `TP=1` | Evaluate **`16×TP=1` FP8 + FP8 DFlash2** for throughput regimes (`~31.7 GiB` weights fits `96 GiB` HBM with `~45 GiB` unpadded KV); keep `8×TP=2` for ultra-low `c=1` latency (`<2.5 ms/tok`). |
| **5** | `kernel-block` | **`CandidateSelector` `topk.3` `{0,1}` Layout Cliff (`logits_processor.py:53`, `custom_call_target="TopK"`):** Jumps **`7.48×`** (`54.5 µs → 407.4 µs`) at `B=2` (`[30,101024]`) and stays flat at `407.4 µs` through `B=8` (`[120,101024]`, `30.9 MiB` VMEM) because XLA flips layout `{1,0} → {0,1}` (128-lane batch pad), scaling to `~1.63 ms` at `c=32/rep`. *(Offline trace: XLA `TopK` custom call, no Pallas `source_file`.)* | `0.7%` (`c1`) / **`3.4%`** (`c8`, **`4.7%`** `c2`) | `query_events_db, get_hlo_neighborhood` | **`-0.25 to -0.30 ms/step`** at `c2..c8` (`~-1.0+ ms/step` at `c=256` fleet!) | Force vocab-minor `{1,0}` layout on `topk.3` (or tile `CandidateSelector` `topk` in 16-row chunks / custom VPU top-16 kernel) to avoid 128-lane batch padding; fuse the 15-step serial `CandidateSelector` walk (`84 µs`). |
| **6** | `other` | **`DFlashGroupedConv` FP32 Roundtrips (`dflash2_layers.py:71/83`, `ir_ops.py:87`):** `136 µs` (`c1`) / `145 µs` (`c8`) of `[T,416,16]` FP32 grouped conv + BF16↔FP32 copy/reshape (`201` ops/step) + `55–58 µs` BF16 proj. | `1.7%` (`c1`) / `1.2%` (`c8`) *(excl. proj)* | `query_events_db` | **`-0.08 to -0.11 ms/step`** | Fuse `DFlashGroupedConv` in BF16 (with FP32 accumulation in VREGs) or a small Pallas kernel eliminating `[T,6656] ↔ [T,416,16]` HBM/VMEM copy roundtrips. |
| **7** | `kernel-block` | **Dead-Output 5L `RPAm` Draft KV-Cache Writes (`pallas_L1350C0`) + Intermediate-Chunk Draft Waste (Prefill `#1` DFlash Lever!):** **`5.730 ms` (`49.5%` of DFlash `8K` prefill)** runs 5 full 8K causal `RPAm` kernels whose output `index=0` is discarded, plus **`2.41 ms/chunk`** wasted running LM Head + 5L Drafter on non-final prefill chunks (`135 µs` in `c8` decode, `43 µs` in `c1`). *(Offline trace: `source_file` not introspected.)* | `0.5%` (`c1`) / `1.1%` (`c8`) / **`3.1%`** (`pf8k`, **`60%` of DFlash pf tax!**) | `query_events_db, get_hlo_neighborhood` | **`-8.1 ms`** on `8K` TTFT, **`-32 ms`** on `32K` TTFT (`-76%` DFlash prefill tax w/ FP8 `fc`!) | Replace dummy-Q `RPAm` in `dflash.py` with a direct Pallas/XLA paged-KV scatter write (no attention compute!), and skip `LM Head + Drafter` on non-final prefill chunks! |
| **8** | `host-critical-path` | **15 Separate XLA Modules/Step + Python Host Dispatch Margin (`execute_model` + `dflash.py:709`):** `80–82 µs` PJRT inter-module launch gaps (`1.0%` `c1`), plus `~5–6 ms` unprofiled (`9.1 ms` profiled → `15.5%` idle & `1.7 ms` `barrier-cores` skew in `c1` capture!). | **`1.0%`** uncontended (`15.5%` profiled `c1`) / `0.7%` (`c8`) | `query_events_db` (`XLA Modules`, `cpu:0`) | Protects `c=1` below `6.0 ms` (`>540 tok/s/user`) + `-0.07 ms` PJRT gaps | Fuse the 8–10 tiny post-draft/rejection/metadata XLA modules (`1–19 µs` each) into 1–2 compiled graphs and slim Python `_prepare_inputs` / `dflash.py:709` dispatch before pushing `c=1` device time below `6.5 ms`. |

*Combined Stacking Headroom (Modelled):* Implementing Levers #1 (FP8 Drafter+`fc`), #2 (Vocab-Parallel Greedy Argmax + FP8 LM Head), #3 (Skip dead `RPAd`), #5 (Fix `topk.3` `{0,1}` layout cliff), and #6 (BF16-fused `DFlashGroupedConv`) projects:
- **`c=1` (`T=16`):** `8.105 ms → ~6.6–6.9 ms/step` (**`~2.04–2.13 ms/tok` = `470–490 tok/s/user`**, `~3.0×` faster than Run 3 FP8!).
- **`c=8/rep` (`T=128`):** `11.947 ms → ~9.3–9.8 ms/step` (**`-18% to -22%` faster step**, lifting `c=64` fleet per-user speed `~225 → ~285 tok/s/user` and `c=256` fleet throughput from `22.4K → ~29–31K tok/s`!).
- **`8K / 32K` Prefill TTFT:** `-10.2 ms` (`8K`) / `-41 ms` (`32K`), eliminating **`~76%`** of DFlash2's prefill tax!

---

## 8. Top Hot Ops Tables (Provenance, Fusion & Verbatim Call Shapes)

*(Per TorchTPU provenance rules: `RPAd`/`RPAm`/`RPAp` custom calls carry `/dev/shm/vllm_torchtpu_dflash2_src/vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925` verbatim as their non-wrapper dispatcher frame from `get_top_hlo_ops` `stack_frame`, replacing `torch_tpu/_internal/pallas.py:1350`. `source_file` is omitted because this is an offline read without `introspect_kernel.py`.)*

### 8.1 `decode_c1_natural` (`T=16`, `B=1`) — Top Ops & All Distinct Custom-Call Families

| # | Trace Name | HLO Op | Source (`file:line`) | Per-Call (µs) | Fusion | Fused With | Verbatim Call Shapes (`operands -> outputs`) |
| :-: | :--- | :--- | :--- | ---: | :--- | :--- | :--- |
| 1 | `fusion` (Target LM Head) | `fusion` | `/usr/local/lib/python3.12/site-packages/vllm/model_executor/layers/utils.py:91` | 465.46 | `fusion` | convolution (`bf16[16,6656]×[101024,6656]`), output_multiplier | — |
| 2 | `fusion.141` (Draft LM Head) | `fusion.141` | `/usr/local/lib/python3.12/site-packages/vllm/model_executor/layers/utils.py:91` | 465.53 | `fusion.141` | convolution (`bf16[16,6656]×[101024,6656]`), slice `15` tokens | — |
| 3 | `multiply_reduce_fusion` (DFlash `fc`) | `multiply_reduce_fusion` | `/usr/local/lib/python3.12/site-packages/vllm/model_executor/layers/utils.py:91` | 154.03 | `multiply_reduce_fusion` | convolution (`bf16[16,33280]×[6656,33280]`), rms_norm sum-sq | — |
| 4 | `fusion.415/418/421/424/427` (5L Draft Gate+Up) | `fusion.427` | `/usr/local/lib/python3.12/site-packages/vllm/model_executor/layers/utils.py:91` | 97.21 | `fusion.427` | convolution (`bf16[16,6656]×[19968,6656]`) | — |
| 5 | `topk.3` (`CandidateSelector` TopK) | `custom-call` (`TopK`) | `/usr/local/lib/python3.12/site-packages/vllm/model_executor/layers/logits_processor.py:53` | 54.48 | `null` | `[]` | `bf16[15,101024]{1,0:T(8,128)(2,1)S(1)} -> (bf16[15,16]{1,0:T(8,128)(2,1)S(1)}, s32[15,16]{1,0:T(8,128)S(1)})` |
| 6 | `fusion.114..122` (5L Draft MLP Down) | `fusion.114` | `/usr/local/lib/python3.12/site-packages/vllm/model_executor/layers/utils.py:91` | 52.89 | `fusion.114` | silu_and_mul, convolution (`bf16[16,19968]×[6656,9984]`) | — |
| 7 | `fusion.61..112` (52L Target FP8 Gate+Up) | `fusion.79` | `/dev/shm/vllm_torchtpu_dflash2_src/vllm_torchtpu/kernels/quantized_matmul/util.py:92` | 43.46 | `fusion.79` | FP8 W8A8 conv (`f8e4m3fn[16,6656]×[6656,19968]`), scale mul, bf16 cast | — |
| 8 | `fusion.*` (52L Target FP8 MLP Down) | `fusion.106` | `/dev/shm/vllm_torchtpu_dflash2_src/vllm_torchtpu/kernels/quantized_matmul/util.py:92` | 22.18 | `fusion.106` | FP8 W8A8 conv (`f8e4m3fn[16,9984]×[9984,6656]`), scale mul, residual add | — |
| 9 | `RPAm-p_128-bq_8_8-bkv_2048_512-sw_2048` (39L Target SWA) | `custom-call` (`tpu_custom_call`) | `/dev/shm/vllm_torchtpu_dflash2_src/vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925` | 4.47 | `null` | `[]` | `s32[16]{0}, s32[16384]{0}, s32[17]{0}, s32[3]{0}, s32[3]{0}, s32[4]{0}, s32[6]{0}, bf16[1,16,8,2,128]{4,3,2,1,0}, f8e4m3fn[16,1,4,128]{3,2,1,0}, f8e4m3fn[188716,128,1,4,128]{4,3,2,1,0} -> (bf16[1,16,8,2,128]{4,3,2,1,0:T(2,128)(2,1)}, f8e4m3fn[188716,128,1,4,128]{4,3,2,1,0:T(4,128)(4,1)})` |
| 10 | `RPAm-p_128-bq_8_8-bkv_2048_512` (13L Target Full) | `custom-call` (`tpu_custom_call`) | `/dev/shm/vllm_torchtpu_dflash2_src/vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925` | 4.41 | `null` | `[]` | Same shapes as Row 9 (no sliding window) |
| 11 | `RPAd-p_128-bq_1_1-bkv_1024_512-sw_2048` (39L Dead Idle) | `custom-call` (`tpu_custom_call`) | `/dev/shm/vllm_torchtpu_dflash2_src/vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925` | 1.88 | `null` | `[]` | Same shapes as Row 9 (`0` decode tokens) |
| 12 | `RPAm-p_128-bq_8_8-bkv_2048_512-sw_2048` (5L DFlash Ctx KV) | `custom-call` (`tpu_custom_call`) | `/dev/shm/vllm_torchtpu_dflash2_src/vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925` | 4.86 | `null` | `[]` | `s32[16]{0}, s32[16384]{0}, s32[17]{0}, s32[3]{0}, s32[3]{0}, s32[4]{0}, s32[6]{0}, bf16[4,16,2,2,128]{4,3,2,1,0}, f8e4m3fn[16,2,4,128]{3,2,1,0}, f8e4m3fn[94358,128,2,4,128]{4,3,2,1,0} -> (bf16[4,16,2,2,128]{4,3,2,1,0:T(2,128)(2,1)}, f8e4m3fn[94358,128,2,4,128]{4,3,2,1,0:T(4,128)(4,1)})` |
| 13 | `RPAp-p_128-bq_8_8-bkv_2048_512-sw_2048` (5L Draft Attn) | `custom-call` (`tpu_custom_call`) | `/dev/shm/vllm_torchtpu_dflash2_src/vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925` | 3.88 | `null` | `[]` | `s32[1]{0}, s32[1024]{0}, s32[2]{0}, s32[3]{0}, s32[3]{0}, s32[4]{0}, s32[6]{0}, bf16[4,16,2,2,128]{4,3,2,1,0}, f8e4m3fn[16,2,4,128]{3,2,1,0}, f8e4m3fn[94358,128,2,4,128]{4,3,2,1,0} -> (bf16[4,16,2,2,128]{4,3,2,1,0:T(2,128)(2,1)}, f8e4m3fn[94358,128,2,4,128]{4,3,2,1,0:T(4,128)(4,1)})` |

### 8.2 `decode_c8_natural` (`T=128`, `B=8`) — Top Ops & All Distinct Custom-Call Families

| # | Trace Name | HLO Op | Source (`file:line`) | Per-Call (µs) | Fusion | Fused With | Verbatim Call Shapes (`operands -> outputs`) |
| :-: | :--- | :--- | :--- | ---: | :--- | :--- | :--- |
| 1 | `fusion.519` (Draft LM Head) | `fusion.519` | `/usr/local/lib/python3.12/site-packages/vllm/model_executor/layers/utils.py:91` | 479.23 | `fusion.519` | convolution (`bf16[120,6656]×[101024,6656]`) | — |
| 2 | `fusion` (Target LM Head) | `fusion` | `/usr/local/lib/python3.12/site-packages/vllm/model_executor/layers/utils.py:91` | 479.00 | `fusion` | convolution (`bf16[128,6656]×[101024,6656]`), output_multiplier | — |
| 3 | `topk.3` (`CandidateSelector` TopK `{0,1}`) | `custom-call` (`TopK`) | `/usr/local/lib/python3.12/site-packages/vllm/model_executor/layers/logits_processor.py:53` | **407.43** | `null` | `[]` | `bf16[120,101024]{0,1:T(8,128)(2,1)S(1)} -> (bf16[120,16]{0,1:T(8,128)(2,1)S(1)}, s32[120,16]{0,1:T(8,128)S(1)})` |
| 4 | `multiply_reduce_fusion` (DFlash `fc`) | `multiply_reduce_fusion` | `/usr/local/lib/python3.12/site-packages/vllm/model_executor/layers/utils.py:91` | 180.00 | `multiply_reduce_fusion` | convolution (`bf16[128,33280]×[6656,33280]`), rms_norm sum-sq | — |
| 5 | `fusion.510..518` (5L Draft Gate+Up BF16) | `fusion.514` | `/usr/local/lib/python3.12/site-packages/vllm/model_executor/layers/utils.py:91` | 117.50 | `fusion.514` | convolution (`bf16[128,6656]×[19968,6656]`) | — |
| 6 | `iota_reduce_fusion` (Rej Sampler argmax) | `iota_reduce_fusion` | `/dev/shm/vllm_torchtpu_dflash2_src/vllm_torchtpu/layers/adapter/sample/rejection_sampler.py:300` | 84.80 | `iota_reduce_fusion` | iota, argmax reduce (`bf16[128,202048]`) | — |
| 7 | `fusion.105..113` (5L Draft MLP Down BF16) | `fusion.105` | `/usr/local/lib/python3.12/site-packages/vllm/model_executor/layers/utils.py:91` | 56.74 | `fusion.105` | silu_and_mul, convolution (`bf16[128,19968]×[6656,9984]`) | — |
| 8 | `fusion.*` (52L Target FP8 Gate+Up) | `fusion.80` | `/dev/shm/vllm_torchtpu_dflash2_src/vllm_torchtpu/kernels/quantized_matmul/util.py:92` | 43.71 | `fusion.80` | FP8 W8A8 conv (`f8e4m3fn[128,6656]×[6656,19968]`), scale mul | — |
| 9 | `RPAm-p_128-bq_64_64-bkv_2048_512-sw_2048` (39L Target SWA) | `custom-call` (`tpu_custom_call`) | `/dev/shm/vllm_torchtpu_dflash2_src/vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925` | 20.26 | `null` | `[]` | `s32[64]{0}, s32[65536]{0}, s32[65]{0}, s32[3]{0}, s32[3]{0}, s32[4]{0}, s32[6]{0}, bf16[1,128,8,2,128]{4,3,2,1,0}, f8e4m3fn[128,1,4,128]{3,2,1,0}, f8e4m3fn[188716,128,1,4,128]{4,3,2,1,0} -> (bf16[1,128,8,2,128]{4,3,2,1,0:T(2,128)(2,1)}, f8e4m3fn[188716,128,1,4,128]{4,3,2,1,0:T(4,128)(4,1)})` |
| 10 | `RPAm-p_128-bq_64_64-bkv_2048_512` (13L Target Full) | `custom-call` (`tpu_custom_call`) | `/dev/shm/vllm_torchtpu_dflash2_src/vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925` | 18.21 | `null` | `[]` | Same shapes as Row 9 (no sliding window) |
| 11 | `RPAd-p_128-bq_1_1-bkv_1024_512-sw_2048` (39L Dead Idle) | `custom-call` (`tpu_custom_call`) | `/dev/shm/vllm_torchtpu_dflash2_src/vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925` | 5.11 | `null` | `[]` | Same shapes as Row 9 (`0` decode tokens) |
| 12 | `RPAm-p_128-bq_64_64-bkv_2048_512-sw_2048` (5L DFlash Ctx KV) | `custom-call` (`tpu_custom_call`) | `/dev/shm/vllm_torchtpu_dflash2_src/vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925` | 16.58 | `null` | `[]` | `s32[64]{0}, s32[65536]{0}, s32[65]{0}, s32[3]{0}, s32[3]{0}, s32[4]{0}, s32[6]{0}, bf16[4,128,2,2,128]{4,3,2,1,0}, f8e4m3fn[128,2,4,128]{3,2,1,0}, f8e4m3fn[94358,128,2,4,128]{4,3,2,1,0} -> (bf16[4,128,2,2,128]{4,3,2,1,0:T(2,128)(2,1)}, f8e4m3fn[94358,128,2,4,128]{4,3,2,1,0:T(4,128)(4,1)})` |
| 13 | `RPAp-p_128-bq_64_64-bkv_2048_512-sw_2048` (5L Draft Attn) | `custom-call` (`tpu_custom_call`) | `/dev/shm/vllm_torchtpu_dflash2_src/vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925` | 10.26 | `null` | `[]` | `s32[8]{0}, s32[8192]{0}, s32[9]{0}, s32[3]{0}, s32[3]{0}, s32[4]{0}, s32[6]{0}, bf16[4,128,2,2,128]{4,3,2,1,0}, f8e4m3fn[128,2,4,128]{3,2,1,0}, f8e4m3fn[94358,128,2,4,128]{4,3,2,1,0} -> (bf16[4,128,2,2,128]{4,3,2,1,0:T(2,128)(2,1)}, f8e4m3fn[94358,128,2,4,128]{4,3,2,1,0:T(4,128)(4,1)})` |

### 8.3 `prefill_8k` (`T=8192` Chunk 0) — Top Ops & Custom-Call Families

| # | Trace Name | HLO Op | Source (`file:line`) | Per-Call (µs) | Fusion | Fused With | Verbatim Call Shapes (`operands -> outputs`) |
| :-: | :--- | :--- | :--- | ---: | :--- | :--- | :--- |
| 1 | `fusion` (DFlash `fc` `8192×33280`) | `fusion` | `/usr/local/lib/python3.12/site-packages/vllm/model_executor/layers/utils.py:91` | **3,678.0** | `fusion` | convolution (`bf16[8192,33280]×[6656,33280]`) | — |
| 2 | `RPAm-p_128-bq_512_256-bkv_2048_512-sw_2048` (5L DFlash Ctx KV — DEAD OUTPUT!) | `custom-call` (`tpu_custom_call`) | `/dev/shm/vllm_torchtpu_dflash2_src/vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925` | **1,146.0** | `null` | `[]` | `s32[64]{0}, s32[65536]{0}, s32[65]{0}, s32[3]{0}, s32[3]{0}, s32[4]{0}, s32[6]{0}, bf16[4,8192,2,2,128]{4,3,2,1,0}, f8e4m3fn[8192,2,4,128]{3,2,1,0}, f8e4m3fn[94358,128,2,4,128]{4,3,2,1,0} -> (bf16[4,8192,2,2,128]{4,3,2,1,0:T(2,128)(2,1)}, f8e4m3fn[94358,128,2,4,128]{4,3,2,1,0:T(4,128)(4,1)})` |
| 3 | `RPAm-p_128-bq_128_64-bkv_2048_512` (13L Target Full) | `custom-call` (`tpu_custom_call`) | `/dev/shm/vllm_torchtpu_dflash2_src/vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925` | 1,119.5 | `null` | `[]` | `s32[64]{0}, s32[65536]{0}, s32[65]{0}, s32[3]{0}, s32[3]{0}, s32[4]{0}, s32[6]{0}, bf16[1,8192,8,2,128]{4,3,2,1,0}, f8e4m3fn[8192,1,4,128]{3,2,1,0}, f8e4m3fn[188716,128,1,4,128]{4,3,2,1,0} -> (bf16[1,8192,8,2,128]{4,3,2,1,0:T(2,128)(2,1)}, f8e4m3fn[188716,128,1,4,128]{4,3,2,1,0:T(4,128)(4,1)})` |
| 4 | `fusion.*` (52L Target FP8 Gate+Up) | `fusion.80` | `/dev/shm/vllm_torchtpu_dflash2_src/vllm_torchtpu/kernels/quantized_matmul/util.py:92` | 1,027.0 | `fusion.80` | FP8 W8A8 conv (`f8e4m3fn[8192,6656]×[6656,19968]`), scale mul | — |
| 5 | `RPAm-p_128-bq_128_64-bkv_2048_512-sw_2048` (39L Target SWA) | `custom-call` (`tpu_custom_call`) | `/dev/shm/vllm_torchtpu_dflash2_src/vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925` | 910.8 | `null` | `[]` | Same shapes as Row 3 (with `sw_2048`) |
| 6 | `fusion.*` (52L Target FP8 MLP Down) | `fusion.106` | `/dev/shm/vllm_torchtpu_dflash2_src/vllm_torchtpu/kernels/quantized_matmul/util.py:92` | 556.1 | `fusion.106` | FP8 W8A8 conv (`f8e4m3fn[8192,9984]×[9984,6656]`), residual add | — |

---

## 9. Raw Tool Artifact Index

All raw XProf outputs (`xprof 2.24.4`) are archived under `<tpu-agent-suite-artifacts>/tpu-diagnostics/muse_glimmer_fp8_dflash2_k15_8x_tp2_bkv1024/`:
- `decode_c1_natural/`, `decode_c8_natural/`, `prefill_8k/`: `get_overview_rank0.json`, `get_kpi_metrics_rank0.json`, `get_roofline_model_rank0.json`, `get_memory_profile_rank0.json`, `get_peak_allocations_rank0.json`, `get_utilization_viewer_rank0.json`, `get_llo_analysis_rank0.json`, `get_top_hlo_ops_rank0.json`, `get_hlo_stats_rank0.json`, `analyze_async_overlap_rank0.json`, `events_db_info_rank{0,1}.json`, `q_xla_modules_summary.json`, `q_all_modules_tpu{0,1}.json`, `q_nontarget_all_ops.json`, `q_target_ops_grouped.json`, `q_barriers.json`, `q_host_rank{0,1}_top.json`, `hlo_nb_*.{txt,json}`.
- `run3_baseline/{decode_c1,decode_c64,prefill_32k}/`: re-verified `get_kpi_metrics.json`, `get_memory_profile.json`, `get_roofline_model.json`, `get_utilization_viewer.json`, `events_db_info.json`.

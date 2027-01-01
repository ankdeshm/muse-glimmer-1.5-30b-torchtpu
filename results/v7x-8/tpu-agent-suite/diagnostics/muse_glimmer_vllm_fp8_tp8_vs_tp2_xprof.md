# XProf Diagnostic Report: `meta-models/Muse-Glimmer-1.5-30B` `2×TP=8` Online FP8 (1M Context, `bkv=1024`) vs. `8×TP=2` Online FP8 (512K Context, `bkv=1024`) on Cloud TPU `v7x-8`

**Profiler:** `xprof 2.24.4` (offline read of existing `.xplane.pb` captures, `captured=false`, zero TPU jobs submitted)  
**Model:** `meta-models/Muse-Glimmer-1.5-30B` (`--language-model-only`, 52 dense GQA-16:1 layers = 39 SWA `window=2048` + 13 Full NoPE, `D=6656`, `D_ff=19968`, `32 Q / 2 KV heads`, `head_dim=128`, `vocab=202048`, `o_gate` per attention layer)  
**Target Deployment (`2×TP=8`, 1M Context):** `vllm-torchtpu`, 1 replica per 4-chip host (`8` TensorCores/replica, `2` replicas on `v7x-8` = `8` chips / `16` TensorCores total):  
`vllm serve meta-models/Muse-Glimmer-1.5-30B --trust-remote-code --language-model-only --tensor-parallel-size 8 --kv-cache-dtype fp8 --max-model-len 1048576 --max-num-batched-tokens 16384 --max-num-seqs 64 --gpu-memory-utilization 0.85 --enable-prefix-caching` with `REQUANTIZE_WEIGHT_DTYPE=fp8` and `TPU_RPA_GLOBAL_DECODE_BKV=1024`  
**Comparison Baseline (`8×TP=2`, 512K Context):** `vllm-torchtpu`, 4 replicas per 4-chip host (`2` TensorCores = 1 chip per replica, `8` replicas on `v7x-8`), Online FP8 (`self_attn,mlp`) + `bkv=1024`, `--kv-cache-dtype fp8`, `--max-model-len 524288`, `decode_c1` trace.

> **Measured vs. Inferred / Modelled Discipline:** Every op latency, module wall time, HLO instruction/emitter attribute, tensor shape, HBM allocation, and hardware counter below is **measured directly** from the two XProf traces via `xprof 2.24.4` (cross-checked against the raw benchmark JSONs under `results/v7x-8/`). Root-cause diagnoses, active-window counter rescaling, bottleneck rankings, and optimization headroom projections (including TP=8 + DFlash-2 speculative decoding and TP=4 alternatives) are explicitly labeled **inferred** or **modelled**.

---

## 1. Executive Summary & Headline Findings

### 1.1 Factual Reconciliation Against Raw Benchmark JSONs [Measured]

Before diagnosing why `4×` higher aggregate HBM weight bandwidth under `TP=8` does not deliver `4×` single-user decode speedup, cross-checking the raw benchmark JSONs under `results/v7x-8/` resolves an important baseline discrepancy in the request:

| Benchmark Configuration (Raw JSONs) | Workload (`ISL/OSL`, `c`) | Output tok/s (Fleet) | Per-User tok/s | TPOT p50 (ms) | ITL p50 (ms) | TTFT p50 (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `8×TP=2` Online FP8 (`512K`, `bkv=1024`) | `128 / 128`, `c=1` | `160.23` | `162.87` | **`6.14`** | `6.14` | `18.14` |
| `8×TP=2` Online FP8 (`512K`, `bkv=1024`) | `512 / 256`, `c=1` | `159.20` | `162.20` | **`6.17`** | `6.16` | `35.65` |
| `8×TP=2` Online FP8 (`512K`, `bkv=1024`) | `1K / 512`, `c=1` | `158.56` | `161.49` | **`6.19`** | `6.19` | `64.51` |
| `2×TP=8` Online FP8 (`1M`, `bkv=1024`) | `128 / 128`, `c=1` | **`236.97`** | **`243.51`** | **`4.11`** | **`4.07`** | `17.82` |
| `2×TP=8` Online FP8 (`1M`, `bkv=1024`) | `512 / 256`, `c=1` | **`233.89`** | **`241.61`** | **`4.14`** | **`4.09`** | **`38.96`** |
| `2×TP=8` Online FP8 (`1M`, `bkv=1024`) | `1K / 512`, `c=1` | **`236.90`** | **`240.90`** | **`4.15`** | **`4.12`** | `40.48` |
| `2×TP=8` Online FP8 (`1M`, `bkv=1024`) *(note)* | `128 / 128`, **`c=16`** | `3,314.66` | `224.12` | **`4.46`** | `4.34` | `45.95` |

- **Benchmark Discrepancy Note [Measured]:** The `224 tok/s, 4.46 ms TPOT` (`+5.8%`) figure cited in the prompt comes from `2×TP=8` at **`c=16`** (`results/v7x-8/vllm_fp8_2x_tp8_1m_bkv1024/isl128_osl128_c16.json`: `224.12 tok/s/user`, `4.46 ms` TPOT), **not** from `8×TP=2` at `c=1`. Comparing `c=1` direct matched, `8×TP=2` (`160.23 tok/s`, `6.14 ms` TPOT at `128/128`; `159.20 tok/s`, `6.17 ms` TPOT at `512/256`) to `2×TP=8` (`236.97 tok/s`, `4.11 ms` TPOT at `128/128`; `233.89 tok/s`, `4.14 ms` TPOT at `512/256`) yields a **`+47.9%` output-throughput / `+49.5%` per-user speedup (`-33.1%` TPOT, `1.494×`)** at `128/128` and **`+46.9%` / `+49.0%` (`-32.9%` TPOT, `1.490×`)** at `512/256` — still only **37.3% of naive `4.0×` weight-HBM scaling**.
- **Exact XProf Step-Time Reconciliation [Measured]:** Both traces reconcile unprofiled `512 ISL` `c=1` ITL/TPOT to `<0.05 ms`:
  - **`8×TP=2` steady decode step (`T=16`):** **`6.169 ms`** wall (`6.141 ms` active across 5 XLA modules + `0.028 ms` PJRT launch gaps) vs. `6.16 ms` ITL / `6.17 ms` TPOT measured unprofiled.
  - **`2×TP=8` uncontended decode step (`T=16`):** **`4.094 ms`** wall (`4.056 ms` active across 5 XLA modules + `0.038 ms` PJRT launch gaps) vs. `4.09 ms` ITL / `4.14 ms` TPOT measured unprofiled (`4.07 ms` ITL / `4.11 ms` TPOT at `128/128`).
  - **Net XProf uncontended decode speedup (`TP=2 → TP=8`):** **`6.169 ms → 4.094 ms` (`-2.075 ms/step`, `-33.6%`, `1.507×`)**.

### 1.2 Why `4×` HBM Weight Bandwidth Yields Only `1.50×` Decode Speedup [Measured + Inferred]

1. **The `4×` HBM weight bandwidth *actually delivered* a `3.58×` GEMM speedup (`-3.244 ms/step`) [Measured]:**
   - Across all 260 decoder FP8 linear projections (52 layers) plus the BF16 LM Head, total weight-bound GEMM time collapsed **`3.58×`** from **`4.500 ms`** (`72.9%` of TP=2 step) down to **`1.256 ms`** (`30.7%` of TP=8 step), saving **`-3.244 ms/step`**.
   - Per-TC model weights shrank **`3.93×`** (`14.22 GiB → 3.62 GiB/TC` excl. RoPE table; `qkv_proj` shrinks `3.0×` rather than `4.0×` because Muse-Glimmer has only `2` KV heads, forcing `1 K + 1 V` replication per TC at `TP=8`).
2. **Synchronous `TP=8` ICI Collectives Ate Back `+1.205 ms/step` (`3.78×` Slower, Now `#1` at `40.0%` of Decode Step) [Measured]:**
   - Every decode step executes **105 synchronous `distributed_all_reduce` ops** (`1` VocabParallelEmbedding + `52` Attention `o_proj` + `52` MLP `down_proj`, each `bf16[16,6656]` = `208 KiB` in VMEM `S(1)`) plus **1 synchronous `distributed_all_gather_into_tensor`** in LM Head (`bf16[64,25256]`) = **106 blocking collectives/step** and **zero `reduce-scatter` ops**.
   - Moving from intra-chip `TP=2` (`StrategyRing`, 1 phase, 2 cores on 1 chip, `0.0%` ICI) to 4-chip `TP=8` (`StrategyND`, 2 phases across a `2×2` chip mesh × 2 cores/chip with sync flags) inflated every `all-reduce` **`3.78×`** from **`4.09 µs → 15.43 µs`** (`0.429 ms → 1.620 ms`, **`+1.191 ms/step`**) and LM Head `all-gather` **`4.50×`** from **`4.14 µs → 18.63 µs`** (`+0.014 ms/step`).
   - Hardware counters prove `TP=8` decode collectives are **latency-bound, not ICI-bandwidth-bound**: `ICI (Read/Write)` sits at only `0.30%/0.30%` capture-wide (~`3.0%` over the active traffic span) while `all-reduce + all-gather` consume **`40.02%`** of the uncontended decode step (`41.93%` of the 52-layer forward pass).
3. **Amdahl-Invariant Fixed-Latency Floor (`1.06 ms`, `25.8%` of TP=8 Step) Barely Budged (`-0.100 ms` total) + Exposed VMEM Prefetch (`+0.062 ms`) [Measured]:**
   - **Pallas RPA Attention (`0.421 ms`, `10.28%`) scaled `1.00×` (zero speedup):** 39 SWA `RPAd` (`200.7 vs 200.9 µs`, `5.15 µs/L`), 13 Full `RPAd` (`66.7 vs 66.7 µs`, `5.13 µs/L`), and **52 dead `RPAm` launches** (`153.3 vs 153.5 µs`, `2.95 µs/L` on pure decode steps!) hit an identical Pallas launch/VMEM-loop floor despite Q-head sharding `16 → 4` and KV page doubling `p_256 → p_512`.
   - **Unsharded / launch-floor ops (`0.557 ms`, `13.61%`) scaled only `1.18×` (`-0.100 ms`):** online FP8 activation quantization + SwiGLU (`205.2 vs 245.4 µs`, `624` ops/step on mostly replicated `[16,6656]` states), RMSNorm + QK-Norm (`147.3 vs 156.4 µs`, `1,045` ops/step), RoPE + attention prep + output gate reshapes (`130.3 vs 180.9 µs`), KV FP8 quant/packing (`51.3 vs 50.9 µs`), embedding/misc (`11.6 vs 12.4 µs`), plus LM head post-gather ops (`11.5 vs 10.9 µs`).
   - **Async VMEM weight prefetch reversal (`+0.062 ms`):** Shrinking `MLP_down_proj` to `15.84 MiB` (`f8e4m3fn[2496,6656]`) let XLA MSA prefetch it into VMEM `S(1)` via four `4 MiB` `slice-start/done` DMAs (`MLP_down_proj` dropped `10.96×` from `1,151.7 → 105.1 µs` at `8,357 GB/s`!), but `MLP_gate_up` (`13.18 µs`) is now too short to hide all DMA latency, exposing **`139.25 µs` (`3.40%`)** of `slice-done/start` wait (vs. `78.45 µs` `copy-done/start` on TP=2) while evicting `Attn_o_proj` (`3.25 MiB`) back to HBM `S(0)` (`1.69 → 2.51 µs/L`).
4. **Profiler-Induced Host Gap vs. Production Host Gap [Measured + Inferred]:**
   - Inside the `TP=8` XProf capture, `get_overview` reports **`80.7%` duty cycle (`18.2%` IDLE)** and `step_wall_us p50 = 4.816 ms` (`+0.72 ms` above uncontended `4.094 ms`), with `TPU:1` sitting inside `barrier-cores` for **`646.0 µs` p50** (`83.47 ms` total) waiting for `TPU:0` (which launches **`+635.8 µs` p50 later** in `122/126` decode steps).
   - Host CPU traces (`cpu:0` on `rank0` and `rank1`, `4.49M` / `4.52M` events) prove this `0.72 ms` gap is a **`torch.profiler` Python-tracer capture artifact**: full Python-frame tracing inflates `rank0`'s `execute_model` (`3.68 ms`) + `enqueue_output` / `sample_tokens` (`~1.1 ms`) to `~4.8 ms/step`, which was hidden behind TP=2's `6.17 ms` step (`96.5%` duty cycle) but exceeds TP=8's `4.06 ms` device step. Because unprofiled `isl512_osl256_c1` runs at **`4.09 ms` ITL / `4.14 ms` TPOT** (`4.07 / 4.11 ms` at `128/128`), the **true unprofiled production host gap is only `~0.04–0.08 ms/step` (`1–2%`, `~98–99%` duty cycle)**.
5. **Short-Prefill `T=1024` Regression & 1M-Context `bkv=1024` Loop-Tax Cliff [Measured]:**
   - In the captured `T=1024` (`512 ISL`) prefill steps, **`TP=8` (`28.50 ms`) is `7.1%` SLOWER than `TP=2` (`26.60 ms`)**, directly reconciling `isl512_osl256_c1` TTFT (`38.96 ms` on TP=8 vs. `35.65 ms` on TP=2): 105× synchronous TensorCore `all-reduce(bf16[1024,6656])` (`13.63 MB`, `UniDirectionNDRingStrategy`, `0.0%` SparseCore offload) explodes **`5.06×`** from `3.41 ms` (`32.44 µs/call`, `840 GB/s`) to **`17.24 ms` (`164.21 µs/call`, `166 GB/s`, `60.49%` of prefill!)**, erasing the `2.95×` GEMM speedup (`13.25 → 4.50 ms`).
   - At long context (`128K → 1M`), `TP=8` unlocks **`76.31 GiB/TC`** of FP8 KV cache (`24,043` pages × `p_512`, `+15.94%` token capacity/TC over TP=2's `65.82 GiB/TC` via `-10.60 GiB/TC` smaller weights), cutting cold `512K` TTFT `2.49×` (`68.37 s → 27.44 s`, `hit=0.0`; `3.89×` / `17.56 s` was `50%` prefix-cached). However, global `TPU_RPA_GLOBAL_DECODE_BKV=1024` still forces all 13 Full layers through 1,024 tiny `1K` VMEM tiles at `1M` context, adding **`+10.85 ms/step`** (`4.07 → 14.92 ms` ITL, `~0.82–0.86 µs/1K-tile/layer`, `73%` of 1M decode latency!) — the exact same loop tax measured on `TP=2`.

---

## 2. Trace Provenance, Coverage & Cost-Model Visibility

### 2.1 Traces Analyzed (`xprof 2.24.4`, Offline Read)

| Trace Label | Relative Path | Files & Sizes | Captured Workload (`events_db`) | Read Time | Active Device Span (`TPU:0`) |
| :--- | :--- | :--- | :--- | ---: | ---: |
| `Muse-Glimmer TP=8 FP8 1M c=1` | `results/v7x-8/xprof/vllm_fp8_2x_tp8_1m_bkv1024/` | `rank0` (`225.3 MB`, `TPU:0`+`TPU:1`+`cpu:0`), `rank1` (`75.8 MB`, `cpu:0` only) | `2` requests (`512 ISL / 64 OSL`, `c=1`): `2` × `T=1024` prefill (`29.17 ms`) + `126` × `T=16` decode (`2 × 63` steps) | `87.1 s` | `689.93 ms` (`4.988–5.678 s` inside `6.987 s` capture) |
| `Muse-Glimmer TP=2 FP8 512K c=1` | `results/v7x-8/xprof/vllm_fp8_8x_tp2_bkv1024/decode_c1/` | `rank0_decode_c1.xplane.pb` (`313.3 MB`, `TPU:0`+`TPU:1`+`cpu:0`) + `.hlo_proto.pb` | `1` × `T=1024` prefill (`26.78 ms`) + `278` × `T=16` decode steps | `67.7 s` | `1,794.43 ms` (`0.055–1.850 s`; `6.33 s` trace-buffer drop after) |

### 2.2 Device Coverage & Op Event Counts [Measured]

| Trace | Devices Traced | Devices With XLA Op Events | `TPU:0` XLA Op Count (excl. counters) | `TPU:1` XLA Op Count (excl. counters) | SparseCore Ops | Coverage & Rank-Scope Caveat |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| `TP=8 FP8 1M c=1` | `TPU:0`, `TPU:1`, `cpu:0 (rank0)`, `cpu:0 (rank1)` | `TPU:0`, `TPU:1` | **`544,766`** (`565.36 ms` self) | **`544,766`** (`565.16 ms` self) | `0` (`0.0%` SC issue) | **Covers `2 / 8` TensorCores of TP=8 replica 0 (`1 / 4` chips; `2 / 16` slice TCs).** Chips 1–3 (`TPU:2..7`) and replica 1 are untraced (standard single-worker vLLM capture). Symmetric op counts across `TPU:0`/`TPU:1`; cross-rank stragglers on ranks 2–7 would surface only as `barrier-cores` or collective wait on `TPU:0`/`TPU:1`. `rank1` file carries host `cpu:0` (`4,522,033` events, `0` TPU planes). |
| `TP=2 FP8 512K c=1` | `TPU:0`, `TPU:1`, `cpu:0 (rank0)` | `TPU:0`, `TPU:1` | **`1,172,604`** (`1,725.18 ms` self) | **`1,172,604`** (`1,725.03 ms` self) | `0` (`0.0%` SC issue) | **Covers `2 / 2` TensorCores (`100%`) of TP=2 replica 0 (`2 / 16` slice TCs; independent DP replicas 1–7 untraced).** Symmetric op counts across `TPU:0`/`TPU:1`. |

*(Verified via DuckDB over `Events` `WHERE category = 'XLA Ops'`: `0` `VF_CHIP_*` or `*COUNTER*` rows present in `XLA Ops` on either trace.)*

### 2.3 Headline KPIs, Hardware Counters & What the Cost Model Cannot See [Measured]

| Metric (Tool) | `TP=8 FP8 1M c=1` (`rank0`) | `TP=2 FP8 512K c=1` (`rank0`) | Interpretation & Caveats |
| :--- | ---: | ---: | :--- |
| `step_time_ms` (`get_kpi_metrics`) | `"0.00"` | `"0.00"` | Inference trace emits no XProf step markers; use `events_db` module period (`4.094 ms` uncontended / `4.816 ms` in-capture on TP=8 vs. `6.169 ms` on TP=2). |
| `duty_cycle_percent` (`get_kpi_metrics`) | **`80.7%`** (`18.2%` IDLE) | **`96.5%`** (`3.8%` IDLE) | TP=8 capture depressed by `~0.72 ms/step` `torch.profiler` Python-tracer host delay on `rank0` + `15.96 ms` inter-request pause; unprofiled `c=1` runs `~98–99%` duty. |
| `roofline_utilization` / `hbm_bw_utilization_percent` (`get_roofline_model`, `get_kpi_metrics`) | **`18.80%`** (`645.35 GiB/s`, `HBM` bound, OI `14.33` / b_OI `29.04` vs ridge `279.09`) | **`59.27%`** (`2,034.72 GiB/s`, `HBM` bound, OI `13.45` / b_OI `29.40` vs ridge `279.09`) | **Strict lower bound (`flops_provenance: "opaque_custom_call"`):** excludes Pallas `RPAd`/`RPAm` custom calls (`8.22%` TP=8, `6.74%` TP=2). Peak HBM `3,433.0 GiB/s` (`3,686.16 GB/s`), peak BF16 compute `1,028,750 GFLOP/s`. |
| `compute_efficiency_percent` (`get_kpi_metrics`) | **`1.96%`** | **`4.02%`** | Cost-model FLOP rate (not HW MXU); lower bound due to opaque custom calls. |
| `mxu_utilization_percent` (`get_kpi_metrics`) | `null` (`unavailable`) | `null` (`unavailable`) | Unreduced in overview table; HW counters are present in `get_utilization_viewer`. |
| HW `Avg MXU Busy` (`get_utilization_viewer`, whole capture) | `0.29%` (`0.28%` FP8 + `0.01%` BF16 = **`96.2%` FP8** via `get_kernel_utilization`) | **`4.84%`** (`4.70%` FP8 + `0.14%` BF16 = **`97.1%` FP8**) | **TP=8 capture-window dilution:** `cpu:0` spans `6,986.6 ms` while `TPU:0` is active only `689.9 ms` (`10.13×` span dilution / `12.36×` compute dilution). Inferred active-span MXU ≈ `2.94%` (`~3.58%` active-compute). |
| HW `HBM Rd+Wr - core 0` (`get_utilization_viewer`, whole capture) | `1.86%` (`97.94%` read; **inferred active-span `~18.8%`**, matching roofline `18.80%`!) | **`38.09%`** (`99.59%` read) | `1.86% × 10.13 = 18.84%`, cross-checking `get_roofline_model`'s `18.80%` to `0.04 pp`! |
| HW `ICI (Read)` / `ICI (Write)` (`get_utilization_viewer`, whole capture) | **`0.30% / 0.30%`** (**inferred active-span `~3.04% / 3.04%`**) | **`0.0% / 0.0%`** | Proves `TP=2` is 100% intra-chip (zero ICI) and `TP=8` decode `all-reduce` uses only ~3% of peak ICI BW (latency-bound!). |
| HW `Vector ALUs` / `VPU` / `Scalar Unit` (`get_utilization_viewer`) | `0.28% / 0.19% / 0.20%` (inferred active-span `~2.8% / 1.9% / 2.0%`) | `1.75% / 1.25% / 0.86%` | Low VPU pressure at `c=1` `bkv=1024`. |
| HW `TEC Scalar Issue` / `SC Vector Issue` (`get_utilization_viewer`) | **`0.0% / 0.0%`** | **`0.0% / 0.0%`** | Zero SparseCore offload in both `T=16` decode and `T=1024` prefill! |
| `peak_memory_usage_gib` (`get_memory_profile`) | **`84.08 GiB`** (`83.14` heap + `0.95` stack; `10.66 GiB` free / `94.74 GiB` cap) | **`81.58 GiB`** (`80.72` heap + `0.86` stack; `13.15 GiB` free / `94.74 GiB` cap) | TP=8 shifts `-10.60 GiB/TC` from weights into `+10.49 GiB/TC` more FP8 KV pool (`65.82 → 76.31 GiB/TC`). |
| `get_llo_analysis` status | `UNAVAILABLE` (`LLO_DATA_ABSENT`) | `UNAVAILABLE` (`LLO_DATA_ABSENT`) | Neither run set `LIBTPU_INIT_ARGS="--xla_xprof_register_llo_debug_info=true"`. Pallas `RPAd`/`RPAm` custom calls are reported as accurately timed opaque blocks. |

---

## 3. Exact 100%-Accounting Per-Step Decode Breakdown (`TP=8` vs. `TP=2`)

### 3.1 Whole-Step Module-by-Module Budget (`T=16` Decode, `TPU:0`, `events_db`) [Measured]

| Decode Step Component (XLA Module / Gap) | `TP=2 FP8` (µs/step) | `TP=2` Share | `TP=8 FP8` Uncontended (µs/step) | `TP=8` Uncont. Share | `TP=8` In-Capture p50 (µs/step) | Delta (`TP=8` Uncont. vs `TP=2`) | Speedup (`TP=2 / TP=8`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **52-Layer Forward Pass** (`tt_jit_ir_ops_...`) — XLA Ops self-time | `5,609.40` | `90.92%` | **`3,863.35`** | **`94.37%`** | `3,863.35` | `-1,746.05` | `1.452×` |
| ↳ Module internal prolog/epilog (`XLA Modules - XLA Ops`) | `31.80` | `0.52%` | `20.68` | `0.51%` | `20.68` | `-11.12` | `1.538×` |
| ↳ In-capture `barrier-cores` skew (`TPU:0` / `TPU:1` p50) | `0.00` *(0.3)* | `0.00%` | `0.00` *(uncont.)* | `0.00%` | `0.1` (`TPU:0`) / `646.0` (`TPU:1`) | `0.00` | — |
| **LM Head** (`compute_logits_mul`, `B=8` bucket) | `481.70` | `7.81%` | **`153.59`** | **`3.75%`** | `153.59` | **`-328.11`** | **`3.136×`** |
| **Sampler** (`sample_from_logits_argmax`) | `9.04` | `0.15%` | `9.02` | `0.22%` | `9.02` | `-0.02` | `1.002×` |
| **Placeholder Token Scatter** (`_substitute_placeholder_token`) | `5.54` | `0.09%` | `5.53` | `0.14%` | `5.53` | `-0.01` | `1.002×` |
| **Attention Metadata** (`_staged_walk_products`) | `3.53` | `0.06%` | `3.43` | `0.08%` | `3.43` | `-0.10` | `1.029×` |
| **Total Active TPU Device Time (All 5 Modules)** | **`6,141.01`** | **`99.54%`** | **`4,055.60`** | **`99.07%`** | **`4,055.60`** *(excl. barrier)* | **`-2,085.41`** | **`1.514×`** |
| **Inter-Module PJRT Launch Gaps (5 transitions, uncontended)** | `28.35` | `0.46%` | `38.13` | `0.93%` | `708.17` *(incl. `679.6 µs` r0 stall)* | `+9.78` | `0.744×` |
| **Total Decode Step Wall Time** | **`6,169.36`** *(p50 `6,169.5`)* | **`100.00%`** | **`4,093.73`** | **`100.00%`** | **`4,815.60`** *(capture p50)* | **`-2,075.63`** | **`1.507×`** |
| *Unprofiled Benchmark Reconciliation (`isl512_osl256_c1` ITL / TPOT p50)* | *`6,160 / 6,170`* | — | *`4,090 / 4,140`* | — | *`4,070 / 4,110` (`128/128`)* | *`-2,070 / -2,030`* | *`1.506× / 1.490×`* |

### 3.2 Complete 100%-Accounting Op-Category Breakdown (52L Forward + LM Head + Small Modules + Gaps) [Measured]

Every single XLA op across `TPU:0` (`126` decode steps on TP=8, `278` decode steps on TP=2) is accounted for below with zero overlap and zero dropped categories:

| Category | `TP=2` (µs/step) | `TP=2` (% of `6.169 ms`) | `TP=8` (µs/step) | `TP=8` (% of `4.094 ms`) | Delta (µs) | Scaling (`TP=2/TP=8`) | Exact Shapes, Counts & Achieved BW |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **1. TP Collectives (All-Reduce + All-Gather)** | **`433.19`** | **`7.02%`** | **`1,638.47`** | **`40.02%`** | **`+1,205.28`** | **`0.264×` (`3.78×` slower!)** | **Zero `reduce-scatter`.** `105×` `all-reduce` + `1×` LM `all-gather`, 100% blocking. |
| ↳ `105×` `distributed_all_reduce` (`1` Embed + `52` Attn + `52` MLP) | `429.05` | `6.95%` | **`1,619.84`** | **`39.57%`** | **`+1,190.79`** | `0.265×` (`3.78×` slower) | `bf16[16,6656]` (`208 KiB` S(1)): `4.09 → 15.43 µs/call` (`28 GB/s` XLA bytes/s). |
| ↳ `1×` LM Head `distributed_all_gather_into_tensor.2` | `4.14` | `0.07%` | **`18.63`** | **`0.46%`** | `+14.49` | `0.222×` (`4.50×` slower) | `bf16[8,101024]→[16,101024]` (`4.14 µs`) vs `bf16[8,25256]→[64,25256]` (`18.63 µs`). |
| **2. Dense FP8 GEMMs (260 matmuls, 52L, `util.py:92`)** | **`4,033.25`** | **`65.38%`** | **`1,134.64`** | **`27.72%`** | **`-2,898.61`** | **`3.555×` faster** | Native FP8 MXU (`96.2%` TP=8, `97.1%` TP=2); fused dequant + scale + convert. |
| ↳ `52×` MLP `gate_up_proj` | `2,277.87` | `36.92%` | `685.47` | `16.74%` | `-1,592.40` | `3.323×` | `[16,6656]×[6656,19968]` (`43.81 µs`, `3,053 GB/s`) → `[6656,4992]` (`13.18 µs`, `2,542 GB/s`). |
| ↳ `52×` MLP `down_proj` | `1,151.67` | `18.67%` | **`105.12`** | **`2.57%`** | `-1,046.55` | **`10.956×` (VMEM!)** | `[9984,6656]` HBM (`22.15 µs`, `3,019 GB/s`) → `[2496,6656]` **VMEM S(1)** (`2.02 µs`, `8,357 GB/s`). |
| ↳ `52×` Attn `o_gate` (fused w/ `sigmoid`+`mul`) | `364.54` | `5.91%` | `133.24` | `3.25%` | `-231.30` | `2.736×` | `[6656,2048]` (`7.01 µs`, `1,980 GB/s`) → `[6656,512]` (`2.56 µs`, `1,385 GB/s`). |
| ↳ `52×` Attn `o_proj` | `87.74` | `1.42%` | **`130.39`** | **`3.19%`** | **`+42.65`** | **`0.673×` (evicted!)** | `[2048,6656]` **VMEM S(1)** (`1.69 µs`, `8,240 GB/s`) → `[512,6656]` **HBM S(0)** (`2.51 µs`, `1,458 GB/s`). |
| ↳ `52×` Attn `qkv_proj` | `151.43` | `2.45%` | `80.42` | `1.96%` | `-71.01` | `1.883×` | `[6656,2304]` (`2.91 µs`, `5,331 GB/s`) → `[6656,768]` (`1.55 µs`, `3,392 GB/s`; `3×` smaller due to KV repl.). |
| **3. BF16 LM Head GEMM (`utils.py:91`)** | **`466.33`** | **`7.56%`** | **`121.01`** | **`2.96%`** | **`-345.32`** | **`3.854×` faster** | `bf16[8,6656]×[101024,6656]` (`2,888 GB/s`) → `×[25256,6656]` (`2,783 GB/s`). |
| **4. Async VMEM Weight Prefetch Stalls (`slice` + `copy`)** | **`80.08`** | **`1.30%`** | **`142.51`** | **`3.48%`** | **`+62.43`** | **`0.562×` (`1.78×` slower)** | TP=2: `78.45 µs` `copy-done/start` + `1.63 µs` `slice`. TP=8: **`139.25 µs` `slice-done/start`** (`310` × `4 MiB` slices of `MLP_down_proj`!) + `3.26 µs` `copy`. |
| **5. Pallas RPA Attention (`RPAd` + dead `RPAm`)** | **`421.00`** | **`6.82%`** | **`420.69`** | **`10.28%`** | **`-0.31`** | **`1.001×` (FLAT!)** | Zero scaling from TP=8; page size doubled `p_256 → p_512`. |
| ↳ `39×` SWA `RPAd` (`bkv=1024_512`, `sw_2048`) | `200.86` | `3.26%` | `200.73` | `4.90%` | `-0.13` | `1.001×` | `5.15 µs/L` on both TP=2 (`p_256`) and TP=8 (`p_512`). |
| ↳ `13×` Full `RPAd` (`bkv=1024_512`) | `66.68` | `1.08%` | `66.70` | `1.63%` | `+0.02` | `1.000×` | `5.13 µs/L` on both TP=2 and TP=8 (at `512 ISL`, 1 tile). |
| ↳ `39×` SWA dead `RPAm` (`bkv=2048_512`, `sw_2048`) | `115.10` | `1.87%` | `115.00` | `2.81%` | `-0.10` | `1.001×` | `2.95 µs/L` — 100% wasted launch on decode-only steps! |
| ↳ `13×` Full dead `RPAm` (`bkv=2048_512`) | `38.36` | `0.62%` | `38.26` | `0.93%` | `-0.10` | `1.003×` | `2.94 µs/L` — 100% wasted launch on decode-only steps! |
| **6. Unsharded / Fixed-Latency Ops (52L + LM Head Misc)** | **`656.91`** | **`10.65%`** | **`557.10`** | **`13.61%`** | **`-99.81`** | **`1.179×` (Amdahl wall)** | Dominated by replicated `[16,6656]` elementwise & small-op launch floor. |
| ↳ Online FP8 ActQuant + SwiGLU (`util.py:316/323/326`) | `245.42` | `3.98%` | `205.20` | `5.01%` | `-40.22` | `1.196×` | `624` ops/step (`abs_reduce`, `compare_select`, `clamp_convert`, SwiGLU). |
| ↳ RMSNorm + QK-Norm (`ir_ops.py:56/57`, `layernorm.py`) | `156.41` | `2.54%` | `147.32` | `3.60%` | `-9.09` | `1.062×` | `1,045` ops/step; operates on replicated `[16,6656]` hidden state. |
| ↳ RoPE + Attn Prep + Output-Gate Reshape | `180.86` | `2.93%` | `130.27` | `3.18%` | `-50.59` | `1.388×` | `as_strided_reshape` (`59.1→42.4 µs`), RoPE/Q-prep (`120.8→87.7 µs`). |
| ↳ KV FP8 Quant + Pack (`kernel.py:1162`, `quantization.py`) | `50.92` | `0.83%` | `51.30` | `1.25%` | `+0.38` | `0.993×` | Still packs `f8e4m3fn[16,1,4,128]` (1 KV head padded to 4) on both TP=2 and TP=8! |
| ↳ Embedding (`vocab_parallel_embedding`) + Misc + `X64SplitLow` | `12.39` | `0.20%` | `11.60` | `0.28%` | `-0.79` | `1.068×` | Embed lookup (`3.33 µs`), `5×` `X64SplitLow` (`5.87 µs`), misc. |
| ↳ LM Head post-gather (`reshape`, `mul`, `tanh`-cap, `gather`) | `10.91` | `0.18%` | `11.53` | `0.28%` | `+0.62` | `0.946×` | Post-gather `bf16[8,202048]` reshape (`4.90 µs`) + softcap/mul (`5.10 µs`). |
| **7. Small Modules + Module Prolog + Uncontended PJRT Gaps** | **`78.57`** | **`1.27%`** | **`79.19`** | **`1.93%`** | **`+0.62`** | **`0.992×` (FLAT!)** | Sampler `9.0 µs`, Placeholder `5.5 µs`, Meta `3.4 µs`, prolog `23.1 µs`, 5 PJRT gaps `38.1 µs`. |
| **TOTAL UNCONTENDED DECODE STEP** | **`6,169.36`** | **`100.00%`** | **`4,093.73`** | **`100.00%`** | **`-2,075.63`** | **`1.507×`** | **Matches unprofiled `512 ISL` `c=1` ITL (`6.16 → 4.09 ms`) to `<0.01 ms`.** |

*(Waterfall reconciliation check: Weight-bound GEMMs saved `-3,243.9 µs` (`-2,898.6` 52L FP8 + `-345.3` LM Head), and unsharded ops saved `-99.8 µs` (`-3,343.7 µs` gross savings). TP=8 collectives added `+1,205.3 µs` (`+1,190.8` 105× AR + `+14.5` LM AG), exposed VMEM `slice-done` prefetch added `+62.4 µs`, and fixed RPA/small-module/gap overhead changed `+0.3 µs` (`+1,268.0 µs` regressions), yielding exact net **`-2,075.7 µs` (`6.169 → 4.094 ms`)**.)*

---

## 4. Deep Dive: TP=8 ICI Collectives, Prefill Regression, VMEM Prefetch & Host Skew

### 4.1 Compiled HLO Collective Anatomy (`get_hlo_neighborhood`) [Measured]

Inspecting the exact compiled HLO instructions explains both the decode latency floor and the `T=1024` prefill regression:

| Collective Op (Module) | `TP=2` (`replica_groups={{0,1}}`) | `TP=8` (`replica_groups={{0,1,2,3,4,5,6,7}}`) | Ratio (`TP=8 / TP=2`) |
| :--- | :--- | :--- | ---: |
| **Decode 52L `all-reduce`** (`bf16[16,6656]`, `208 KiB`, `S(1)` VMEM, `105×/step`) | `RotatedPincerShortEmitter`, `StrategyRing` (`colors:1, phases:1, cores:{2}, reserved_sflags:0`): **`4.09 µs/call`**, **`0.429 ms/step`** | `RotatedPincerShortEmitter`, `StrategyND` (`colors:2, phases:2, cores:{4 2},{4 2}, dim_sizes:2,2, reserved_sflags:1`): **`15.43 µs/call`**, **`1.620 ms/step`** | **`3.78×` slower** (`+1.191 ms`) |
| **LM Head `all-gather`** (`bf16[8,V/TP]`, `S(1)` VMEM, `1×/step`) | `1DAllGatherNonMajorDim` (`group_size=2`, `shard=1,617,920 B`): **`4.14 µs/call`** | `1DAllGatherNonMajorDimHierarchical` (`group_size=8`, `shard=405,504 B`): **`18.63 µs/call`** | **`4.50×` slower** (`+0.014 ms`) |
| **Prefill `T=1024` `all-reduce`** (`bf16[1024,6656]`, `13.63 MB`, `S(1)` VMEM, `105×/step`) | `32.44 µs/call`, **`3.406 ms/step`** (`12.81%` of `26.60 ms` prefill; `840 GB/s` XLA bytes/s) | `RotatedPincerEmitter`, `UniDirectionNDRingStrategy` (`colors:4, phases:2, dim_sizes:2,2`, TC synchronous, `0.0%` SC): **`164.21 µs/call`**, **`17.242 ms/step`** (`60.49%` of `28.50 ms` prefill; `166 GB/s`) | **`5.06×` slower** (`+13.835 ms`) |

- **Zero `reduce-scatter` and zero compute overlap [Measured]:** `analyze_async_overlap` reports only `slice` and `copy` in `by_op` — every single one of the 106 collectives is a **synchronous TensorCore barrier** (`all-reduce` / `all-gather`) sitting directly on the critical path.
- **Why `TP=8` `512 ISL` TTFT regresses (`35.65 → 38.96 ms`) while cold `512K` TTFT accelerates `2.49×` (`68.37 → 27.44 s`, `hit=0.0`; `3.89×` / `17.56 s` was 50% prefix-cached) [Measured + Inferred]:**
  - In the `T=1024` prefill bucket (`512 ISL`), all 52 layers of FP8 GEMMs drop `2.95×` (`13.248 → 4.498 ms`, `-8.750 ms`), ActQuant+SwiGLU drops `4.518 → 2.964 ms` (`-1.554 ms`), RoPE/norms/prep drop `-1.124 ms`, and RPA drops `1.884 → 1.447 ms` (`-0.437 ms`). Yet 105× synchronous `all-reduce` jumps **`+13.835 ms`** (`3.406 → 17.242 ms`, `60.49%` of the step!), flipping `T=1024` net prefill time from `26.60 ms → 28.50 ms` (`+1.90 ms`, matching `+3.31 ms` measured TTFT delta incl. `157 µs` LM head and host overhead).
  - At long contexts (`128K–512K`), prefill runs in `T=8192/16384` chunks where quadratic Full-layer `RPAm` attention scales `4×` across 8 TensorCores (4× fewer Q heads per TC) and dominates `>70%` of TTFT, overwhelming the linear collective cost (cold `512K` TTFT `68.37 s → 27.44 s`, `2.49×` faster; cold `1M` TTFT `75.20 s`, `1M` warm `78.6%`-cached TTFT `25.61 s`).

### 4.2 VMEM Weight-Prefetch Reversal (`MLP_down_proj` vs. `Attn_o_proj`) [Measured]

Inspection of HLO memory spaces (`S(1)` = VMEM, `S(0)` = HBM) in `get_graph_viewer` / `get_hlo_neighborhood` proves why `MLP_down_proj` achieved `10.96×` speedup while `Attn_o_proj` regressed `1.49×`:
- On **`TP=2`**, `MLP_down_proj` (`63.38 MiB`) could not fit in VMEM (`S(0)`, `22.15 µs/L` @ `3,019 GB/s`), so XLA MSA prefetched `Attn_o_proj` (`13.0 MiB`) into VMEM (`S(1)`, `1.69 µs/L` @ `8,240 GB/s`) during `RPAd`.
- On **`TP=8`**, `MLP_down_proj` shrank `4×` to **`15.84 MiB` (`16,613,376 B`)**, fitting inside VMEM. XLA MSA inserted `4×` `4 MiB` async `slice-start`/`slice-done` DMAs (`s8[4194304]{0:T(1024)(128)(4,1)S(1)}`) reassembled via `ConcatBitcast` (`custom-call`, `f8e4m3fn[2496,6656]{...S(1)}`) so `MLP_down_proj` executes directly from VMEM at **`2.02 µs/L` (`8,357 GB/s`)**. Because `MLP_gate_up` (`13.18 µs`) + SwiGLU is too short to completely hide `15.84 MiB` of DMA transfer, `slice-done` exposes **`137.20 µs/step`** (`139.25 µs` incl. `slice-start`, `310` ops/step). Combined `MLP_down_proj + slice-done` still drops **`4.97×`** (`1,230.1 → 247.6 µs`), while `Attn_o_proj` (`3.25 MiB`) is left in HBM `S(0)` (`2.51 µs/L` @ `1,458 GB/s`).

### 4.3 Host Dispatch Skew & Profiler Artifact Analysis (`rank0` vs. `rank1`) [Measured + Inferred]

- **Timeline proof:** On Step 1 of Request 1 (`t=32.524 ms`, immediately following the `29.23 ms` prefill step while host dispatch was queued ahead), `TPU:0` and `TPU:1` launched within **`+0.6 µs`** (`3,884.0 µs` vs. `3,883.3 µs`, zero `barrier-cores` skew, uncontended step `4.094 ms`).
- **Capture-induced stall on Steps 2–126:** Once decode enters steady state, `rank0`'s Python-traced worker (`4.49M` host events over `6.99 s`) spends `3.68 ms/step` in `execute_model` plus `~1.1 ms/step` in `enqueue_output` / `_get_sampled_output` / `sample_tokens` (`~4.8 ms/step` total) — crossing above the `4.06 ms` device step. `rank1` (which does not return outputs to EngineCore) launches `TPU:1` **`635.8 µs` p50 earlier** than `rank0` launches `TPU:0` in `122/126` steps. Consequently, `TPU:1` stalls inside `barrier-cores` (`646.0 µs` p50, `83.47 ms` total) while `TPU:0` sits IDLE (`679.6 µs` p50 pre-forward gap, `87.50 ms` small gaps + `23.00 ms` request-boundary pauses = `110.51 ms` total gap over `689.93 ms` span = `80.7%` duty cycle).
- **Production verification:** Unprofiled `isl128_osl128_c1` (`4.07 ms` ITL / `4.11 ms` TPOT) and `isl512_osl256_c1` (`4.09 ms` ITL / `4.14 ms` TPOT) sit within `0.00–0.05 ms` of uncontended `4.094 ms`, proving host CPU is **not** a bottleneck in unprofiled `c=1` serving (unlike in the Python-traced capture).

### 4.4 HBM Footprint & 1M-Context KV Cache Capacity (`get_peak_allocations`, `get_memory_profile`) [Measured]

| HBM Allocation Component (per TensorCore, `94.74 GiB` capacity) | `TP=2 FP8` (`512K`) | `TP=8 FP8` (`1M`) | Delta (`TP=8 - TP=2`) |
| :--- | ---: | ---: | ---: |
| **13× FP8 KV Cache Pools (`args_9_.*`)** | `65.82 GiB` (`13 × 5,184.25 MiB`) | **`76.31 GiB`** (`13 × 6,010.75 MiB`) | **`+10.49 GiB` (`+15.94%`)** |
| ↳ Exact KV Pool Tensor Shape | `f8e4m3fn[41474,256,1,4,128]` | `f8e4m3fn[24043,512,1,4,128]` | `p_256 → p_512`; `10.62M → 12.31M` slots/pool |
| **52× MLP `gate_up` + `down_proj` FP8 weights** | `9.65 GiB` (`6,591 + 3,295.5 MiB`) | **`2.41 GiB`** (`1,647.8 + 823.9 MiB`) | `-7.24 GiB` (`4.00×` smaller) |
| **52× Attn `o_proj` + `o_gate` FP8 weights** | `1.32 GiB` (`104 × 13.0 MiB`) | **`0.33 GiB`** (`104 × 3.25 MiB`) | `-0.99 GiB` (`4.00×` smaller) |
| **52× Attn `qkv_proj` FP8 weights** | `0.74 GiB` (`52 × 14.625 MiB`) | **`0.25 GiB`** (`52 × 4.875 MiB`) | `-0.49 GiB` (`3.00×` smaller — KV head repl.) |
| **BF16 `embed_tokens` + `lm_head` weights** | `2.50 GiB` (`2 × 1,282.53 MiB`) | **`0.63 GiB`** (`2 × 320.63 MiB`) | `-1.88 GiB` (`4.00×` smaller) |
| **RoPE `cos/sin` Cache (`param.17`)** | `0.125 GiB` (`128.0 MiB` for `512K`) | **`0.250 GiB`** (`256.0 MiB` for `1M`) | `+0.125 GiB` (`2.00×` for `1M`) |
| **Total Model Weights (excl. RoPE)** | **`14.22 GiB`** | **`3.62 GiB`** | **`-10.60 GiB` (`3.93×` smaller)** |
| **Peak HBM Usage / Free (`get_memory_profile`)** | `81.58 GiB` / `13.15 GiB` free (`86.1%`) | **`84.08 GiB`** / `10.66 GiB` free (`88.8%`) | `+2.50 GiB` (`0.95` stack, `83.14` heap) |

- **KV Replication & Padding Note [Measured]:** Because Muse-Glimmer has only `2` KV heads, `TP=8` replicates `1 K + 1 V` head onto every TensorCore (`4×` replication across 8 TCs), and TPU v7x FP8 KV packing pads `2` channels (`K+V`) to `4` (`[24043,512,1,4,128]`, `2×` head-packing padding — identical per-TC padding to TP=2). Even so, freeing `10.60 GiB/TC` of weights expands per-TC KV capacity to `76.31 GiB` (`12.31M` token-slots/pool, sufficient for multiple concurrent `1M` sequences per TP=8 replica).

### 4.5 Long-Context `128K → 1M` Decode Scaling & `bkv=1024` Loop Tax [Measured + Inferred]

Reconciling the `2×TP=8` long-context `c=1` benchmark progression (`results/v7x-8/vllm_fp8_2x_tp8_1m_bkv1024/`):

| Context Length (`c=1`, `OSL=256`) | `TP=8` TTFT p50 (ms) | `TP=8` TPOT p50 (ms) | `TP=8` ITL p50 (ms) | ITL Delta vs `128` (ms) | Implied Slope per `1K` Tile / Full Layer (13L) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `128` (`OSL=128`) | `17.82` | `4.11` | `4.07` | `0.00` | — (baseline 1 tile) |
| `128K` | `4,385.45` | `5.41` | `5.53` | `+1.46` | `0.88 µs/tile/L` (`+11.4 µs/1K`) |
| `256K` | `6,291.75` | `6.66` | `6.94` | `+2.87` | `0.86 µs/tile/L` (`+11.2 µs/1K`) |
| `512K` | `17,563.23` | `9.13` | `9.73` | `+5.66` | `0.85 µs/tile/L` (`+11.1 µs/1K`) |
| `768K` | `24,633.82` | `11.67` | `12.55` | `+8.48` | `0.85 µs/tile/L` (`+11.0 µs/1K`) |
| **`1M` (`1,048,576`)** | **`25,613.91`** | **`13.75`** | **`14.92`** | **`+10.85`** | **`0.82 µs/tile/L` (`+10.6 µs/1K`)** |

Because `TPU_RPA_GLOBAL_DECODE_BKV=1024` caps **both** the 39 SWA layers (`window=2048`, where `bkv=1024` is optimal!) **and** the 13 Full layers, a `1M`-context token executes `1,024` tiny `1K` VMEM loop iterations per Full layer (`13,312` loop iterations/step) at `~0.82–0.86 µs/tile/layer` (`~5.7×` above the `0.14 µs/1K-tile` HBM read floor for `512 KiB/tile`), adding **`+10.85 ms/step`** — turning RPA from **`10.3%`** of `512 ISL` decode into **`~73%`** of `1M`-context decode!

---

## 5. Top-30 HLO Ops, Provenance, Fusion & Custom-Call Shapes

### 5.1 `TP=8 FP8 1M c=1` — Top 30 HLO Ops by Self-Time (`get_hlo_stats`, `rank0`, 2 cores) [Measured]

Total top-level HLO self-time: `1,131.855 ms` across `8,320` unique HLO ops (`1,384.346 ms` incl. `252.491 ms` `IDLE`). Notice that **28 of the Top 30 ops** are individual `distributed_all_reduce` instances (`15.51–15.75 µs/call` each)!

| Rank | Trace / HLO Op Name | Category | Occ (2 cores) | Total Self (ms) | Share of Profile (%) | Per-Call (µs) | Bound By | Source Metadata (`file:line`) | Fusion / Fused Ops |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- | :--- |
| 1 | `fusion` | convolution fusion | 252 | 30.499 | 2.20% | 121.03 | HBM | `/usr/local/lib/python3.12/site-packages/vllm/model_executor/layers/utils.py` | `fusion` (`fused_computation.3`: `bitcast_fusion`, `convolution` BF16 LM Head) |
| 2 | `distributed_all_gather_into_tensor.2` | all-gather | 252 | 4.669 | 0.34% | 18.53 | VMEM Write | `/usr/local/lib/python3.12/site-packages/torch/_library/autograd.py` | `null` (unfused synchronous ICI collective) |
| 3 | `distributed_all_reduce.644` | all-reduce | 252 | 3.970 | 0.29% | 15.75 | VMEM Write | `/usr/local/lib/python3.12/site-packages/torch/_library/autograd.py` | `null` (unfused synchronous ICI collective) |
| 4 | `distributed_all_reduce.630` | all-reduce | 252 | 3.965 | 0.29% | 15.73 | VMEM Write | `/usr/local/lib/python3.12/site-packages/torch/_library/autograd.py` | `null` (unfused synchronous ICI collective) |
| 5 | `distributed_all_reduce.686` | all-reduce | 252 | 3.958 | 0.29% | 15.71 | VMEM Write | `/usr/local/lib/python3.12/site-packages/torch/_library/autograd.py` | `null` (unfused synchronous ICI collective) |
| 6 | `distributed_all_reduce.658` | all-reduce | 252 | 3.955 | 0.29% | 15.70 | VMEM Write | `/usr/local/lib/python3.12/site-packages/torch/_library/autograd.py` | `null` (unfused synchronous ICI collective) |
| 7 | `distributed_all_reduce.714` | all-reduce | 252 | 3.955 | 0.29% | 15.70 | VMEM Write | `/usr/local/lib/python3.12/site-packages/torch/_library/autograd.py` | `null` (unfused synchronous ICI collective) |
| 8 | `distributed_all_reduce.588` | all-reduce | 252 | 3.953 | 0.29% | 15.69 | VMEM Write | `/usr/local/lib/python3.12/site-packages/torch/_library/autograd.py` | `null` (unfused synchronous ICI collective) |
| 9 | `distributed_all_reduce.672` | all-reduce | 252 | 3.953 | 0.29% | 15.69 | VMEM Write | `/usr/local/lib/python3.12/site-packages/torch/_library/autograd.py` | `null` (unfused synchronous ICI collective) |
| 10 | `distributed_all_reduce.554` | all-reduce | 252 | 3.950 | 0.29% | 15.68 | VMEM Write | `/usr/local/lib/python3.12/site-packages/torch/_library/autograd.py` | `null` (unfused synchronous ICI collective) |
| 11 | `distributed_all_reduce.574` | all-reduce | 252 | 3.950 | 0.29% | 15.68 | VMEM Write | `/usr/local/lib/python3.12/site-packages/torch/_library/autograd.py` | `null` (unfused synchronous ICI collective) |
| 12 | `distributed_all_reduce.602` | all-reduce | 252 | 3.950 | 0.29% | 15.67 | VMEM Write | `/usr/local/lib/python3.12/site-packages/torch/_library/autograd.py` | `null` (unfused synchronous ICI collective) |
| 13 | `distributed_all_reduce.616` | all-reduce | 252 | 3.950 | 0.29% | 15.67 | VMEM Write | `/usr/local/lib/python3.12/site-packages/torch/_library/autograd.py` | `null` (unfused synchronous ICI collective) |
| 14 | `distributed_all_reduce.700` | all-reduce | 252 | 3.946 | 0.29% | 15.66 | VMEM Write | `/usr/local/lib/python3.12/site-packages/torch/_library/autograd.py` | `null` (unfused synchronous ICI collective) |
| 15 | `distributed_all_reduce.560` | all-reduce | 252 | 3.944 | 0.28% | 15.65 | VMEM Write | `/usr/local/lib/python3.12/site-packages/torch/_library/autograd.py` | `null` (unfused synchronous ICI collective) |
| 16 | `distributed_all_reduce.723` | all-reduce | 252 | 3.943 | 0.28% | 15.65 | VMEM Write | `/usr/local/lib/python3.12/site-packages/torch/_library/autograd.py` | `null` (unfused synchronous ICI collective) |
| 17 | `distributed_all_reduce.667` | all-reduce | 252 | 3.927 | 0.28% | 15.58 | VMEM Write | `/usr/local/lib/python3.12/site-packages/torch/_library/autograd.py` | `null` (unfused synchronous ICI collective) |
| 18 | `distributed_all_reduce.639` | all-reduce | 252 | 3.925 | 0.28% | 15.57 | VMEM Write | `/usr/local/lib/python3.12/site-packages/torch/_library/autograd.py` | `null` (unfused synchronous ICI collective) |
| 19 | `distributed_all_reduce.709` | all-reduce | 252 | 3.922 | 0.28% | 15.56 | VMEM Write | `/usr/local/lib/python3.12/site-packages/torch/_library/autograd.py` | `null` (unfused synchronous ICI collective) |
| 20 | `distributed_all_reduce.625` | all-reduce | 252 | 3.916 | 0.28% | 15.54 | VMEM Write | `/usr/local/lib/python3.12/site-packages/torch/_library/autograd.py` | `null` (unfused synchronous ICI collective) |
| 21 | `distributed_all_reduce.567` | all-reduce | 252 | 3.915 | 0.28% | 15.54 | VMEM Write | `/usr/local/lib/python3.12/site-packages/torch/_library/autograd.py` | `null` (unfused synchronous ICI collective) |
| 22 | `distributed_all_reduce.595` | all-reduce | 252 | 3.914 | 0.28% | 15.53 | VMEM Write | `/usr/local/lib/python3.12/site-packages/torch/_library/autograd.py` | `null` (unfused synchronous ICI collective) |
| 23 | `distributed_all_reduce.653` | all-reduce | 252 | 3.914 | 0.28% | 15.53 | VMEM Write | `/usr/local/lib/python3.12/site-packages/torch/_library/autograd.py` | `null` (unfused synchronous ICI collective) |
| 24 | `distributed_all_reduce.695` | all-reduce | 252 | 3.913 | 0.28% | 15.53 | VMEM Write | `/usr/local/lib/python3.12/site-packages/torch/_library/autograd.py` | `null` (unfused synchronous ICI collective) |
| 25 | `distributed_all_reduce.597` | all-reduce | 252 | 3.913 | 0.28% | 15.53 | VMEM Write | `/usr/local/lib/python3.12/site-packages/torch/_library/autograd.py` | `null` (unfused synchronous ICI collective) |
| 26 | `distributed_all_reduce.581` | all-reduce | 252 | 3.912 | 0.28% | 15.52 | VMEM Write | `/usr/local/lib/python3.12/site-packages/torch/_library/autograd.py` | `null` (unfused synchronous ICI collective) |
| 27 | `distributed_all_reduce.611` | all-reduce | 252 | 3.911 | 0.28% | 15.52 | VMEM Write | `/usr/local/lib/python3.12/site-packages/torch/_library/autograd.py` | `null` (unfused synchronous ICI collective) |
| 28 | `distributed_all_reduce.666` | all-reduce | 252 | 3.910 | 0.28% | 15.52 | VMEM Write | `/usr/local/lib/python3.12/site-packages/torch/_library/autograd.py` | `null` (unfused synchronous ICI collective) |
| 29 | `distributed_all_reduce.569` | all-reduce | 252 | 3.910 | 0.28% | 15.51 | VMEM Write | `/usr/local/lib/python3.12/site-packages/torch/_library/autograd.py` | `null` (unfused synchronous ICI collective) |
| 30 | `distributed_all_reduce.681` | all-reduce | 252 | 3.909 | 0.28% | 15.51 | VMEM Write | `/usr/local/lib/python3.12/site-packages/torch/_library/autograd.py` | `null` (unfused synchronous ICI collective) |

### 5.2 `TP=8 FP8 1M c=1` — Representative Per-Class & All Custom-Call Provenance, Fusion & Call Shapes [Measured]

| Op Class / Trace Name | HLO Op | Source (`file:line`, trace metadata / dispatcher) | Per-Call (µs) | Fusion & Fused Ops | Exact Custom-Call Shapes (`operands` → `outputs`, verbatim w/ `{layout}`) |
| :--- | :--- | :--- | ---: | :--- | :--- |
| `fusion` (LM Head BF16) | `fusion` | `/usr/local/lib/python3.12/site-packages/vllm/model_executor/layers/utils.py:91` | `121.03` | `fusion` (`fused_computation.3`: `bitcast_fusion`, `bitcast_fusion.1`, `convolution` `bf16[8,6656]×[25256,6656]`) | — |
| `distributed_all_gather_into_tensor.2` | `all-gather` | `/usr/local/lib/python3.12/site-packages/torch/_library/autograd.py:41` *(vllm-torchtpu `helper_cache.py:126`)* | `18.53` | `null` (unfused synchronous `1DAllGatherNonMajorDimHierarchical`) | — |
| `distributed_all_reduce.644` (104× layer AR; `.552` embed AR) | `all-reduce` | `/usr/local/lib/python3.12/site-packages/torch/_library/autograd.py:41` *(vllm-torchtpu `tpu_compiler.py:902`)* | `15.75` (`15.43` avg) | `null` (unfused synchronous `RotatedPincerShortEmitter / StrategyND`, `replica_groups={{0..7}}`) | — |
| `fusion.306` (MLP `gate_up`, 52L) | `fusion` | `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/quantized_matmul/util.py:92` | `13.45` (`13.18` avg) | `fusion.306` (`fused_computation.464`: `bitcast_fusion`, FP8 `convolution`, row/col `broadcast`+`multiply`, `convert`→BF16) | — |
| `fusion.835` (Attn `o_gate`, 52L) | `fusion` | `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/quantized_matmul/util.py:92` | `2.63` (`2.56` avg) | `fusion.835` (`fused_computation.1097`: FP8 `convolution`, row/col `multiply`, `convert`, `sigmoid` (`negate`,`exp`,`add`,`div`), `multiply` gate) | — |
| `fusion.147` (Attn `o_proj`, 52L) | `fusion` | `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/quantized_matmul/util.py:92` | `2.59` (`2.51` avg) | `fusion.147` (`fused_computation.253`: `bitcast_fusion`, FP8 `convolution` from HBM `S(0)`, row/col `multiply`, `convert`) | — |
| `fusion.207` (MLP `down_proj`, 52L) | `fusion` | `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/quantized_matmul/util.py:92` | `2.03` (`2.02` avg) | `fusion.207` (`fused_computation.313`: `bitcast_fusion`, FP8 `convolution` from **VMEM `S(1)`**, row/col `multiply`, `convert`) | — |
| `fusion.364` (Attn `qkv_proj`, 52L) | `fusion` | `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/quantized_matmul/util.py:92` | `3.34` (`1.55` avg) | `fusion.364` (`fused_computation.574`: `bitcast_fusion`, FP8 `convolution`, row/col `multiply`, `convert`) | — |
| `slice-done.104` (310×/step VMEM DMA) | `slice-done` | `empty in trace` | `1.35` (`0.44` avg) | `null` (async HBM→VMEM slice of `MLP_down_proj`, feeds `ConcatBitcast`) | — |
| **`RPAd-p_512-bq_1_1-bkv_1024_512-sw_2048.39`** (39L SWA Decode) | `custom-call` (`tpu_custom_call`) | `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925` *(caller: `attention_interface.py:538`)* | `5.16` (`5.15` avg) | `null` (opaque Pallas custom-call boundary; `LLO_DATA_ABSENT`) | **Operands (10):** `s32[16]{0:T(128)}`, `s32[32768]{0:T(1024)}`, `s32[17]{0:T(128)}`, `s32[3]{0:T(128)}`, `s32[3]{0:T(128)}`, `s32[4]{0:T(128)}`, `s32[6]{0:T(128)}`, `bf16[1,16,2,2,128]{4,3,2,1,0:T(2,128)(2,1)}`, `f8e4m3fn[16,1,4,128]{3,2,1,0:T(4,128)(4,1)}`, `f8e4m3fn[24043,512,1,4,128]{4,3,2,1,0:T(4,128)(4,1)}` → **Outputs (2):** `bf16[1,16,2,2,128]{4,3,2,1,0:T(2,128)(2,1)}`, `f8e4m3fn[24043,512,1,4,128]{4,3,2,1,0:T(4,128)(4,1)}` |
| **`RPAd-p_512-bq_1_1-bkv_1024_512.14`** (13L Full Decode) | `custom-call` (`tpu_custom_call`) | `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925` *(caller: `attention_interface.py:538`)* | `5.14` (`5.13` avg) | `null` (opaque Pallas custom-call boundary; `LLO_DATA_ABSENT`) | **Same 10 operands & 2 outputs** as SWA `RPAd` above (`args_7_` = Q `bf16[1,16,2,2,128]`, `args_8_` = KV `f8e4m3fn[16,1,4,128]`, `args_9_` = KV pool `f8e4m3fn[24043,512,1,4,128]`). |
| **`RPAm-p_512-bq_8_8-bkv_2048_512-sw_2048.69`** (39L SWA Dead Mixed) | `custom-call` (`tpu_custom_call`) | `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925` *(caller: `attention_interface.py:538`)* | `2.96` (`2.95` avg) | `null` (opaque Pallas custom-call boundary; 0 prefill tokens in decode step!) | **Same 10 operands & 2 outputs** as `RPAd` above (chained after `RPAd`). |
| **`RPAm-p_512-bq_8_8-bkv_2048_512.16`** (13L Full Dead Mixed) | `custom-call` (`tpu_custom_call`) | `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925` *(caller: `attention_interface.py:538`)* | `2.95` (`2.94` avg) | `null` (opaque Pallas custom-call boundary; 0 prefill tokens in decode step!) | **Same 10 operands & 2 outputs** as `RPAd` above (chained after `RPAd`). |
| **`custom-call.15`** (`5×/step`, `X64SplitLow`) | `custom-call` (`X64SplitLow`) | `empty in trace` | `1.20` (`1.17` avg) | `null` (XLA scalar 64→32-bit split custom call at step start) | **Operands (1):** `s64[]{:T(128)}` → **Outputs (1):** `u32[]{:T(128)}` |
| **`custom-call.75`** (`52×/step`, `ConcatBitcast`) | `custom-call` (`ConcatBitcast`) | `empty in trace` | `0.06` | `null` (zero-copy VMEM reassembly of 4× `slice-done` for `MLP_down_proj`) | **Operands (4):** `4× s8[4194304]{0:T(1024)(128)(4,1)S(1)}` → **Outputs (1):** `f8e4m3fn[2496,6656]{1,0:T(32,128)(4,1)S(1)}` |

*(Offline trace note: `source_file` is omitted in the machine-readable JSON because no live server image was introspected via `introspect_kernel.py`; the in-image Pallas kernel path carried directly in XProf's stack metadata is `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/ragged_paged_attention/v3/kernel.py:1925`.)*

### 5.3 `TP=2 FP8 512K c=1` — Top 30 HLO Ops by Self-Time (`get_hlo_stats`, `rank0`, 2 cores) [Measured]

Total top-level HLO self-time: `3,452.116 ms` across `8,368` unique HLO ops (`3,590.319 ms` incl. `138.203 ms` `IDLE`). Contrast with TP=8: **all Top 30 ops** are HBM-bound GEMMs (rank #1 LM head `465.56 µs`, ranks #2–#30 MLP `gate_up_proj` `44.04–44.88 µs`), with zero collectives in the Top 30.

| Rank | Trace / HLO Op Name | Category | Occ (2 cores) | Total Self (ms) | Share of Profile (%) | Per-Call (µs) | Bound By | Source Metadata (`file:line`) | Fusion / Fused Ops |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- | :--- |
| 1 | `fusion` | convolution fusion | 556 | 258.853 | 7.21% | 465.56 | HBM | `/usr/local/lib/python3.12/site-packages/vllm/model_executor/layers/utils.py` | `fusion` (`fused_computation.3`: `bitcast_fusion`, `convolution` BF16 LM Head) |
| 2 | `fusion.61` | convolution fusion | 556 | 24.951 | 0.69% | 44.88 | HBM | `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/quantized_matmul/util.py` | `fusion.61` (`bitcast_fusion`, FP8 `convolution`, row/col `broadcast`+`multiply`, `convert` to BF16) |
| 3 | `fusion.80` | convolution fusion | 556 | 24.914 | 0.69% | 44.81 | HBM | `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/quantized_matmul/util.py` | `fusion.80` (`bitcast_fusion`, FP8 `convolution`, row/col `broadcast`+`multiply`, `convert` to BF16) |
| 4 | `fusion.91` | convolution fusion | 556 | 24.883 | 0.69% | 44.75 | HBM | `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/quantized_matmul/util.py` | `fusion.91` (`bitcast_fusion`, FP8 `convolution`, row/col `broadcast`+`multiply`, `convert` to BF16) |
| 5 | `fusion.65` | convolution fusion | 556 | 24.806 | 0.69% | 44.62 | HBM | `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/quantized_matmul/util.py` | `fusion.65` (`bitcast_fusion`, FP8 `convolution`, row/col `broadcast`+`multiply`, `convert` to BF16) |
| 6 | `fusion.79` | convolution fusion | 556 | 24.772 | 0.69% | 44.55 | HBM | `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/quantized_matmul/util.py` | `fusion.79` (`bitcast_fusion`, FP8 `convolution`, row/col `broadcast`+`multiply`, `convert` to BF16) |
| 7 | `fusion.76` | convolution fusion | 556 | 24.771 | 0.69% | 44.55 | HBM | `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/quantized_matmul/util.py` | `fusion.76` (`bitcast_fusion`, FP8 `convolution`, row/col `broadcast`+`multiply`, `convert` to BF16) |
| 8 | `fusion.75` | convolution fusion | 556 | 24.733 | 0.69% | 44.48 | HBM | `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/quantized_matmul/util.py` | `fusion.75` (`bitcast_fusion`, FP8 `convolution`, row/col `broadcast`+`multiply`, `convert` to BF16) |
| 9 | `fusion.57` | convolution fusion | 556 | 24.722 | 0.69% | 44.46 | HBM | `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/quantized_matmul/util.py` | `fusion.57` (`bitcast_fusion`, FP8 `convolution`, row/col `broadcast`+`multiply`, `convert` to BF16) |
| 10 | `fusion.92` | convolution fusion | 556 | 24.720 | 0.69% | 44.46 | HBM | `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/quantized_matmul/util.py` | `fusion.92` (`bitcast_fusion`, FP8 `convolution`, row/col `broadcast`+`multiply`, `convert` to BF16) |
| 11 | `fusion.69` | convolution fusion | 556 | 24.718 | 0.69% | 44.46 | HBM | `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/quantized_matmul/util.py` | `fusion.69` (`bitcast_fusion`, FP8 `convolution`, row/col `broadcast`+`multiply`, `convert` to BF16) |
| 12 | `fusion.81` | convolution fusion | 556 | 24.692 | 0.69% | 44.41 | HBM | `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/quantized_matmul/util.py` | `fusion.81` (`bitcast_fusion`, FP8 `convolution`, row/col `broadcast`+`multiply`, `convert` to BF16) |
| 13 | `fusion.66` | convolution fusion | 556 | 24.682 | 0.69% | 44.39 | HBM | `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/quantized_matmul/util.py` | `fusion.66` (`bitcast_fusion`, FP8 `convolution`, row/col `broadcast`+`multiply`, `convert` to BF16) |
| 14 | `fusion.54` | convolution fusion | 556 | 24.664 | 0.69% | 44.36 | HBM | `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/quantized_matmul/util.py` | `fusion.54` (`bitcast_fusion`, FP8 `convolution`, row/col `broadcast`+`multiply`, `convert` to BF16) |
| 15 | `fusion.94` | convolution fusion | 556 | 24.655 | 0.69% | 44.34 | HBM | `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/quantized_matmul/util.py` | `fusion.94` (`bitcast_fusion`, FP8 `convolution`, row/col `broadcast`+`multiply`, `convert` to BF16) |
| 16 | `fusion.101` | convolution fusion | 556 | 24.643 | 0.69% | 44.32 | HBM | `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/quantized_matmul/util.py` | `fusion.101` (`bitcast_fusion`, FP8 `convolution`, row/col `broadcast`+`multiply`, `convert` to BF16) |
| 17 | `fusion.63` | convolution fusion | 556 | 24.623 | 0.69% | 44.29 | HBM | `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/quantized_matmul/util.py` | `fusion.63` (`bitcast_fusion`, FP8 `convolution`, row/col `broadcast`+`multiply`, `convert` to BF16) |
| 18 | `fusion.71` | convolution fusion | 556 | 24.605 | 0.69% | 44.25 | HBM | `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/quantized_matmul/util.py` | `fusion.71` (`bitcast_fusion`, FP8 `convolution`, row/col `broadcast`+`multiply`, `convert` to BF16) |
| 19 | `fusion.99` | convolution fusion | 556 | 24.600 | 0.69% | 44.24 | HBM | `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/quantized_matmul/util.py` | `fusion.99` (`bitcast_fusion`, FP8 `convolution`, row/col `broadcast`+`multiply`, `convert` to BF16) |
| 20 | `fusion.62` | convolution fusion | 556 | 24.598 | 0.69% | 44.24 | HBM | `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/quantized_matmul/util.py` | `fusion.62` (`bitcast_fusion`, FP8 `convolution`, row/col `broadcast`+`multiply`, `convert` to BF16) |
| 21 | `fusion.59` | convolution fusion | 556 | 24.589 | 0.68% | 44.23 | HBM | `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/quantized_matmul/util.py` | `fusion.59` (`bitcast_fusion`, FP8 `convolution`, row/col `broadcast`+`multiply`, `convert` to BF16) |
| 22 | `fusion.78` | convolution fusion | 556 | 24.558 | 0.68% | 44.17 | HBM | `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/quantized_matmul/util.py` | `fusion.78` (`bitcast_fusion`, FP8 `convolution`, row/col `broadcast`+`multiply`, `convert` to BF16) |
| 23 | `fusion.77` | convolution fusion | 556 | 24.551 | 0.68% | 44.16 | HBM | `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/quantized_matmul/util.py` | `fusion.77` (`bitcast_fusion`, FP8 `convolution`, row/col `broadcast`+`multiply`, `convert` to BF16) |
| 24 | `fusion.103` | convolution fusion | 556 | 24.545 | 0.68% | 44.15 | HBM | `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/quantized_matmul/util.py` | `fusion.103` (`bitcast_fusion`, FP8 `convolution`, row/col `broadcast`+`multiply`, `convert` to BF16) |
| 25 | `fusion.64` | convolution fusion | 556 | 24.537 | 0.68% | 44.13 | HBM | `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/quantized_matmul/util.py` | `fusion.64` (`bitcast_fusion`, FP8 `convolution`, row/col `broadcast`+`multiply`, `convert` to BF16) |
| 26 | `fusion.60` | convolution fusion | 556 | 24.530 | 0.68% | 44.12 | HBM | `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/quantized_matmul/util.py` | `fusion.60` (`bitcast_fusion`, FP8 `convolution`, row/col `broadcast`+`multiply`, `convert` to BF16) |
| 27 | `fusion.74` | convolution fusion | 556 | 24.529 | 0.68% | 44.12 | HBM | `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/quantized_matmul/util.py` | `fusion.74` (`bitcast_fusion`, FP8 `convolution`, row/col `broadcast`+`multiply`, `convert` to BF16) |
| 28 | `fusion.95` | convolution fusion | 556 | 24.514 | 0.68% | 44.09 | HBM | `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/quantized_matmul/util.py` | `fusion.95` (`bitcast_fusion`, FP8 `convolution`, row/col `broadcast`+`multiply`, `convert` to BF16) |
| 29 | `fusion.86` | convolution fusion | 556 | 24.504 | 0.68% | 44.07 | HBM | `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/quantized_matmul/util.py` | `fusion.86` (`bitcast_fusion`, FP8 `convolution`, row/col `broadcast`+`multiply`, `convert` to BF16) |
| 30 | `fusion.68` | convolution fusion | 556 | 24.489 | 0.68% | 44.04 | HBM | `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels/quantized_matmul/util.py` | `fusion.68` (`bitcast_fusion`, FP8 `convolution`, row/col `broadcast`+`multiply`, `convert` to BF16) |

- **`TP=2` Pallas RPA Custom-Call Shapes (for exact comparison):** Identical metadata & KV-head operands (`s32[16]{0:T(128)}`, `s32[32768]{0:T(1024)}`, `s32[17]{0:T(128)}`, `s32[3]{0:T(128)}`, `s32[3]{0:T(128)}`, `s32[4]{0:T(128)}`, `s32[6]{0:T(128)}`, `f8e4m3fn[16,1,4,128]{3,2,1,0:T(4,128)(4,1)}`) except **`4×` wider Q operand (`16` Q heads = `[1,16,8,2,128]`)** and **`p_256` KV pool `f8e4m3fn[41474,256,1,4,128]{4,3,2,1,0:T(4,128)(4,1)}`** (`RPAd-p_256-bq_1_1-bkv_1024_512-sw_2048` = `5.15 µs`, `RPAd-p_256-bq_1_1-bkv_1024_512` = `5.13 µs`, `RPAm-p_256-bq_8_8-bkv_2048_512-sw_2048` = `2.95 µs`, `RPAm-p_256-bq_8_8-bkv_2048_512` = `2.95 µs`).

---

## 6. Ranked Optimization Levers for `TP=8` 1M-Context Serving

Ranked strictly largest-first by measured share of the **`4.094 ms` uncontended `TP=8` `c=1` decode step** (matching the machine-readable `levers` array 1-to-1; caller focuses on single-user decode latency and `1M`-context serving):

| Rank | Bottleneck `kind` | Measured Share (`TP=8` Decode) | Measured Cost & Root Cause | Concrete Next Step & Modelled / Inferred Headroom |
| :---: | :--- | ---: | :--- | :--- |
| **1** | `exposed-collective` | **`40.02%`** (`60.49%` in `T=1024` pf) | **`1.638 ms/step`** (`105×` synchronous 4-chip ICI `all-reduce` @ `15.43 µs` = `1.620 ms` + `1×` LM head `all-gather` @ `18.63 µs`). Only ~3% ICI BW utilized (pure `2×2` mesh hop + sync latency). | **A. Combine `TP=8` with DFlash-2 Speculative Decoding (`K=15`, `T=16` verify) [Modelled]:** Every `c=1` step *already* pays `T=16` padded shapes for all 105 `all-reduce`s (`1.620 ms`) and 260 FP8 GEMMs (`1.135 ms`)! Grounded in Run 5's measured `c=1` DFlash-2 timings (`1.90 ms` 5L BF16 drafter on TP=2, `3.242` avg accepted tok/step on natural text): on TP=8, Target 52L verify stays `~3.95–4.15 ms`, Target LM head stays `~0.15 ms`, while 5L drafter has only `10` ARs (`~0.15 ms`) and `~3.5×` faster BF16 GEMMs (`1.37 → ~0.39 ms`, total drafter `~1.1–1.3 ms`) → **`~5.5–5.8 ms/step ÷ 3.24 ≈ 1.70–1.79 ms/tok` (`~560–590 tok/s/user`, `~2.3–2.4×` vs TP=8 AR)** at short ctx, and amortizes `1M` Full-layer KV reads `~3.2×` too! <br>**B. Evaluate `4×TP=4` (`2` chips / `4` TCs per replica) [Modelled]:** Cuts `2D 2×2` 2-phase ICI `all-reduce` to `1D` 1-hop (`~8–10 µs` vs `15.4 µs`, saving `~0.6–0.8 ms` on AR while adding `~0.8 ms` on FP8 GEMMs — near parity at `c=1` while **doubling fleet replicas `2× → 4×`** and still holding `~72–73 GiB/TC` KV for `1M` context!). <br>**C. Enable SparseCore offload / async overlap for `T≥1024` prefill AR** (`17.24 ms` = `60.5%` of `T=1024` prefill runs at `0.0%` SC utilization). Replicating `embed_tokens` also trims 1 AR (`-15 µs`). |
| **2** | `other` | **`30.67%`** | **`1.256 ms/step`** weight-bound GEMM floor (`1.135 ms` 52L FP8 GEMMs + `0.121 ms` BF16 LM Head). Already scaled `3.58×` from TP=2 (`4.500 ms`), running near HBM/VMEM rooflines (`2,542–8,357 GB/s`). | Weight bandwidth is no longer the `#1` bottleneck at `TP=8` (`30.7%` vs `40.0%` collectives); quantizing `lm_head` to FP8 + vocab-parallel greedy argmax saves `~70–80 µs` (`~1.8%`, subject to GSM8K/Needle parity). |
| **3** | `sharding-overhead` | **`17.09%`** | **`0.700 ms/step`** (`0.557 ms` unsharded/replicated `[16,6656]` norms, 624× online FP8 ActQuant + SwiGLU launches, RoPE, KV packing + `0.143 ms` exposed `slice-done` VMEM prefetch stalls for `MLP_down_proj`). Scales only `1.18×` from TP=2 despite `4×` sharding, and replicates 2 KV heads `4×` across 8 TCs (`8×` aggregate KV bytes w/ `2×` head pad). | Fuse `RMSNorm` + online FP8 `ActQuant` (`147.3 + 205.2 = 352.5 µs` = **`8.61%`** of step across `1,669` tiny ops/step) into a single fused kernel (or test static FP8 activation scales on decode to drop `abs_reduce` + `compare_select` + `clamp_convert`, modelled `-0.12 to -0.18 ms`). Tune XLA MSA prefetch priority so `Attn_o_proj` (`3.25 MiB`) is not evicted from VMEM (`-0.04 ms`). |
| **4** | `kernel-block` | **`10.28%`** *(grows to **`~73%`** at `1M` ctx!)* | **`0.421 ms/step`** at `512 ISL` (`267.4 µs` `RPAd` + **`153.3 µs` dead `RPAm`** on decode-only steps; `1.00×` invariant to TP=8) and **`+10.85 ms/step`** at `1M` context (`4.07 → 14.92 ms` ITL) because `TPU_RPA_GLOBAL_DECODE_BKV=1024` forces 13 Full layers through `1,024` tiny `1K` VMEM tiles (`~0.82–0.86 µs/tile/L`). | **A. Skip dead `RPAm` when `num_prefill_tokens == 0`:** immediate **`-153.3 µs/step` (`-3.74%`)** with zero accuracy impact (`4.09 → 3.94 ms`). <br>**B. Decouple SWA vs. Full `bkv` (SWA `bkv=1024`, Full `bkv=8192–32768` or adaptive):** preserves `c=64` SWA speed while slashing `1M`-context Full-layer VMEM loop tax by `~4–6×` (**modelled `1M c=1` ITL `14.92 → ~6.5–7.5 ms`, `~2×` faster at 1M context!**). |
| **5** | `host-critical-path` | **`0.93%`** *(uncont.; `18.2%` in-capture)* | **`0.038 ms/step`** uncontended PJRT inter-module launch gaps (`~0.04–0.08 ms` production host gap vs unprofiled `4.09–4.14 ms`). *(In-capture `0.72 ms` / `80.7%` duty / `646 µs` `TPU:1` `barrier-cores` is a `torch.profiler` Python-tracer artifact.)* | Capture future sub-5ms TP=8 profiles with Python tracing disabled (`PYTHON_TRACER_LEVEL=0` or C++-only host tracing) to avoid perturbing `rank0` dispatch; fuse the 4 post-forward micro-modules (`compute_logits`, `sample`, `metadata`, `placeholder`) before pushing step time below `3 ms`. |

---

## 7. Saved Raw XProf Tool Artifacts

All raw XProf CLI outputs (`xprof 2.24.4`) were saved under the session's `tpu-diagnostics` artifacts directory (`muse_glimmer_fp8_2x_tp8_1m_bkv1024/{tp8,tp2}/`), covering: `get_hosts`, `create_events_db`, `events_db_info`, `query_events_db`, `get_overview`, `get_kpi_metrics`, `get_step_trace`, `get_memory_profile`, `get_peak_allocations`, `get_roofline_model`, `get_utilization_viewer`, `get_kernel_utilization`, `get_llo_analysis`, `get_top_hlo_ops`, `get_hlo_stats` (default, `--include_nested=True`, `--category_filter="custom-call"`), `get_kernel_stats`, `get_hlo_op_profile`, `analyze_async_overlap`, `aggregate_xplane_events`, `get_hlo_neighborhood` (17 TP=8 ops + 8 TP=2 ops), and `get_graph_viewer` (fusion bodies).

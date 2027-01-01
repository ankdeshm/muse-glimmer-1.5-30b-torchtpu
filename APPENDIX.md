# Appendix: Optimization Progression, XProf Diagnostics & Full Data

This appendix documents the complete 10-run experimental progression for `meta-models/Muse-Glimmer-1.5-30B` (`--language-model-only`, `27.85B` served text parameters) on Cloud TPU v7x-8 (`8` chips / `16` TensorCores), including XProf bottleneck breakdowns, what worked vs. what regressed, required compatibility patches, methodology notes, and complete per-cell metric tables backed by raw JSONs in `results/v7x-8/`.

---

## 1. Optimization Progression: What Worked vs. What Did Not

### A. `vllm-torchtpu` Progression (`Run 1 → Run 6`)

1. **Run 1 (`vllm_bf16_8x_tp2_512k_fp8kv`, Baseline):**
   - Established verified BF16 weights + FP8 KV cache baseline on `8×TP=2` (`512K` context): GSM8K `97/100`, Needle `5/5` (`444,518` actual max tokens), `1K/512 c=1` TPOT `10.14 ms`, `1K/512 c=512` `13,960.0 tok/s` (`33.85 ms` TPOT).
   - **XProf Root Cause (`muse_glimmer_vllm_bf16_8x_tp2_xprof.md`):** At `c=64/replica` (`c=512` slice), `RPAd-p_256-bq_1_1-bkv_32768_32768` consumed **`20.25 ms/step` (`65.4%` of the `30.98 ms` step)** because default `bkv=32768` executed 32K-token VPU masking/dequant tiles on every sequence regardless of actual length (spiking Vector ALUs `12×` to `36.79%` and lowering HBM bandwidth utilization to `20.34%`).

2. **Run 2 (`vllm_fp8_8x_tp2_512k_fp8kv`, Online FP8 `self_attn,mlp`, Default `bkv=32768`) — Partial Win:**
   - Halved all 52 layers of dense weights (`26.19 → 14.47 GiB/TC`, `+21.6%` KV capacity) and engaged native TPU v7x FP8 systolic execution (`93.6–97.1%` FP8 MXU cycles).
   - Cut `c=1` TPOT **`-34.7%` (`10.14 → 6.62 ms`)** and `512K c=1` TPOT to `7.39 ms`, but `1K/512 c=512` only rose `+15.8%` (`13,960.0 → 16,164.6 tok/s`) because default `bkv=32768` still dominated `decode_c64`.

3. **Run 3 (`vllm_fp8_8x_tp2_512k_bkv1024`, Online FP8 + `VLLM_TPU_RPA_DECODE_MAX_BKV=1024`) — Autoregressive Throughput Champion:**
   - **What worked (`muse_glimmer_vllm_fp8_8x_tp2_bkv1024_xprof.md`):** Capping decode KV tile size via `VLLM_TPU_RPA_DECODE_MAX_BKV=1024` cut `decode_c64` `RPAd` time **`5.84×` (`20.250 → 3.453 ms/step`, `-16.80 ms/step`)**, dropped VPU utilization `3.12×` (`23.54% → 7.55%`), and lifted **`1K/512 c=512` to `29,562.5 tok/s` (`2.12×` vs BF16, `1.83×` vs FP8 default `bkv=32768`)** and `128/128 c=256` to **`25,385.4 tok/s`** (`2.29×` vs BF16). Also improved `c=1` TPOT to **`6.19 ms`** (`161.5 tok/s/user`, `158.6 tok/s` aggregate).
   - **Tradeoff measured honestly:** At `256K–512K` context (`c=1/c=8`), smaller `bkv=1024` increases per-layer Full-attention loop iterations, raising `512K c=1` TPOT from `7.39 ms` (Run 2) to `11.30 ms` (Run 3). For pure `>=256K` low-batch decode on vLLM, default `bkv` avoids this penalty; alternatively, SGLang Opt 2 holds `8.55 ms` TPOT at `512K` with `1.49×` faster TTFT.

4. **Run 4 (`vllm_nvfp4_8x_tp2_512k_bkv1024`, Pre-quantized NVFP4 `W4A16`) — Did Not Beat Online FP8:**
   - Required `patches/patch_nvfp4_vocab_embedding.py`, which adds `VllmNvfp4EmbeddingMethod` to load the checkpoint's W4A16_NVFP4-quantized `embed_tokens` and `lm_head` (`uint8` packed FP4 + `E4M3` block-16 scales + `f32` global scale) and dequantizes them chunk-by-chunk to BF16 after loading. Passed GSM8K (`96/100`) and Needle (`5/5`, `444,518` actual tokens) with `0` errors.
   - **Why NVFP4 trailed FP8 on both speed and peak HBM (`muse_glimmer_vllm_nvfp4_vs_fp8_xprof.md`):** TPU v7x executes NVFP4 linear layers as **`W4A16`** (software VPU dequantization to BF16 MXU rather than native FP8 `W8A8` systolic ops). Across every cell, software FP4 dequantization outweighed the weight-byte reduction: `1K/512 c=1` regressed `6.19 → 8.01 ms`, `1K/512 c=512` fell `29,562.5 → 21,656.2 tok/s` (`-26.7%`), and `512K c=8` TTFT rose `68.44 s → 85.34 s`. On HBM, 52-layer NVFP4 decoder weights + upcast `f32` scales consume **`8.79 GiB/TC`** (`5.86 GiB` FP4 + `2.93 GiB` `f32` scales; **`11.54 GiB/TC`** total static including `2.50 GiB` BF16 `embed_tokens` + `lm_head` and `0.25 GiB` RoPE vs. `14.47 GiB/TC` for Online FP8), adding only **`+4.44%`** KV capacity (`68.74` vs. `65.82 GiB`) while **increasing peak HBM by `+5.60 GiB/TC`** (`87.42` vs. `81.82 GiB`, **`-5.61 GiB` less free HBM**) because XLA stack reservation jumped `7.49×` (`6.44` vs. `0.86 GiB`). Online FP8 therefore dominates NVFP4 on both throughput and free HBM headroom on `vllm-torchtpu`.

5. **Run 5 (`vllm_fp8_dflash2_k15_8x_tp2_128k_bkv1024`, Online FP8 + DFlash-2 Speculative Decoding) — Interactive Leader:**
   - Required `patches/patch_dflash2_tpu.py`, which patches (i) `tpu_platform.py` (`UNSUPPORTED_DFLASH2_ARCHITECTURES` allowlist), (ii) `spec_decode/dflash2.py` (wires TPU `DFlashGroupedConv`, `CandidateSelector`, and `candidate_head_hbm_bytes` in `load_model()`), and (iii) `spec_decode/utils.py` (`SupportsMultiModal` `embed_tokens`/`lm_head` lookup fallback). Passed GSM8K (`96/100` in `5.52 s`) and Needle `32K–120K` (`3/3`, `106,741` actual max tokens).
   - **What worked (`muse_glimmer_vllm_fp8_dflash2_k15_xprof.md`):** On natural English/code/math prompts (`natural_text_spec_bench.json`, `~30` in / `512` out tokens), achieved **`397.1 tok/s/user`** (`392.3 tok/s` agg, **`2.52 ms`** TPOT, `3.24` mean tokens/step) at `c=1` — **`2.46×`** matched per-user/TPOT speedup vs. Run 3 FP8 autoregressive (`161.5 tok/s/user`, `6.19 ms` TPOT; `2.44×` vs. `128/128 c=1` `162.9 tok/s/user`), **`395.8 tok/s/user`** at `c=8` (`2,538.1 tok/s`), and **`10,585.6 tok/s`** at `c=64` (`224.7 tok/s/user`, `4.45 ms` TPOT). An extended high-concurrency natural-text sweep (`natural_text_spec_bench_ext.json`, higher acceptance `3.46` tok/step) reached **`18,794.4 tok/s`** at `c=128` (`189.6 tok/s/user`). On synthetic `1K/512`, reached `40,901.9 tok/s` (`c=256`).
   - **What regressed:** On short-prompt burst `128/128 c=256`, chunked-prefill/spec queueing dropped throughput to `10,500.3 tok/s` (`1,491 ms` TTFT) vs. autoregressive `25,385.4 tok/s`.

6. **Run 6 (`vllm_fp8_2x_tp8_1m_bkv1024`, `2×TP=8` `1M` Context, `--max-num-batched-tokens 16384`) — Verified Cold `1,048,576`-Token Serving:**
   - Sharded each replica across one full 4-chip host (`8` TensorCores, `2` replicas across `v7x-8`), passing GSM8K `97/100` and Needle **`5/5` (`128K, 256K, 512K, 768K, 999,190` actual tokens)**.
   - **Cold (`hit=0.0`) vs. Warm Prefix-Cache Separation:** The original `run_muse_tp8_1m_auto.sh` sweep ran progressively longer prompts (`128K → 256K → 512K → 768K → 1M` and `512 → 1K`) with the same seed without flushing `/reset_prefix_cache`, causing `50.0%–78.6%` prefix-cache hits on those initial files (`isl1m_osl256_c1.json` had `hit=0.7864` → `25.61 s` TTFT; `isl512k_osl256_c1.json` had `hit=0.5000` → `17.56 s`; `isl1k_osl512_c1.json` had `hit=0.4972`). Dedicated `hit=0.0` cold cells (`*_cold.json`) were subsequently recorded in the same run directory (`scripts/run_muse_tp8_1m_auto.sh` now flushes `/reset_prefix_cache` automatically before every cold cell):
     - **True cold (`hit=0.0`) `2×TP=8` results:** `256K c=1`: **`10.42 s` TTFT / `6.64 ms` TPOT / `21.14 tok/s`**; `512K c=1` (`isl=524,288` vs `520,000` on `8×TP=2`): **`27.44 s` TTFT / `9.14 ms` TPOT / `8.60 tok/s`** (**`2.49×`** faster cold TTFT than vLLM `8×TP=2` `68.37 s`, **`1.63×`** faster than SGLang Opt 2 `44.77 s`); `768K c=1`: **`51.07 s` TTFT / `11.63 ms` TPOT / `4.74 tok/s`**; `1M c=1` (`1,000,006` tokens): **`75.20 s` TTFT / `13.72 ms` TPOT / `3.25 tok/s`** (independently corroborated by cold Needle latencies: `27.77 s` @ `523K`, `49.97 s` @ `784K`, `68.87 s` @ `999K`).
     - **Warm prefix-hit `2×TP=8` results (for reference):** `50.0%` hit @ `256K`: `6.29 s` / `32.03 tok/s`; `50.0%` hit @ `512K`: `17.56 s` / `12.87 tok/s`; `66.7%` hit @ `768K`: `24.63 s` / `9.27 tok/s`; `78.6%` hit @ `1M`: `25.61 s` / `8.79 tok/s`.
   - **Decode latency (`muse_glimmer_vllm_fp8_tp8_vs_tp2_xprof.md`):** On cold `512/256 c=1` (`hit=0.0`), `TP=8` cut decode TPOT to **`4.14 ms`** (`241.6 tok/s/user`, `233.9 tok/s` agg; `4.11 ms` on `128/128 c=1`, `4.15 ms` on `1K/512 c=1`), **`1.49×`** faster decode than `8×TP=2` (`6.19 ms`), at the expected `TP=8` high-batch throughput cost (`4×` KV head replication since `n_kv=2 < TP=8` and 2D ICI AllReduce overhead).

### B. `sglang-torchtpu` Progression (`Run 7 → Run 10`)

7. **Run 7 (`sglang_fp8_8x_tp2_512k`, Baseline, `--page-size 256`) — Long-Context Edge + `c=512` SMEM Cliff:**
   - Immediately outperformed vLLM `8×TP=2` at `32K..512K` (`512K c=8`: `36.3` vs `28.5 tok/s`, `52.89 s` vs `68.44 s` TTFT) with GSM8K `97/100` and Needle `5/5` (`502,310` actual tokens), **but collapsed `3.3×` from `c=256` (`20,410.1 tok/s`) to `c=512` (`6,176.4 tok/s`, `80.27 ms` TPOT)** when `page_size=256` at `bs=64/replica` exceeded TPU v7x's `512 KiB` SMEM page-index limit.

8. **Run 8 (`sglang_fp8_opt1_8x_tp2_512k`, `--page-size 512`, `RPA_EXP2_SOFTMAX=1`, `RPA_SKIP_FULL_TILE_MASK=1`, `SMALL_M=1`) — `3.99×` Cliff Fix + Low-Batch Regression Diagnosed:**
   - **What worked (`sglang_fp8_opt1_8x_tp2_xprof.md`):** Doubling `--page-size 256 → 512` halved page-table SMEM (`256.25 KiB < 512 KiB`), **jumping `1K/512 c=512` `3.99×` (`6,176.4 → 24,659.3 tok/s`)**, cutting active `RPAd` `-29.8%`, `32K` Full `RPAm` `-17.6%`, and `512K c=1` TTFT `-14.2%` (`51.8 s → 44.5 s`).
   - **What regressed & why:** `c=1` TPOT regressed `+0.74 ms/step` (`8.08 → 8.82 ms`). XProf pinned 100% of the regression to **`SGLANG_TPU_ENABLE_FP8_LINEAR_SMALL_M_KERNEL=1`**: Pallas `small_m` kernels ran slower on large MLP weights (`gate_up` `54.8` vs. `43.4 µs/L` in Run 7 Base / `43.2 µs/L` in Run 9 Opt 2) and broke XLA weight-prefetch overlap, spiking HBM→VMEM `copy-done` stalls **`18.7×` (`0.045 → 0.840 ms/step`)**.

9. **Run 9 (`sglang_fp8_opt2_8x_tp2_512k`, `--page-size 512`, `SMALL_M=0`, Clean `DVFS=7`) — Long-Context Autoregressive Champion:**
   - **XProf Confirmation (`sglang_fp8_opt2_8x_tp2_xprof.md`):** Setting `SGLANG_TPU_ENABLE_FP8_LINEAR_SMALL_M_KERNEL=0` eliminated `100%` of Run 8's regression: `decode_bs1` dropped **`-0.895 ms/step` (`8.762 → 7.867 ms`)**, `copy-done` stalls collapsed **`20.7×` (`0.840 → 0.0407 ms/step`)**, async overlap rose `87.49% → 95.71%`, and `RMSNorm` fell `-29.3%`. Achieved the best `8×TP=2` long-context performance across every length `32K..512K` (`512K c=8`: **`41.5 tok/s`**, `45.94 s` TTFT, `8.59 ms` TPOT; `128/128 c=256`: **`22,188.1 tok/s`**; Needle `5/5`, `444,518` actual tokens).
   - *Capture & prefix-cache notes:* (a) In both Run 8 and Run 9 XProf captures, `decode_bs64` observed `bs=25` padded to bucket `32` because `c=256` across 4 internal DP replicas completed prefill in waves before the `4.5 s` trigger; elimination of the `bs=64` SMEM cliff was directly verified in `prefill_32k` (`seqs=64, page_size=512, num_page_indices=65600 = 256.25 KiB < 512 KiB`) and end-to-end (`1K/512 c=512` `3.59–3.99×`). (b) On Run 9's `pc_*` cells, `sglang:cache_hit_rate` delta recorded `0.0` (vs. `+0.75` on Run 7 Base), explaining Opt 2's lower `pc_isl8k_p6144_hr100_c64` throughput (`4,522.2` vs. `5,296.1 tok/s`).

10. **Run 10 (`sglang_fp8_dflash2_8x_tp2_128k`, Native SGLang DFlash-2, 4× Independent `TP=2, DP=1` per Host) — Zero-Patch Speculative Parity & Burst Leader:**
    - **Three concrete systems fixes required to bring up native SGLang DFlash-2 cleanly (zero source edits):**
      1. *Mesh isolation:* Passing `--tp-size 2 --dp-size 4` with `--speculative-algorithm DFLASH` failed in `twoshot_all_reduce.py:27` (`ValueError: Pallas mesh shape (2,) product (2) must match the process group size (8)`). Launching **4 independent `TP=2, DP=1` servers per host** via `SGLANG_TPU_PD_COLOCATED=1` + `--base-gpu-id $((2*k))` + per-chip `TORCH_TPU_SLICEBUILDER_ADDRESSES` gave every replica a native `world_size == tp_size == 2` mesh.
      2. *Bidirectional draft attention:* `pallas_tpu_rpa_batched` only supports causal attention, whereas the 5-layer DFlash-2 draft uses bidirectional block attention (`causal=False`). Adding `--speculative-draft-attention-backend pallas_tpu_rpa_v3` kept `pallas_tpu_rpa_batched` on the 30B target while running bidirectional `pallas_tpu_rpa_v3` on the draft.
      3. *Draft KV ring bypass:* The opt-in `SGLANG_TPU_DFLASH_DRAFT_KV_RING=1` hit an upstream attribute mismatch (`TpuSpecVerifyInput` missing `committed_lens` in `block_spec_worker.py:335`). Setting `SGLANG_TPU_DFLASH_DRAFT_KV_RING=0` (default) booted cleanly with `0` code patches (`88.58/94.74 GiB` peak HBM / `6.16 GiB` free at `c=1` and `90.25/94.74 GiB` / `4.49 GiB` free at `bs=64/replica`, including `19.97 GiB` for the un-ringed 5-layer SWA-2048 Draft KV pool).
    - **Measured Results & XProf Attribution (`sglang_fp8_dflash2_8x_tp2_xprof.md`):** `GSM8K 95/100` in **`5.57 s`** (**`2.35×`** faster than Run 9 `13.08 s`), Needle `3/3` (`106,741` actual max tokens in `4.74 s`), Natural-Text `c=1`: **`387.1 tok/s/user`** (`380.1 tok/s` agg, **`2.58 ms`** TPOT, `3.12` tok/step, **`3.07×`** matched per-user/TPOT speedup vs. Run 9 `126.1 tok/s/user`), `c=8`: **`2,554.4 tok/s`** (`385.2 tok/s/user`), `c=64`: **`10,204.8 tok/s`** (`203.5 tok/s/user`, `4.92 ms` TPOT). Synthetic bursts hit **`27,969.5 tok/s`** on `128/128 c=256` (**`2.66×`** vs. vLLM DFlash-2) and **`30,208.4 tok/s`** on `1K/512 c=512`. XProf confirmed `natural_decode_c1` runs at **`7.931 ms` p50 F2F** (`8.016 ms` mean; `0.0%` step-time penalty vs. Run 9 autoregressive `7.933 ms` and `-0.174 ms` / `-2.15%` faster on TPU than vLLM Run 5's `8.105 ms`), because `twoshot_all_reduce_tp2` (`2.60` vs. `5.41 µs/call`), FP8 5-layer drafter (`1.384 ms`, `-513 µs` vs. vLLM BF16 drafter), and FP8 `fc` + direct `_fused_rope_write` (`0.101 ms`) offset SGLang's `+635 µs` Target `RPAm` cost, while vLLM's `+2.6%` `c=1` per-user edge (within `n=1` variance) comes from higher natural acceptance (`3.24` vs. `3.12` tok/step). At `bs=64/replica` (`T=1024`, `74.45 ms` p50 F2F, `45.36%` Avg MXU Busy), XProf pinpointed three high-batch scaling bottlenecks: Target `batched_rpa` `RPAm-p512-b1-q768-k512` (`33.02 ms`, `44.4%` of step; `4.91×` slower/layer than Draft `pallas_tpu_rpa_v3`), full-vocab `f32[1024,202048]` Target logits + SparseCore transpose + FP32 argmax (`4.58 ms`, `+1.54 GiB`), and Draft `topk.2` flipping to batch-minor `{0,1}` layout (`3.35 ms`, `61.5×` jump).
    - *Prefix-cache routing note:* On `pc_isl8k_p6144_hr100_c64` (`1,558.7 tok/s`) and `pc_isl32k_p28k_hr100_c32` (`720.0 tok/s`), Run 10's runner enabled `prefix_router.py --mode prefix_hash` over `8` independent endpoints with `num_prefix_groups=1`, which hashes all `c=64` (or `c=32`) concurrent requests onto **1 of 8 chips** (leaving 7 chips idle). By contrast, Run 5 vLLM kept `least_inflight` (spreading across all 8 chips, achieving `66.7%` cache hit rate and `8,760.8` / `3,358.4 tok/s`), and Runs 7–9 SGLang hashed across only 2 pod-level endpoints (`4` internal DP ranks/pod). For single-tenant shared-prefix workloads across independent replicas, bounded-load or `least_inflight` routing should be used instead of unbounded `prefix_hash`.

---

## 2. Complete Per-Cell Benchmark Tables (`results/v7x-8/`)

### A. Output Throughput (`output_tok_s`, Slice Total Across 8 TPU v7x Chips, Verified Cold Sweeps)

| Cell | R1 vBF16 | R2 vFP8 | R3 vFP8 `bkv1024` | R4 vNVFP4 | R5 vDFl2 | R6 vTP8 `1M` (cold `hit=0`) | R7 sBase | R8 sOpt1 | R9 sOpt2 | R10 sDFl2 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `isl128_osl128_c1` | 97.9 | 149.1 | 160.2 | 122.9 | 917.7 | 237.0 | 121.1 | 111.6 | 123.7 | **937.7** |
| `isl128_osl128_c64` | 4,938.2 | 6,778.2 | 9,036.3 | 6,960.0 | 12,886.7 | 8,386.8 | 7,123.2 | 6,385.2 | 7,130.2 | **22,996.0** |
| `isl128_osl128_c256` | 11,090.7 | 13,828.9 | 25,385.4 | 18,702.6 | 10,500.3 | — | 18,659.5 | 20,409.0 | 22,188.1 | **27,969.5** |
| `isl512_osl256_c1` | 97.2 | 148.5 | 159.2 | 121.3 | **1,206.3** | 233.9 | 121.2 | 111.4 | 123.6 | 1,166.9 |
| `isl512_osl256_c64` | 4,821.7 | 6,751.9 | 8,816.3 | 6,634.8 | 17,421.4 | 7,246.7 | 6,842.5 | 6,684.8 | 7,195.6 | **22,803.4** |
| `isl512_osl256_c256` | 10,673.1 | 13,432.4 | 24,396.5 | 17,223.2 | **31,431.7** | — | 20,463.4 | 20,789.3 | 20,972.1 | 29,289.9 |
| `isl1k_osl512_c1` | 97.2 | 148.5 | 158.6 | 121.1 | **1,084.7** | 236.9† | 121.6 | 111.7 | 123.9 | 1,025.2 |
| `isl1k_osl512_c64` | 4,835.9 | 6,777.9 | 8,506.6 | 6,468.1 | **32,202.8** | 7,200.6† | 7,011.9 | 6,727.8 | 7,325.0 | 21,063.1 |
| `isl1k_osl512_c256` | 10,865.3 | 13,758.3 | 22,158.1 | 16,078.0 | **40,901.9** | — | 20,410.1 | 22,727.4 | 22,476.8 | 28,042.2 |
| `isl1k_osl512_c512` | 13,960.0 | 16,164.6 | 29,562.5 | 21,656.2 | **36,717.9** | — | 6,176.4 | 24,659.3 | 22,159.0 | 30,208.4 |
| `isl8k_osl1k_c1` | 94.7 | 144.0 | 151.8 | 115.4 | **1,174.9** | — | 119.6 | 109.9 | 121.9 | 1,037.3 |
| `isl8k_osl1k_c32` | 2,524.9 | 3,670.9 | 3,967.6 | 2,953.7 | **16,064.1** | — | 3,569.2 | 3,261.9 | 3,469.9 | 11,297.4 |
| `isl8k_osl1k_c128` | 6,257.2 | 8,342.9 | 9,581.2 | 6,643.9 | **16,197.5** | — | 10,482.0 | 9,746.1 | 10,335.9 | 12,820.3 |
| `isl32k_osl1k_c1` | 81.5 | 119.7 | 128.4 | 93.8 | **534.1** | — | 108.3 | 100.6 | 110.3 | 491.5 |
| `isl32k_osl1k_c16` | 1,096.4 | 1,560.8 | 1,675.5 | 1,197.0 | **4,924.2** | — | 1,643.6 | 1,513.1 | 1,534.4 | 4,387.8 |
| `isl32k_osl1k_c64` | 2,332.8 | 3,083.8 | 3,340.2 | 2,188.9 | **5,609.4** | — | 3,721.4 | 3,737.4 | 3,945.4 | 4,741.2 |
| `isl64k_osl256_c1` | 39.8 | 54.2 | 55.3 | 35.3 | 80.1 | — | 55.8 | 54.8 | 58.0 | **91.9** |
| `isl64k_osl256_c16` | 399.8 | 530.2 | 533.6 | 330.8 | 653.8 | — | 588.9 | 588.0 | 611.4 | **758.2** |
| `isl128k_osl256_c1` | 21.6 | 27.5 | 27.4 | 18.1 | — | **44.4** | 30.8 | 32.0 | 33.1 | — |
| `isl128k_osl256_c8` | 172.1 | 218.3 | 217.3 | 144.8 | — | 105.9† | 238.9 | 245.8 | **254.8** | — |
| `isl256k_osl256_c1` | 9.3 | 10.9 | 10.8 | 7.8 | — | **21.1** *(cold)* | 14.2 | 14.7 | 15.2 | — |
| `isl256k_osl256_c8` | 73.9 | 86.9 | 85.8 | 62.3 | — | — | 103.0 | 111.7 | **114.8** | — |
| `isl512k_osl256_c1` | 3.3 | 3.6 | 3.6 | 2.9 | — | **8.6** *(cold)* | 4.7 | 5.5 | 5.5 | — |
| `isl512k_osl256_c8` | 26.2 | 28.9 | 28.5 | 22.9 | — | — | 36.3 | 40.7 | **41.5** | — |
| `isl768k_osl256_c1` | — | — | — | — | — | **4.7** *(cold)* | — | — | — | — |
| `isl1m_osl256_c1` | — | — | — | — | — | **3.3** *(cold)* | — | — | — | — |
| `pc_isl8k_p0_hr0_c64` | 2,712.9 | 3,789.6 | 4,066.0 | 2,479.5 | **6,431.6** | — | 3,958.7 | 3,855.7 | 3,929.0 | 4,521.9 |
| `pc_isl8k_p6144_hr100_c64` | 3,724.6 | 5,187.4 | 5,742.9 | 3,938.8 | **8,760.8** | — | 5,296.1 | 5,154.8 | 4,522.2‡ | 1,558.7* |
| `pc_isl32k_p0_hr0_c32` | 852.5 | 1,155.3 | 1,201.0 | 710.3 | **1,521.5** | — | 1,286.8 | 1,259.3 | 1,395.7 | 1,460.5 |
| `pc_isl32k_p28k_hr100_c32` | 1,364.4 | 1,826.8 | 2,089.6 | 1,373.7 | **3,358.4** | — | 2,301.6 | 2,200.1 | 1,937.8‡ | 720.0* |

*\*Single-group `prefix_hash` pinned all concurrent requests onto 1 of 8 independent chips; see Section 1B note 10. †Run 6 cells with partial prefix-cache reuse from earlier sweeps (`isl1k_osl512_c1`: `49.7%` hit; `isl1k_osl512_c64`: `50.1%` hit; `isl128k_osl256_c8`: `13.1%` hit). ‡Run 9 recorded `0.0` `sglang:cache_hit_rate` delta on `pc_*` cells.*

### B. Run 6 (`2×TP=8`, `1M` Context) Complete Cold (`hit=0.0`) vs. Warm Prefix-Hit Breakdown

| Run 6 JSON File | Prefix Hit Rate | Output Throughput | TTFT p50 | TPOT Mean |
| :--- | ---: | ---: | ---: | ---: |
| `isl256k_osl256_c1_cold.json` *(cold)* | `0.0%` | `21.14 tok/s` | **`10.42 s`** | `6.64 ms` |
| `isl512k_osl256_c1_cold.json` *(cold)* | `0.0%` | `8.60 tok/s` | **`27.44 s`** | `9.14 ms` |
| `isl768k_osl256_c1_cold.json` *(cold)* | `0.0%` | `4.74 tok/s` | **`51.07 s`** | `11.63 ms` |
| `isl1m_osl256_c1_cold.json` *(cold)* | `0.0%` | `3.25 tok/s` | **`75.20 s`** | `13.72 ms` |
| `isl256k_osl256_c1.json` *(warm cache)* | `50.0%` | `32.03 tok/s` | `6.29 s` | `6.66 ms` |
| `isl512k_osl256_c1.json` *(warm cache)* | `50.0%` | `12.87 tok/s` | `17.56 s` | `9.13 ms` |
| `isl768k_osl256_c1.json` *(warm cache)* | `66.7%` | `9.27 tok/s` | `24.63 s` | `11.67 ms` |
| `isl1m_osl256_c1.json` *(warm cache)* | `78.6%` | `8.79 tok/s` | `25.61 s` | `13.75 ms` |
| `isl1m_osl256_c2.json` *(warm cache)* | `63.1%` | `7.42 tok/s` | `33.70 s` | `13.72 ms` |
| `isl128_osl128_c16.json` / `isl1k_osl512_c128.json` | `0.0%` / `26.0%` | `3,314.7` / `9,057.9 tok/s` | `46.0` / `836.9 ms` | `4.46` / `12.32 ms` |
| `isl256k_osl256_c4.json` / `isl512k_osl256_c2.json` | `31.5%` / `81.2%` | `49.31` / `39.76 tok/s` | `10.45` / `1.03 s` | `21.81` / `9.13 ms` |
| `pc_isl256k_p224k_hr100_c4.json` / `pc_isl512k_p448k_hr100_c2.json` | `87.5%` / `87.5%` | `94.10` / `35.59 tok/s` | `5.34` / `8.78 s` | `22.42` / `21.90 ms` |

---

## 3. Archived `tpu-agent-suite` Analytical & XProf Reports

Every optimization hypothesis and hardware attribution above is backed by full offline `xprof 2.24.4` and analytic roofline reports under [`results/v7x-8/tpu-agent-suite/`](results/v7x-8/tpu-agent-suite/):

- **Analytic Roofline (`tpu-roofline`):** [`muse_glimmer_1_5_30b_v7x8_roofline.md`](results/v7x-8/tpu-agent-suite/roofline/muse_glimmer_1_5_30b_v7x8_roofline.md)
- **vLLM BF16 `8×TP=2` Baseline XProf:** [`muse_glimmer_vllm_bf16_8x_tp2_xprof.md`](results/v7x-8/tpu-agent-suite/diagnostics/muse_glimmer_vllm_bf16_8x_tp2_xprof.md)
- **vLLM Online FP8 `bkv=1024` XProf:** [`muse_glimmer_vllm_fp8_8x_tp2_bkv1024_xprof.md`](results/v7x-8/tpu-agent-suite/diagnostics/muse_glimmer_vllm_fp8_8x_tp2_bkv1024_xprof.md)
- **vLLM NVFP4 `W4A16` vs. FP8 XProf:** [`muse_glimmer_vllm_nvfp4_vs_fp8_xprof.md`](results/v7x-8/tpu-agent-suite/diagnostics/muse_glimmer_vllm_nvfp4_vs_fp8_xprof.md)
- **vLLM DFlash-2 vs. FP8 XProf:** [`muse_glimmer_vllm_fp8_dflash2_k15_xprof.md`](results/v7x-8/tpu-agent-suite/diagnostics/muse_glimmer_vllm_fp8_dflash2_k15_xprof.md)
- **vLLM `2×TP=8` (`1M`) vs. `8×TP=2` XProf:** [`muse_glimmer_vllm_fp8_tp8_vs_tp2_xprof.md`](results/v7x-8/tpu-agent-suite/diagnostics/muse_glimmer_vllm_fp8_tp8_vs_tp2_xprof.md)
- **SGLang Opt 1 (`ps=512`, `SMALL_M=1`) XProf:** [`sglang_fp8_opt1_8x_tp2_xprof.md`](results/v7x-8/tpu-agent-suite/diagnostics/sglang_fp8_opt1_8x_tp2_xprof.md)
- **SGLang Opt 2 (`ps=512`, `SMALL_M=0`) XProf:** [`sglang_fp8_opt2_8x_tp2_xprof.md`](results/v7x-8/tpu-agent-suite/diagnostics/sglang_fp8_opt2_8x_tp2_xprof.md)
- **SGLang Native DFlash-2 (`8×TP=2`) XProf:** [`sglang_fp8_dflash2_8x_tp2_xprof.md`](results/v7x-8/tpu-agent-suite/diagnostics/sglang_fp8_dflash2_8x_tp2_xprof.md)

---

## 4. Compatibility Patches (`patches/`)

- [`patches/patch_nvfp4_vocab_embedding.py`](patches/patch_nvfp4_vocab_embedding.py): Adds `VllmNvfp4EmbeddingMethod` to `vllm_torchtpu/layers/adapter/quantization/modelopt_mixed.py` (and wires `quant_config` onto `embed_tokens` when needed) so W4A16_NVFP4-quantized `embed_tokens` and `lm_head` weights in `Muse-Glimmer-1.5-30B-NVFP4` load cleanly and dequantize chunk-by-chunk to BF16 after loading.
- [`patches/patch_dflash2_tpu.py`](patches/patch_dflash2_tpu.py): Enables DFlash-2 block speculative decoding (`Muse-Glimmer-1.5-30B-assistant`) on `vllm-torchtpu` by updating `tpu_platform.py` (`UNSUPPORTED_DFLASH2_ARCHITECTURES` allowlist), wiring TPU `DFlashGroupedConv`/`CandidateSelector`/`candidate_head_hbm_bytes` in `spec_decode/dflash2.py`, and adding `SupportsMultiModal` `embed_tokens`/`lm_head` lookup fallback in `spec_decode/utils.py`.
- **`sglang-torchtpu`:** Zero source patches required across all 4 SGLang runs (Runs 7–10, including native DFlash-2).

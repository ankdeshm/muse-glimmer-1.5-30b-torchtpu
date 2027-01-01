# Analytic Roofline Report: `meta-models/Muse-Glimmer-1.5-30B` on Cloud TPU `tpu7x-8` (`2x2x2`)

**Provenance:** Every performance figure below is **modelled** analytically from model shapes (`config.json`), Cloud TPU v7x hardware specifications, and interconnect/memory physics. No TPU workload was executed.

## Reproduce Commands

```bash
# 1. Verify roofline.py selftest (50 unit checks)
python3 <tpu-agent-suite>/scripts/tpu-roofline/roofline.py --selftest

# 2. Deterministic sol_analyzer --e2e_sweep across all 6 context regimes (tpu7x=2x2x2, 16 TCs)
CFG=results/v7x-8/config.json
CLI=<tpu-agent-suite>/scripts/sol_analyzer/cli.py
OUT=<tpu-agent-suite-artifacts>

python3 "$CLI" --e2e_sweep --hf_config "$CFG" --hardware tpu7x=2x2x2 --min_tp 1 --gpu_memory_utilization 0.90 --concurrency 256 --isl 1024    --osl 512  --chunk_budget 8192 --json_out "$OUT/sol_e2e_sweep_short_1k_512.json"
python3 "$CLI" --e2e_sweep --hf_config "$CFG" --hardware tpu7x=2x2x2 --min_tp 1 --gpu_memory_utilization 0.90 --concurrency 128 --isl 8192    --osl 1024 --chunk_budget 8192 --json_out "$OUT/sol_e2e_sweep_mid_8k_1k.json"
python3 "$CLI" --e2e_sweep --hf_config "$CFG" --hardware tpu7x=2x2x2 --min_tp 1 --gpu_memory_utilization 0.90 --concurrency 32  --isl 131072  --osl 256  --chunk_budget 8192 --json_out "$OUT/sol_e2e_sweep_long_128k_256_c32.json"
python3 "$CLI" --e2e_sweep --hf_config "$CFG" --hardware tpu7x=2x2x2 --min_tp 1 --gpu_memory_utilization 0.90 --concurrency 16  --isl 262144  --osl 256  --chunk_budget 8192 --json_out "$OUT/sol_e2e_sweep_ultralong_256k_256_c16.json"
python3 "$CLI" --e2e_sweep --hf_config "$CFG" --hardware tpu7x=2x2x2 --min_tp 1 --gpu_memory_utilization 0.90 --concurrency 16  --isl 524288  --osl 256  --chunk_budget 8192 --json_out "$OUT/sol_e2e_sweep_ultralong_512k_256_c16.json"
python3 "$CLI" --e2e_sweep --hf_config "$CFG" --hardware tpu7x=2x2x2 --min_tp 1 --gpu_memory_utilization 0.90 --concurrency 16  --isl 1048576 --osl 256  --chunk_budget 8192 --json_out "$OUT/sol_e2e_sweep_ultralong_1m_256_c16.json"

# 3. Path B per-layer op floor and Model 1 vs Model 2 serving comparison (8K/1K, TP=2 x DP=8)
RL=<tpu-agent-suite>/scripts/tpu-roofline
python3 "$RL/roofline.py" "$OUT/muse_glimmer_bf16_tp2_8k1k.json" --layer-csv "$OUT/muse_glimmer_bf16_tp2_8k1k.layers.csv" > "$OUT/muse_glimmer_bf16_tp2_8k1k.raw.txt"
python3 "$RL/roofline.py" "$OUT/muse_glimmer_fp8_tp2_8k1k.json"  --layer-csv "$OUT/muse_glimmer_fp8_tp2_8k1k.layers.csv"  > "$OUT/muse_glimmer_fp8_tp2_8k1k.raw.txt"
python3 "$RL/roofline_data.py" --run "$OUT/muse_glimmer_bf16_tp2_8k1k.json" "$OUT/muse_glimmer_bf16_tp2_8k1k.layers.csv" -o "$OUT/roofline_data_bf16_tp2_8k1k.json"
python3 "$RL/roofline_data.py" --run "$OUT/muse_glimmer_fp8_tp2_8k1k.json"  "$OUT/muse_glimmer_fp8_tp2_8k1k.layers.csv"  -o "$OUT/roofline_data_fp8_tp2_8k1k.json"
python3 "$RL/serving.py" "$OUT/muse_glimmer_bf16_tp2_8k1k.json" --concurrency 128 --both
python3 "$RL/serving.py" "$OUT/muse_glimmer_fp8_tp2_8k1k.json"  --concurrency 128 --both
```

---

## Executive Takeaways

1. **Optimal Sharding Flips Across Context, Concurrency, and Precision:**
   - **Short/Mid-context moderate concurrency (`1K/512 @ c=256`, `8K/1K @ c=128`):** **`8×TP2` (`TP2xDP8`)** wins slice-wide throughput across BF16, FP8, and NVFP4 (`48,320 tok/s` at `1K/512` and `19,877 tok/s` at `8K/1K` in `fp8_full` L1; `54,545 tok/s` and `19,505 tok/s` in `nvfp4_w4a16` L1). `TP=2` stays intra-chip over TPU7x's 600–698 GB/s die-to-die (D2D) link with zero ICI hops and cleanly shards the 2 KV heads (`1 KV head/TC`).
   - **TP=4 ICI & KV-Replication Cliff:** Crossing from `TP=2` to `TP=4` jumps off-chip onto a single 1D ICI axis (`1.175 ms` vs `0.157 ms` per 109 MB prefill AllReduce — a **7.48× collective penalty**) and begins replicating KV heads (`n_kv = 2 < TP`), cutting throughput sharply and worsening FP8 `8K` TTFT (`156 ms → 203 ms`). `TP=8` (`2×TP8`, 2D ICI mesh) recovers 24% of collective latency vs `TP=4` and gives the lowest single-user TTFT (`143 ms` at `8K`, `2.50 s` at `128K`, `33.1 s` at `1M` in FP8) and lowest single-user TPOT (`1.00 ms` at `8K`, `1.99 ms` at `1M` in NVFP4 L1), at the cost of 4× KV head replication and 2–3× lower slice throughput.
   - **Long/Ultra-Long Context (`128K–1M`) and Saturated Mid Context:** **`16×TP1` (`TP1xDP16`)** flips ahead in FP8 throughput (`596 tok/s` at `128K @ c=32`, `233 tok/s` at `256K`, `84.8 tok/s` at `512K`, `26.5 tok/s` at `1M`; peak `50,496 tok/s` at `8K/1K @ c=2048`) because zero collectives maximize prefill MXU utilization, whereas **`8×TP2`** remains the global slice-wide **KV capacity peak** (up to **184 concurrent 1M-token sequences** on `tpu7x-8` in `NVFP4 + FP8 KV` at 90% HBM utilization, vs `160` on `16×TP1`, `96` on `4×TP4`, and `50` on `2×TP8`).
2. **NVFP4 (`W4A16`) vs FP8 (`W8A8`) Splits Sharply by Bottleneck:**
   - TPU7x publishes no native FP4 MXU peak TFLOP/s [^1], and in `vllm-torchtpu`, NVFP4 `Linear` layers execute as **W4A16** (BF16 MXU compute, `0.5625 B/param` weights for `fp4` + `fp8` `group_size=16` scales; `embed_tokens` and `lm_head` stay BF16) [^6].
   - In **HBM-bound single-user & low-concurrency decode**, NVFP4 W4A16 cuts `TP=2` decode latency **3.0× vs BF16** and **1.6× vs FP8** (`2.42 ms/tok` = `413 tok/s` L1, or `3.01 ms/tok` = `333 tok/s` with +24.3% VPU sub-channel dequant sensitivity [^7] vs `3.91 ms/tok` FP8 and `7.34 ms/tok` BF16 at `8K/1K`) and frees `+5.1 GiB/TC` over FP8 (`+16.8 GiB/TC` over BF16).
   - In **MXU-bound prefill and high-concurrency serving**, NVFP4 W4A16 hits the **BF16 MXU wall** (ridge point only **79 tokens/replica** vs **281** for BF16/FP8 W8A8), so `FP8 W8A8` beats `NVFP4 W4A16` by **1.5–1.6× on prefill TTFT** (`156 ms` vs `247–307 ms` at `8K`, `3.38 s` vs `4.82–6.00 s` at `128K`) and **1.4–1.9× on peak throughput** (`46.5K` vs `24.6–30.6K tok/s` at `8K/1K`). Closing that gap requires a W4A8 linear kernel (FP4→FP8 MXU) or native block-FP4 hardware (noted as near-term focus for TPUv8t [^5]).
3. **3:1 Hybrid SWA (`window=2048`) + GQA-2 Makes 1M Context Surprisingly Light on HBM:**
   - The 39 SWA layers cap at just **76.2 MiB/seq total** (`38.1 MiB/seq/TC` at `TP≥2`) in BF16 KV (**19.0 MiB/seq/TC** in FP8 KV). At `1M/256` (`1,048,832` tokens), SWA is **0.58%** of KV cache and the 13 full NoPE layers are **99.42%** — yielding a **3.98× KV reduction** vs a 52-layer full-attention model. One 1M-token sequence consumes just **6.54 GiB/TC** in BF16 KV (**3.27 GiB/TC** in FP8 KV) at `TP≥2`.
4. **DFlash2 Block-Parallel Speculative Decoding — Huge Single-User Win, Earlier Crossover on NVFP4:**
   - At `c_rep = 1` on `8×TP2` (`8K/1K`), 1-pass parallel block drafting (`B=16`, `L_draft=5`, `τ=6.0` accepted tokens/step) achieves **4.63×–5.17× single-user TPOT speedup** (`7.34 → 1.42 ms` BF16, `3.91 → 0.80 ms` FP8, `2.42 → 0.52 ms` NVFP4 — reaching `705 / 1,254 / 1,914 tok/s/user`), far ahead of sequential `K=15` MTP (`1.62×–2.88×`).
   - At high concurrency, once `c_rep × B` exceeds the MXU ridge point, rejected draft tokens degrade throughput: **`NVFP4 W4A16` loses throughput above `c_rep = 32` (`c_slice = 256`, `0.97×`, dropping to `0.48×` at `c=1024`)**, whereas **`FP8 W8A8` remains net-positive up to `c_rep = 64` (`c_slice = 512`, `1.24×`)** and crosses below `1.0×` at `c_rep = 96` (`c_slice = 768`).

---

## 1. Inputs & Model Parameter Audit

### 1.1 Model Shapes & Parameter Count (`config.json` vs Full Checkpoint)

Source: `results/v7x-8/config.json` plus TorchTPU/TorchTitan Muse-Glimmer 30B documentation [^8] [^9] (note: KB entries document `Muse-Glimmer-30B` and do not mention a `1.5` variant).

| Parameter / Component | Value | Source / Audit Note |
| :--- | :--- | :--- |
| Architecture | `MuseGlimmerForConditionalGeneration` (dense multimodal causal transformer) | `config.json` |
| Text decoder layers (`L`) | `52` total = **`39` `sliding_attention` (`window=2048`, RoPE `θ=500000`) + `13` `full_attention` (`layer_rope_theta=0`, NoPE)** in `[S, S, S, F] × 13` | `config.json` `text_config.layer_types`, `layer_rope_theta` |
| Hidden / FFN intermediate | `hidden_size = 6656`, `intermediate_size = 19968` (`3×D`, SwiGLU 3-proj, no bias) | `config.json` `text_config` |
| Attention heads | `32` Q heads, `2` KV heads (GQA `16:1`), `head_dim = 128`, `qk_scale_factor = 3.87`, `sliding_window = 2048` | `config.json` `text_config` |
| Vocabulary & context | `vocab_size = 202048`, `tie_word_embeddings = false`, `max_position_embeddings = 1048576` (1M), `final_logit_softcapping = 20.0` | `config.json` `text_config` |
| Text params (raw `config.json`, no `o_gate`) | **26.437B** (`52 × 456.68M` + `1.345B` embed + `1.345B` lm_head) → **52.87 GB (49.24 GiB) BF16** | Parsed directly by `sol_analyzer` & `roofline.py` |
| Attention output gate (`o_gate`) | **`+1.418B` params** (`52 × 6656 × 4096 = +27.26M/layer`, **`+5.36%`** text params) → **27.855B total = 55.71 GB (51.88 GiB) BF16** | Matches TorchTPU case study `~55.7 GB TPU HBM` [^8] [^9]; omitted from `config.json` keys |
| Vision tower + projector (est.) | `50` ViT layers (`d=1536`, `dff=8960`, `16` heads, `patch=14×14×2`) + projector (`4096 → 6144`) ≈ **1.94B** params → **~29.80B (~30B)** total multimodal | `config.json` `vision_config`; skipped when serving with `--language-model-only` |

**Per-TensorCore Weight Footprint (Text Decoder, WITH `o_gate` = 27.855B params; raw `config.json` 26.437B in parentheses):**

| Precision | Decoder Linear Bytes/Param | Embed / LM-Head | Total (GB / GiB) | `TP=1` /TC (GiB) | `TP=2` /TC (GiB) | `TP=4` /TC (GiB) | `TP=8` /TC (GiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BF16** (`W16A16`) | `2.0000 B` | BF16 / BF16 | `55.71 / 51.88` (`52.87 / 49.24`) | `51.88` (`49.24`) | `25.94` (`24.62`) | `13.06` (`12.39`) | `6.61` (`6.28`) |
| **FP8 Selective** (`W8A8`) | `1.0000 B` | BF16 / BF16 | `30.55 / 28.45` (`29.13 / 27.13`) | `28.45` (`27.13`) | `14.23` (`13.57`) | `7.16` (`6.82`) | `3.62` (`3.46`) |
| **FP8 Full** (`W8A8`) | `1.0000 B` | BF16 / FP8 | `29.20 / 27.20` (`27.78 / 25.88`) | `27.20` (`25.88`) | `13.60` (`12.94`) | `6.84` (`6.51`) | `3.46` (`3.30`) |
| **NVFP4 (`gs=16`)** (`W4A16`) | `0.5625 B` | BF16 / BF16 | `19.54 / 18.20` (`18.74 / 17.45`) | `18.20` (`17.45`) | `9.10` (`8.73`) | `4.57` (`4.39`) | `2.31` (`2.22`) |
| **FP4 Idealized** (`no scales`) | `0.5000 B` | BF16 / BF16 | `17.96 / 16.73` (`17.25 / 16.07`) | `16.73` (`16.07`) | `8.37` (`8.03`) | `4.21` (`4.04`) | `2.12` (`2.04`) |

*Note on `TP=4` and `TP=8` weights:* Because `num_key_value_heads = 2`, `k_proj` and `v_proj` replicate `2×` at `TP=4` and `4×` at `TP=8` (adding `+0.08 GiB` at `TP=4` and `+0.17 GiB` at `TP=8` in BF16; negligible for weights, critical for KV cache). Per `vllm-torchtpu` docs, checkpoints cannot quantize embeddings or `lm_head` [^6].

### 1.2 Hardware Specifications (`tpu7x-8`, Topology `2x2x2`)

Every hardware spec is taken from the TPU knowledge base (`hw/v7x/overview.md` and `cloud-tpu-7x`) [^1] [^2] [^3] [^4].

| Field | Per Chip | Per TensorCore (Chiplet) | Source & Date |
| :--- | :--- | :--- | :--- |
| Slice & Topology | `8` chips (`2×2×2` sub-cube 3D mesh, no OCS wraparound; 2 hosts × 4 chips) | **`16` TensorCores** (2 chiplets/chip, exposed as 2 separate devices, not MegaCore) | Cloud TPU 7x docs [^1] (retrieved 2026-12-30) |
| `peak_bf16` (Vendor L0) | `2,307 TFLOP/s` | **`1,153.5 TFLOP/s`** (`sol_analyzer` L1 xprof: `1,028.75 × 0.95 = 977.31 TFLOP/s`) | Cloud TPU 7x docs [^1] (retrieved 2026-12-30) |
| `peak_fp8` (Vendor L0) | `4,614 TFLOP/s` | **`2,307.0 TFLOP/s`** (`sol_analyzer` L1 xprof: `2,057.5 × 0.95 = 1,954.63 TFLOP/s`) | Cloud TPU 7x docs [^1], Ironwood Perf [^2] (checked 2026-10-25) |
| `peak_fp4` / `peak_int8` / `peak_int4` | **Not stated** | **Not stated** (no native FP4 MXU peak on TPU7x; NVFP4 Linear runs W4A16 on BF16 MXU) | Cloud TPU 7x docs [^1], `jax/_src/tpu_info.py` [^4], `vllm-torchtpu` quant docs [^6] |
| `hbm_capacity` | `192 GiB` physical | **`96 GiB`** physical (`86.4 GiB` @ 90% util; `81.6 GiB` @ 85% util; `1.5 GiB` reserve) | Cloud TPU 7x docs [^1] (retrieved 2026-12-30) |
| `hbm_bw` (Vendor L0) | `7,380 GB/s` (~7.37 TB/s) | **`3,690 GB/s`** (`sol_analyzer` L1 xprof sustained: `3,479 GB/s` + small-transfer LUT) | Cloud TPU 7x docs [^1] (retrieved 2026-12-30) |
| `d2d` / `d2d_bw` | `2` chiplets/chip, `6×` 1D ICI link | **`600 GB/s`** one-way (`sol_analyzer` calibrated: `698.4 GB/s`, `0.859 µs` hop) | Cloud TPU 7x docs [^1] (checked 2026-10-03) |
| `ici_bw` | `1,200 GB/s` bidir (`6` links × `200 GB/s` bidir) | **`100 GB/s`** one-way per link (`sol_analyzer` calibrated: `93.24 GB/s` eff., `2.515 µs` hop) | Cloud TPU 7x docs [^1] (retrieved 2026-12-30) |
| `peak_vpu_bf16` / `peak_vpu_fp32` | — | **`18.0 TFLOP/s` BF16 / `9.0 TFLOP/s` FP32** (estimate at ~2.2 GHz) | Scaling Book TPUs [^3] (checked 2026-10-25) |
| `mxu_min_dim` | `256 × 256` BF16 (`512 × 512` FP8 [^10]) | **`256`** (contracting dim ceil-pads to 256; `head_dim=128` pays 2× padding) | Cloud TPU System Arch [^2], Ironwood Paper [^10] |
| `vmem_per_core` / `sparsecore_vmem` | `128 MiB` VMEM / `4` SparseCores | `64 MiB` physical VMEM (`63.94 MiB` usable scoped limit); `8 MiB` per SparseCore | Ironwood Perf [^2], OpenXLA E1001, JAX `tpu_info.py` [^4] |
| Assumed modelling constants (`roofline.py`) | `kernel_efficiency=1.0`, `hop_latency=1e-6`, `d2d_hop_latency=1e-6`, `ici_contention=2.0`, `memory_utilization=0.92`, `resident_overhead_gb=4.0` | Carried from starting config `glm-5.2-fp8-8k1k-2x2x2.json` | Starting config `_provenance` |

**Verbatim `roofline.py` numerics default notice:**
```
! numerics defaulted to bf16 at: moe_weights, indexer_cache, indexer_qk, indexer_av, indexer_w_proj, indexer_w_proj_act, indexer_write, indexer_indices, expert_dispatch, expert_collect, router_logits, dcp_gather, dcp_lse, dcp_combine
```
*(All 14 defaulted sites belong to MoE/MLA/DSA/DCP components not present in dense GQA Muse-Glimmer.)*

### 1.3 Sharding Layouts & Context Regimes

- **Slice Layouts (`16` TensorCores on `tpu7x-8`):** `16×TP1` (`TP1xDP16`, 0 collectives), `8×TP2` (`TP2xDP8`, intra-chip D2D only), `4×TP4` (`TP4xDP4`, D2D + 1D ICI, 2× KV replication), `2×TP8` (`TP8xDP2`, D2D + 2D ICI, 4× KV replication).
- **Context Regimes (`mnbt = 8192`):** Short `1K/512` (`1024/512`, 1 chunk), Mid `8K/1K` (`8192/1024`, 1 chunk), Long `128K/256` (`131072/256`, 16 chunks), Ultra-Long `256K/256` (`262144/256`, 32 chunks), `512K/256` (`524288/256`, 64 chunks), `1M/256` (`1048576/256`, 128 chunks).

---

## 2. Headline Results: Dual SoL Ceilings, Precision × TP × Context Sweeps

### 2.1 `sol_analyzer --e2e_sweep` Summary Across All 6 Context Regimes (`tpu7x=2x2x2`, 90% HBM, `mnbt=8192`)

| Context Regime (`ISL/OSL @ c`) | Baseline BF16 Sharding & SoL (`L1` / `L0` tok/s) | Target Quantized (`fp8_full`) Sharding & SoL (`L1` / `L0` tok/s) | Sharding Flips? | Peak Capacity Frontier (`fp8_full`, L1 / Overlapped tok/s) |
| :--- | :--- | :--- | :---: | :--- |
| **Short `1K/512`** (`c=256`) | `TP2xDP8` — **26,344** / 29,314 | `TP2xDP8` — **48,320** / 55,162 | No | `TP2xDP8 @ c=2048` (`mns=256`, `mnbt=512`): **130,435** / 146,654 (`17.9/86.4 GiB`) |
| **Mid `8K/1K`** (`c=128`) | `TP2xDP8` — **11,012** / 12,440 | `TP2xDP8` — **19,877** / 23,061 | No | `TP1xDP16 @ c=2048` (`mns=128`, `mnbt=1024`): **50,496** / 50,496 (`38.2/86.4 GiB`) |
| **Long `128K/256`** (`c=32`) | `TP2xDP8` — **388.3** / 474.1 | `TP1xDP16` — **595.9** / 684.6 | **Yes** | `TP1xDP16 @ c=128` (`mns=8`, `mnbt=1024`): **676.2** / 676.2 (`32.8/86.4 GiB`) |
| **Ultra `256K/256`** (`c=16`) | `TP2xDP8` — **164.2** / 199.3 | `TP1xDP16` — **232.7** / 268.7 | **Yes** | `TP1xDP16 @ c=64` (`mns=4`, `mnbt=512`): **256.9** / 256.9 (`32.6/86.4 GiB`) |
| **Ultra `512K/256`** (`c=16`) | `TP1xDP16` — **65.7** / 76.7 | `TP1xDP16` — **84.8** / 98.9 | No | `TP1xDP16 @ c=32` (`mns=2`, `mnbt=512`): **87.4** / 87.4 (`32.5/86.4 GiB`) |
| **Ultra `1M/256`** (`c=16`) | `TP1xDP16` — **22.6** / 26.6 | `TP1xDP16` — **26.5** / 31.1 | No | `TP1xDP16 @ c=32` (`mns=2`, `mnbt=512`): **26.7** / 26.7 (`39.0/86.4 GiB`) |

*Per-chip (÷8) and per-core (÷16) scaling:* Divide any slice-wide `tok/s` by `8` for per-chip throughput and by `16` for per-TensorCore throughput (e.g., Mid `8K/1K` peak `50,496 tok/s` slice = `6,312 tok/s/chip` = `3,156 tok/s/TC`). Note: `o_gate` (+5.36% decoder params) shifts compute/weight-bound times by roughly `+4.5%–5.4%` (`-4.3%–5.1%` tok/s) on top of raw `config.json` `sol_analyzer` numbers.

### 2.2 Single-User Latency (`c_rep = 1`, `L1 xprof` Sustained; `L0` Vendor TPOT in Footnote)

Pure prefill `TTFT` (`mnbt=8192`) and mean-context pure decode `TPOT` (`per-user tok/s = 1000 / TPOT`) across all 4 TP layouts and precisions:

| Regime | Precision | `16×TP1`: TTFT / TPOT (tok/s) | `8×TP2`: TTFT / TPOT (tok/s) | `4×TP4`: TTFT / TPOT (tok/s) | `2×TP8`: TTFT / TPOT (tok/s) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Short `1K/512`** | `BF16` | `54.8 ms` / `14.45 ms` (`69`) | `30.3 ms` / `7.32 ms` (`137`) | `30.9 ms` / `3.98 ms` (`252`) | `21.0 ms` / `2.25 ms` (`445`) |
| | `FP8 W8A8 (L1)` | `31.6 ms` / `7.62 ms` (`131`) | `19.1 ms` / `3.90 ms` (`256`) | `25.5 ms` / `2.25 ms` (`444`) | **`18.6 ms`** / `1.37 ms` (`731`) |
| | `FP8 Online (L2 +12%)` | `35.4 ms` / `8.53 ms` (`117`) | `21.4 ms` / `4.37 ms` (`229`) | `28.6 ms` / `2.52 ms` (`397`) | `20.9 ms` / `1.53 ms` (`653`) |
| | `NVFP4 W4A16 (L1)` | `54.8 ms` / `4.63 ms` (`216`) | `30.3 ms` / `2.41 ms` (`415`) | `30.9 ms` / `1.50 ms` (`667`) | `21.0 ms` / **`0.99 ms` (`1014`)** |
| | `NVFP4 W4A16 (L2 VPU)` | `68.0 ms` / `5.75 ms` (`174`) | `37.7 ms` / `3.00 ms` (`334`) | `38.4 ms` / `1.86 ms` (`537`) | `26.1 ms` / `1.23 ms` (`816`) |
| | `FP4 W4A8 (Ceiling)` | `31.6 ms` / `4.63 ms` (`216`) | `19.1 ms` / `2.41 ms` (`415`) | `25.5 ms` / `1.50 ms` (`667`) | **`18.6 ms` / `0.99 ms` (`1014`)** |
| **Mid `8K/1K`** | `BF16` | `447.2 ms` / `14.49 ms` (`69`) | `246.7 ms` / `7.34 ms` (`136`) | `245.8 ms` / `3.99 ms` (`250`) | `161.8 ms` / `2.26 ms` (`442`) |
| | `FP8 W8A8 (L1)` | `261.9 ms` / `7.64 ms` (`131`) | `156.4 ms` / `3.91 ms` (`256`) | `202.8 ms` / `2.26 ms` (`442`) | **`142.6 ms`** / `1.38 ms` (`726`) |
| | `NVFP4 W4A16 (L1)` | `447.2 ms` / `4.65 ms` (`215`) | `246.7 ms` / `2.42 ms` (`413`) | `245.8 ms` / `1.51 ms` (`663`) | `161.8 ms` / **`1.00 ms` (`1005`)** |
| | `NVFP4 W4A16 (L2 VPU)` | `555.9 ms` / `5.78 ms` (`173`) | `306.6 ms` / `3.01 ms` (`333`) | `305.5 ms` / `1.87 ms` (`534`) | `201.1 ms` / `1.24 ms` (`808`) |
| | `FP4 W4A8 (Ceiling)` | `261.9 ms` / `4.65 ms` (`215`) | `156.4 ms` / `2.42 ms` (`413`) | `202.8 ms` / `1.51 ms` (`663`) | **`142.6 ms` / `1.00 ms` (`1004`)** |
| **Long `128K/256`** | `BF16` | `8.91 s` / `14.96 ms` (`67`) | `4.82 s` / `7.57 ms` (`132`) | `4.37 s` / `4.23 ms` (`237`) | `2.81 s` / `2.50 ms` (`400`) |
| | `FP8 W8A8 (L1)` | `5.95 s` / `7.87 ms` (`127`) | `3.38 s` / `4.03 ms` (`248`) | `3.68 s` / `2.38 ms` (`421`) | **`2.50 s`** / `1.50 ms` (`669`) |
| | `NVFP4 W4A16 (L1)` | `8.91 s` / `4.88 ms` (`205`) | `4.82 s` / `2.54 ms` (`394`) | `4.37 s` / `1.62 ms` (`615`) | `2.81 s` / **`1.11 ms` (`899`)** |
| | `NVFP4 W4A16 (L2 VPU)` | `11.08 s` / `6.07 ms` (`165`) | `6.00 s` / `3.15 ms` (`317`) | `5.43 s` / `2.02 ms` (`495`) | `3.49 s` / `1.38 ms` (`723`) |
| **Ultra `256K/256`** | `BF16` | `21.57 s` / `15.46 ms` (`65`) | `11.52 s` / `7.83 ms` (`128`) | `9.68 s` / `4.48 ms` (`223`) | `6.08 s` / `2.75 ms` (`364`) |
| | `FP8 W8A8 (L1)` | `15.63 s` / `8.12 ms` (`123`) | `8.63 s` / `4.16 ms` (`241`) | `8.30 s` / `2.50 ms` (`400`) | **`5.47 s`** / `1.62 ms` (`617`) |
| | `NVFP4 W4A16 (L1)` | `21.56 s` / `5.13 ms` (`195`) | `11.52 s` / `2.66 ms` (`376`) | `9.68 s` / `1.75 ms` (`571`) | `6.08 s` / **`1.24 ms` (`808`)** |
| **Ultra `512K/256`** | `BF16` | `58.11 s` / `16.46 ms` (`61`) | `30.53 s` / `8.33 ms` (`120`) | `23.10 s` / `4.98 ms` (`201`) | `14.04 s` / `3.25 ms` (`308`) |
| | `FP8 W8A8 (L1)` | `46.24 s` / `8.62 ms` (`116`) | `24.76 s` / `4.41 ms` (`227`) | `20.35 s` / `2.75 ms` (`363`) | **`12.81 s`** / `1.87 ms` (`535`) |
| | `NVFP4 W4A16 (L1)` | `58.10 s` / `5.63 ms` (`178`) | `30.53 s` / `2.91 ms` (`343`) | `23.10 s` / `2.00 ms` (`500`) | `14.04 s` / **`1.49 ms` (`672`)** |
| **Ultra `1M/256`** | `BF16` | `176.12 s` / `18.47 ms` (`54`) | `91.01 s` / `9.33 ms` (`107`) | `61.18 s` / `5.98 ms` (`167`) | `35.57 s` / `4.25 ms` (`235`) |
| | `BF16 + FP8 KV` | `176.12 s` / `16.45 ms` (`61`) | `91.01 s` / `8.32 ms` (`120`) | `61.18 s` / `4.97 ms` (`201`) | `35.57 s` / `3.24 ms` (`308`) |
| | `FP8 W8A8 (L1)` | `152.40 s` / `9.63 ms` (`104`) | `79.46 s` / `4.91 ms` (`204`) | `55.67 s` / `3.25 ms` (`307`) | **`33.11 s`** / `2.37 ms` (`422`) |
| | `NVFP4 W4A16 (L1)` | `176.12 s` / `6.64 ms` (`151`) | `91.01 s` / `3.41 ms` (`293`) | `61.18 s` / `2.50 ms` (`400`) | `35.57 s` / **`1.99 ms` (`502`)** |
| | `NVFP4 W4A16 (L2 VPU)` | `218.91 s` / `8.25 ms` (`121`) | `113.13 s` / `4.24 ms` (`236`) | `76.05 s` / `3.11 ms` (`322`) | `44.21 s` / `2.47 ms` (`404`) |

*Vendor L0 TPOT reference (8K/1K, `8×TP2`):* `6.83 ms` (BF16), `3.60 ms` (FP8 W8A8), `2.19 ms` (NVFP4 W4A16 L1). Adding `o_gate` (+5.36%) adds `~0.38 ms` (BF16), `~0.19 ms` (FP8), or `~0.11 ms` (NVFP4) to `8×TP2` decode TPOT. On `1M` prefill, TPU7x `head_dim=128` MXU padding (50% attention MXU cap per RPA v3 [^11]) increases the 13 full-layer attention component by `1.5×–2.0×`, raising realistic `TP=2` FP8 TTFT from `79.5 s` to `~109–139 s`.

### 2.3 High-Concurrency Steady-State & Peak Capacity Throughput (`tpu7x-8` Slice Output `tok/s`, L1)

| Regime | Precision | Nominal Concurrency (`16×TP1` / `8×TP2` / `4×TP4` / `2×TP8`) | Peak Saturated Frontier (`Best Layout @ c` → `tok/s`) |
| :--- | :--- | :---: | :--- |
| **Short `1K/512`** (`nom c=256`) | `BF16` | `15,475` / **`26,344`** / `26,100` / `23,545` | `8×TP2 @ c=2048` → **76,079** (`16×TP1`: 64,970) |
| | `FP8 Online (L2)` | `25,740` / **`41,625`** / `31,916` / `25,819` | `8×TP2 @ c=2048` → **108,621** (`16×TP1`: 102,069) |
| | `FP8 W8A8 (L1)` | `28,829` / **`46,620`** / `35,746` / `28,918` | `8×TP2 @ c=2048` → **121,656** (`fp8_full`: **123,061**; `mnbt=512`: **130,435**) |
| | `NVFP4 W4A16 (L1)` | `38,712` / **`54,545`** / `36,247` / `27,810` | `16×TP1 @ c=2048` → **90,183** (`8×TP2`: 83,075) |
| | `NVFP4 W4A16 (L2 VPU)` | `31,144` / **`43,882`** / `29,161` / `22,374` | `16×TP1 @ c=2048` → **72,552** (`8×TP2`: 66,834) |
| | `FP4 W4A8 (Ceiling)` | `43,350` / **`63,843`** / `39,867` / `30,180` | `16×TP1 @ c=2048` → **136,318** (`8×TP2`: 126,414) |
| **Mid `8K/1K`** (`nom c=128`) | `BF16` | `6,982` / **`11,012`** / `9,718` / `8,344` | `16×TP1 @ c=2048` → **26,454** (`8×TP2`: 26,373) |
| | `FP8 Online (L2)` | `11,560` / **`17,230`** / `11,761` / `9,192` | `16×TP1 @ c=2048` → **41,180** (`8×TP2`: 37,825) |
| | `FP8 W8A8 (L1)` | `12,947` / **`19,297`** / `13,172` / `10,295` | `16×TP1 @ c=2048` → **46,122** (`fp8_full`: **46,527**; `mnbt=1024`: **50,496**) |
| | `NVFP4 W4A16 (L1)` | `15,309` / **`19,505`** / `12,403` / `9,658` | `16×TP1 @ c=2048` → **30,589** (`8×TP2`: 27,975) |
| | `NVFP4 W4A16 (L2 VPU)` | `12,316` / **`15,692`** / `9,978` / `7,770` | `16×TP1 @ c=2048` → **24,609** (`8×TP2`: 22,506) |
| | `FP4 W4A8 (Ceiling)` | `18,495` / **`24,797`** / `14,241` / `10,602` | `16×TP1 @ c=2048` → **49,002** (`8×TP2`: 42,810) |
| **Long `128K/256`** (`nom c=32`) | `BF16` | `380.0` / **`388.3`** / `226.7` / `177.6` | `16×TP1 @ c=256` → **451.5** (`8×TP2`: 418.0) |
| | `FP8 W8A8 (L1)` | **`591.3`** / `565.9` / `272.1` / `201.5` | `16×TP1 @ c=1024` → **680.4** (`fp8_full`: **681.1**) |
| | `NVFP4 W4A16 (L1)` | **`429.6`** / `410.8` / `230.7` / `179.8` | `16×TP1 @ c=512` → **455.6** (`L2 VPU`: **366.5**) |
| | `FP4 W4A8 (Ceiling)` | **`623.6`** / `578.3` / `273.1` / `201.6` | `16×TP1 @ c=1024` → **680.4** |
| **Ultra `256K/256`** (`nom c=16`) | `BF16` | `160.5` / **`164.2`** / `102.6` / `82.2` | `16×TP1 @ c=128` → **187.1** (`8×TP2`: 175.6) |
| | `FP8 W8A8 (L1)` | **`231.2`** / `224.1` / `121.0` / `92.3` | `16×TP1 @ c=256` → **259.7** (`fp8_full`: **259.9**) |
| | `NVFP4 W4A16 (L1)` | **`179.0`** / `172.7` / `104.4` / `83.1` | `16×TP1 @ c=256` → **188.7** (`L2 VPU`: **151.8**) |
| **Ultra `512K/256`** (`nom c=16`) | `BF16` | **`65.7`** / `65.0` / `43.7` / `35.8` | `16×TP1 @ c=64` → **69.6** (`8×TP2`: 66.5) |
| | `FP8 W8A8 (L1)` | **`84.5`** / `81.1` / `49.9` / `39.6` | `16×TP1 @ c=128` → **88.1** (`L2 online`: **78.6**) |
| | `NVFP4 W4A16 (L1)` | **`68.8`** / `66.3` / `44.0` / `36.1` | `16×TP1 @ c=128` → **70.2** (`L2 VPU`: **56.4**) |
| **Ultra `1M/256`** (`nom c=16`) | `BF16` | **`22.6`** / `22.3` / `16.6` / `14.2` | `16×TP1 @ c=32` → **23.0** (`8×TP2`: 22.4) |
| | `FP8 W8A8 (L1)` | **`26.4`** / `25.6` / `18.3` / `15.3` | `16×TP1 @ c=64` → **26.8** (`L2 online`: **23.9**) |
| | `NVFP4 W4A16 (L1)` | **`23.0`** / `22.4` / `16.7` / `14.3` | `16×TP1 @ c=64` → **23.2** (`L2 VPU`: **18.7**) |

**Key Precision Takeaway:** At `1K/512 @ c=256` and `8K/1K @ c=128`, `NVFP4 W4A16 (L1)` matches or edges out `FP8 W8A8 (L1)` because decode weight traffic dominates; once concurrency saturates the MXU (`c=2048`) OR prefill dominates (`128K–1M`), **`FP8 W8A8` pulls decisively ahead by `1.4×–1.6×` over `NVFP4 W4A16 L1` (and `1.8×–1.9×` over `NVFP4 L2 VPU`)** because BF16 MXU caps NVFP4 prefill/high-batch GEMMs at half of FP8 MXU peak.

---

## 3. Exact KV-Cache Memory Budgets (39 SWA vs 13 Full GQA-2 Layers)

### 3.1 Per-Token & Per-Sequence KV Cache Footprint

Exact formulas:
- **39 SWA layers (capped at `S_swa = min(L, 2048)`):** `39 × 2 (K,V) × h_kv_tc × 128 × kv_bytes × min(L, 2048)`
- **13 Full NoPE layers (unbounded `L = ISL + OSL`):** `13 × 2 (K,V) × h_kv_tc × 128 × kv_bytes × L`
- **Per-TC KV heads `h_kv_tc = max(2 / TP, 1)`:** `h_kv_tc = 2` at `TP=1` (0× replication), `h_kv_tc = 1` at `TP=2` (0× replication), `h_kv_tc = 1` at `TP=4` (**2× replication**), `h_kv_tc = 1` at `TP=8` (**4× replication**).

| Regime (`L = ISL + OSL`) | SWA Eff. Tokens | `TP=1` BF16 KV (SWA + Full = Total GiB) | `TP≥2` /TC BF16 KV (Total GiB) | `TP≥2` /TC FP8 KV (Total GiB) | SWA Share (%) | Savings vs 52 Full Layers |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Short `1K/512`** (`1,536`) | `1,536` | `0.0571 + 0.0190 = 0.0762` | `0.0381` | `0.0190` | `75.0%` | `1.00×` |
| **Mid `8K/1K`** (`9,216`) | `2,048` | `0.0762 + 0.1143 = 0.1904` | `0.0952` | `0.0476` | `40.0%` | `2.40×` |
| **Long `128K/256`** (`131,328`) | `2,048` | `0.0762 + 1.6282 = 1.7044` | `0.8522` | `0.4261` | `4.5%` | `3.82×` |
| **Ultra `256K/256`** (`262,400`) | `2,048` | `0.0762 + 3.2532 = 3.3293` | `1.6647` | `0.8323` | `2.3%` | `3.91×` |
| **Ultra `512K/256`** (`524,544`) | `2,048` | `0.0762 + 6.5032 = 6.5793` | `3.2897` | `1.6448` | `1.2%` | `3.95×` |
| **Ultra `1M/256`** (`1,048,832`) | `2,048` | `0.0762 + 13.0032 = 13.0793` | **`6.5397`** | **`3.2698`** | **`0.6%`** | **`3.98×`** |

*Per-token rates:* At `TP=1` (`h_kv=2`), BF16 KV is `39,936 B/tok` (SWA, capped at `81.79 MB = 78.00 MiB` at `2048` tokens) + `13,312 B/tok` (Full, `13.00 GiB` per 1M tokens). At `TP≥2` (`h_kv=1`), both halve (`19,968 B/tok` SWA capped at `39.00 MiB` BF16 / `19.50 MiB` FP8; `6,656 B/tok` Full = `6.50 GiB/1M` BF16 / `3.25 GiB/1M` FP8).

> **RPA v3 FP8 KV Tiling Warning (`arXiv:2604.15464`):** RPA merges K and V into `(s_kv, ceil(2·h_kv / p_kv), p_kv, d_k)` where `p_kv = 2` for BF16 and `p_kv = 4` for FP8 [^11]. At `TP=1` (`h_kv=2`), `2·h_kv = 4` packs with 0% waste in both BF16 and FP8. At `TP≥2` (`h_kv=1`), BF16 has `2·h_kv = 2 = p_kv` (0% waste), whereas FP8 has `2·h_kv = 2 < p_kv = 4` — inserting **2× head-packing padding** unless the KV pool packs across the token/page axis, which would revert FP8 physical KV HBM capacity back toward BF16 levels. Always request `--kv-cache-dtype fp8_e4m3` (not plain `fp8`, which logged untested `e5m2` on v6e) [^12] and verify reported KV block count in vLLM startup logs.

### 3.2 Exact Max Concurrent Sequences (Per Replica / Slice-Wide on `tpu7x-8`)

Computed using **full WITH-`o_gate` weights** (`27.855B` text params) and `1.5 GiB` activation/workspace reserve per TC, at both **`gpu_memory_utilization = 0.90` (`86.4 GiB/TC`)** and **`0.85` (`81.6 GiB/TC`, matching `launch_vllm_nvfp4_4x_tp2_per_pod.sh`)**:

#### A. At `gpu_memory_utilization = 0.90` (`86.40 GiB/TC` budget, `1.50 GiB` reserve)

| Precision + KV | Layout | Weights /TC (GiB) | Free KV /TC (GiB) | Max Single-Seq Context | `1K/512` (rep / slice) | `8K/1K` (rep / slice) | `128K/256` (rep / slice) | `256K/256` (rep / slice) | `512K/256` (rep / slice) | `1M/256` (rep / slice) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BF16 + BF16 KV** | `16×TP1` | `51.88` | `33.02` | `2.66M` | `433 / 6,928` | `173 / 2,768` | `19 / 304` | `9 / 144` | `5 / 80` | `2 / 32` |
| | **`8×TP2`** | `25.94` | `58.96` | `9.50M` | `1,547 /` **`12,376`** | `619 /` **`4,952`** | `69 /` **`552`** | `35 /` **`280`** | `17 /` **`136`** | `9 /` **`72`** |
| | `4×TP4` | `13.05` | `71.84` | `11.58M` | `1,886 / 7,544` | `754 / 3,016` | `84 / 336` | `43 / 172` | `21 / 84` | `10 / 40` |
| | `2×TP8` | `6.61` | `78.29` | `12.62M` | `2,055 / 4,110` | `822 / 1,644` | `91 / 182` | `47 / 94` | `23 / 46` | `11 / 22` |
| **BF16 + FP8 KV** | `16×TP1` | `51.88` | `33.02` | `5.32M` | `866 / 13,856` | `346 / 5,536` | `38 / 608` | `19 / 304` | `10 / 160` | `5 / 80` |
| | **`8×TP2`** | `25.94` | `58.96` | `19.02M` | `3,096 /` **`24,768`** | `1,238 /` **`9,904`** | `138 /` **`1,104`** | `70 /` **`560`** | `35 /` **`280`** | `18 /` **`144`** |
| | `4×TP4` | `13.05` | `71.84` | `23.17M` | `3,773 / 15,092` | `1,509 / 6,036` | `168 / 672` | `86 / 344` | `43 / 172` | `21 / 84` |
| | `2×TP8` | `6.61` | `78.29` | `25.25M` | `4,111 / 8,222` | `1,644 / 3,288` | `183 / 366` | `94 / 188` | `47 / 94` | `23 / 46` |
| **FP8 + FP8 KV** | `16×TP1` | `28.45` | `56.45` | `9.10M` | `1,482 / 23,712` | `592 / 9,472` | `66 / 1,056` | `33 / 528` | `17 / 272` | `8 / 128` |
| | **`8×TP2`** | `14.22` | `70.68` | `22.80M` | `3,711 /` **`29,688`** | `1,484 /` **`11,872`** | `165 /` **`1,320`** | `84 /` **`672`** | `42 /` **`336`** | `21 /` **`168`** |
| | `4×TP4` | `7.16` | `77.75` | `25.08M` | `4,083 / 16,332` | `1,632 / 6,528` | `182 / 728` | `93 / 372` | `47 / 188` | `23 / 92` |
| | `2×TP8` | `3.62` | `81.28` | `26.22M` | `4,268 / 8,536` | `1,707 / 3,414` | `190 / 380` | `97 / 194` | `49 / 98` | `24 / 48` |
| **NVFP4 + FP8 KV** | `16×TP1` | `18.20` | `66.71` | `10.75M` | `1,751 / 28,016` | `700 / 11,200` | `78 / 1,248` | `40 / 640` | `20 / 320` | `10 / 160` |
| | **`8×TP2`** | `9.10` | `75.80` | `24.45M` | `3,981 /` **`31,848`** | `1,592 /` **`12,736`** | `177 /` **`1,416`** | `91 /` **`728`** | `46 /` **`368`** | `23 /` **`184`** |
| | `4×TP4` | `4.57` | `80.33` | `25.91M` | `4,218 / 16,872` | `1,687 / 6,748` | `188 / 752` | `96 / 384` | `48 / 192` | `24 / 96` |
| | `2×TP8` | `2.31` | `82.59` | `26.64M` | `4,337 / 8,674` | `1,734 / 3,468` | `193 / 386` | `99 / 198` | `50 / 100` | `25 / 50` |

#### B. At `gpu_memory_utilization = 0.85` (`81.60 GiB/TC` budget, `1.50 GiB` reserve — Launch-Script Baseline)

| Precision + KV | Layout | Free KV /TC (GiB) | `128K/256` (rep / slice) | `512K/256` (rep / slice) | `1M/256` (rep / slice) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **BF16 + BF16 KV** | `16×TP1` / **`8×TP2`** / `4×TP4` / `2×TP8` | `28.2 / 54.2 / 67.0 / 73.5` | `16 (256)` / **`63 (504)`** / `78 (312)` / `86 (172)` | `4 (64)` / **`16 (128)`** / `20 (80)` / `22 (44)` | `2 (32)` / **`8 (64)`** / `10 (40)` / `11 (22)` |
| **FP8 + FP8 KV** | `16×TP1` / **`8×TP2`** / `4×TP4` / `2×TP8` | `51.7 / 65.9 / 72.9 / 76.5` | `60 (960)` / **`154 (1,232)`** / `171 (684)` / `179 (358)` | `15 (240)` / **`40 (320)`** / `44 (176)` / `46 (92)` | `7 (112)` / **`20 (160)`** / `22 (88)` / `23 (46)` |
| **NVFP4 + FP8 KV** | `16×TP1` / **`8×TP2`** / `4×TP4` / `2×TP8` | `61.9 / 71.0 / 75.5 / 77.8` | `72 (1,152)` / **`166 (1,328)`** / `177 (708)` / `182 (364)` | `18 (288)` / **`43 (344)`** / `45 (180)` / `47 (94)` | `9 (144)` / **`21 (168)`** / `23 (92)` / `23 (46)` |
| **NVFP4 + BF16 KV** *(or 2×-padded RPA FP8)* | `16×TP1` / **`8×TP2`** / `4×TP4` / `2×TP8` | `61.9 / 71.0 / 75.5 / 77.8` | `36 (576)` / **`83 (664)`** / `88 (352)` / `91 (182)` | `9 (144)` / **`21 (168)`** / `22 (88)` / `23 (46)` | `4 (64)` / **`10 (80)`** / `11 (44)` / `12 (24)` |

**Why `8×TP2` Maximizes Slice-Wide KV Capacity:** Moving `TP1 → TP2` halves both weights and KV heads per TC with 0% KV replication, boosting per-replica KV capacity `2.5×–3.6×` while halving DP replicas (`16 → 8`) for a net **1.15×–2.25× slice-wide capacity gain**. Moving `TP2 → TP4 → TP8` cannot shard `n_kv = 2` further, so KV replication (`2×` at TP4, `4×` at TP8) cuts slice-wide KV capacity roughly in half at each step. At `1M/256 @ c=16` in BF16, `TP16xDP1` OOMs (`108.0/86.4 GiB`) purely from 8× KV replication while `8×TP2` sits comfortably at `38.1/86.4 GiB`.

---

## 4. Where the Time Goes: Block-Level & Boundness Breakdown (`sol_analyzer` & `roofline.py`)

### 4.1 Block Breakdown Across Contexts, Precisions, and TP (`sol_analyzer`, L1 Sustained)

| Phase / Cell | Precision | Total (ms) | `52L` MLP (ms / %) | `39L` SWA Attn (ms / %) | `13L` Full Attn (ms / %) | Collectives (ms / %) | Embed/LM-Head (ms / %) | Boundness Split |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`8K/1K` Prefill (`8192` tok, `TP=2`)** | `BF16` | `246.69` | `187.65` (76.1%) | `30.17` (12.2%) | `11.88` (4.8%) | `16.49` (6.7%) | `0.51` (0.2%) | **84.4% MXU**, 8.5% HBM, 6.7% D2D |
| | `FP8 W8A8` | `156.45` | `106.86` (68.3%) | `23.07` (14.7%) | `9.52` (6.1%) | `16.49` (10.5%) | `0.51` (0.3%) | **69.5% MXU**, 19.3% HBM, 10.5% D2D |
| | `NVFP4 W4A16` | `246.66` | `187.65` (76.1%) | `30.14` (12.2%) | `11.88` (4.8%) | `16.49` (6.7%) | `0.51` (0.2%) | **84.4% MXU**, 8.5% HBM, 6.7% D2D |
| **`8K/1K` Prefill (`8192` tok, `TP=4`)** | `FP8 W8A8` | `202.77` | `57.92` (28.6%) | `15.21` (7.5%) | `5.99` (3.0%) | **`123.34` (60.8%)** | `0.32` (0.2%) | **60.8% 1D ICI**, 27.0% MXU, 11.9% HBM |
| **`8K/1K` Prefill (`8192` tok, `TP=8`)** | `FP8 W8A8` | `142.59` | `33.44` (23.5%) | `11.48` (8.0%) | `4.28` (3.0%) | **`93.16` (65.3%)** | `0.22` (0.2%) | **65.3% 2D ICI**, 18.4% MXU, 16.0% HBM |
| **`8K/1K` Decode (`c_rep=1`, `TP=2`)** | `BF16` | `7.34` | `5.96` (81.3%) | `0.66` (9.0%) | `0.23` (3.2%) | `0.09` (1.3%) | `0.39` (5.3%) | **98.7% HBM**, 1.3% D2D |
| | `FP8 W8A8` | `3.91` | `2.98` (76.3%) | `0.33` (8.5%) | `0.12` (3.0%) | `0.09` (2.4%) | `0.39` (9.9%) | **97.6% HBM**, 2.4% D2D |
| | `NVFP4 W4A16` | `2.42` | `1.68` (69.5%) | `0.19` (7.9%) | `0.07` (2.9%) | `0.09` (3.9%) | **`0.39` (16.0%)** | **96.1% HBM**, 3.9% D2D |
| **`128K` Prefill Mean Chunk (`TP=2`)** | `FP8 W8A8` | `211.30` | `106.86` (50.6%) | `23.07` (10.9%) | **`64.36` (30.5%)** | `16.49` (7.8%) | `0.51` (0.2%) | **77.4% MXU**, 14.3% HBM, 7.8% D2D |
| **`1M` Prefill Mean Chunk (`TP=2`)** | `BF16` | `711.05` | `187.65` (26.4%) | `30.17` (4.2%) | **`476.24` (67.0%)** | `16.49` (2.3%) | `0.51` (0.1%) | **94.6% MXU**, 2.9% HBM, 2.3% D2D |
| | `FP8 W8A8` | `620.81` | `106.86` (17.2%) | `23.07` (3.7%) | **`473.88` (76.3%)** | `16.49` (2.7%) | `0.51` (0.1%) | **92.3% MXU**, 4.9% HBM, 2.7% D2D |
| **`1M` Decode (`c_rep=1`, `TP=2`)** | `BF16` | `9.33` | `5.96` (63.9%) | `0.66` (7.1%) | **`2.22` (23.8%)** | `0.09` (1.0%) | `0.39` (4.1%) | **99.0% HBM**, 1.0% D2D |
| | `FP8 W8A8` | `4.91` | `2.98` (60.8%) | `0.33` (6.8%) | **`1.11` (22.7%)** | `0.09` (1.9%) | `0.39` (7.9%) | **98.1% HBM**, 1.9% D2D |
| | `NVFP4 W4A16` | `3.41` | `1.68` (49.2%) | `0.19` (5.6%) | **`1.07` (31.2%)** | `0.09` (2.7%) | **`0.39` (11.3%)** | **97.3% HBM**, 2.7% D2D |

**Three Structural Insights from the Block Breakdown:**
1. **Why FP8 only speeds up `1M` prefill by `1.15×` (`91.0 s → 79.5 s`):** Attention `QK^T` and `AV` execute in BF16 on TPU7x (`473.9 ms/chunk` = `76.3%` of a `1M` mean prefill chunk in FP8), leaving only `23.7%` of chunk time in FP8-accelerated linear projections.
2. **Unquantized BF16 `lm_head` becomes a top bottleneck in NVFP4 decode:** With `vocab_size = 202,048`, `lm_head` alone holds `1.345B` BF16 params (`1.345 GB/TC` at `TP=2`), taking `0.387 ms` — **`16.0%`** of total `8K` single-user NVFP4 decode latency (`2.42 ms`).
3. **At `1M` NVFP4 decode, the 13 Full layers' KV scan jumps to `31.2%` of step time (`1.07 ms`)**, even with FP8 KV cache (and would exceed `50%` under BF16 KV or 2×-padded FP8 KV).

---

## 5. Per-Layer Latency (`roofline.py` Path B & `serving.py --both`)

### 5.1 `roofline.py` Per-Layer Op Table (`8K/1K`, `TP=2 x DP=8`, BF16, `100%` Vendor L0 Ceiling)

Layer kind: **Dense GQA Layer (`dense`, ×52)** *(upper bound: `roofline.py` treats all 52 layers as full attention without `sliding_window=2048` or `o_gate`, and prices `TP: All-Reduce` across all 16 cores rather than just the 2-core D2D axis — see Section 7 & Section 8)*.

| Operator (Dataflow Order) | Prefill (`T=8192`, `S=8192`) `ms/layer` (bound) | Prefill `52L` Total (ms / %) | Decode (`B=16`, `S=9216`) `ms/layer` (bound) | Decode `52L` Total (ms / %) |
| :--- | :---: | :---: | :---: | :---: |
| `Norm: RMSNorm x2` | `0.1182` (`HBM`) | `6.15` (1.9%) | `0.00023` (`HBM`) | `0.012` (0.1%) |
| `Attn: QKV Proj` | `0.2178` (`MXU`) | `11.33` (3.6%) | `0.00839` (`HBM`) | `0.436` (5.1%) |
| `Attn: RoPE` | `0.0182` (`HBM`) | `0.95` (0.3%) | `0.00004` (`HBM`) | `0.002` (0.0%) |
| `Attn: Flash Attention QK+AV` *(fused parent)* | `0.8939` (`MXU`) | `46.48` (14.7%) | `0.02089` (`HBM`) | `1.086` (12.7%) |
| &nbsp;&nbsp;`--> Attn: QK` *(sub: `d=128→256` 2× pad)* | `0.4766` (`MXU`) | *(in parent)* | `0.01025` (`HBM`) | *(in parent)* |
| &nbsp;&nbsp;`--> Attn: AV` *(sub)* | `0.2383` (`MXU`) | *(in parent)* | `0.01025` (`HBM`) | *(in parent)* |
| &nbsp;&nbsp;`--> Attn: softmax` *(sub)* | `0.1790` (`VPU`) | *(in parent)* | `0.00039` (`VPU`) | *(in parent)* |
| `Attn: O Proj` | `0.1936` (`MXU`) | `10.07` (3.2%) | `0.00746` (`HBM`) | `0.388` (4.5%) |
| `TP: All-Reduce (attn exit)` *(16-core bug in `roofline.py`)* | `0.7537` (`ICI`) | `39.19` (12.4%) | `0.00946` (`ICI`) | `0.492` (5.7%) |
| `Dense: FFi + FFg` *(unfused)* | `1.8878` (`MXU`) | `98.16` (31.0%) | `0.07227` (`HBM`) | `3.758` (43.8%) |
| `Dense: FFo` | `0.9439` (`MXU`) | `49.08` (15.5%) | `0.03616` (`HBM`) | `1.880` (21.9%) |
| `Dense: SwiGLU` | `0.1330` (`HBM`) | `6.92` (2.2%) | `0.00026` (`HBM`) | `0.014` (0.2%) |
| `TP: All-Reduce (FFN exit)` | `0.7537` (`ICI`) | `39.19` (12.4%) | `0.00946` (`ICI`) | `0.492` (5.7%) |
| `Norm: residual add x2` | `0.1773` (`HBM`) | `9.22` (2.9%) | `0.00035` (`HBM`) | `0.018` (0.2%) |
| **TOTAL (`52` layers)** | **`6.0910` ms/layer** | **`316.73` ms** | **`0.16496` ms/layer** | **`8.578` ms** |

*Per-layer contrast (`sol_analyzer` 39 SWA vs 13 Full at `1M` mean prefill, FP8 `TP=2`):* One **SWA layer** costs `2.97 ms` (`2.05 ms` MLP + `0.59 ms` SWA attn + `0.32 ms` D2D); one **Full NoPE layer** costs **`38.82 ms` (`13.1×` heavier!)** (`36.45 ms` quadratic full attention + `2.05 ms` MLP + `0.32 ms` D2D).

### 5.2 `serving.py --both` Model 1 (Separate Prefill/Decode) vs Model 2 (Fused Mixed Step) (`8K/1K`, `TP2xDP8`, `c=128`)

| Config | Model 1 (Native Separate Passes) | Model 2 (Fused Chunked-Prefill + Decode) | Model 2 / Model 1 Delta |
| :--- | :--- | :--- | :--- |
| **BF16** | `T_step = 8.578 ms`, `TTFT = 316.7 ms`, `E2E = 9.09 s`, **`9,463 out tok/s`** (Little's Law off by `-555` steps) | `T_step = 10.458 ms`, `TTFT = 20.9 ms`, `E2E = 10.72 s`, **`12,227 out tok/s`** (Little's Law exact: `0.00` steps) | **+29.2% throughput** (weights amortized once across fused 16 decode + 128 prefill tokens; TPOT rises +21.9%) |
| **FP8 W8A8** | `T_step = 4.822 ms`, `TTFT = 232.4 ms`, `E2E = 5.17 s`, **`15,141 out tok/s`** (Little's Law off by `-724` steps) | `T_step = 6.658 ms`, `TTFT = 13.3 ms`, `E2E = 6.82 s`, **`19,207 out tok/s`** (Little's Law exact: `0.00` steps) | **+26.9% throughput** (matches `sol_analyzer` mixed-step `19,297–19,877 tok/s` within 3.5%!) |

Model 2 (and `sol_analyzer`'s steady-state mixed-step model) matches vLLM v1's chunked-prefill scheduler (`decode` + `prefill` sharing one step budget) and satisfies Little's Law (`E2E = C / throughput`) exactly.

---

## 6. DFlash2 Block-Parallel Speculative Decoding Roofline

> **Knowledge-Base Grounding Notice:** `"dflash2"` is **not present** in the TPU knowledge base catalog. `vllm-torchtpu`'s speculative decoding guide [^13] documents `"method": "dflash"` (block-diffusion draft heads proposing up to `B = 16` tokens, `num_speculative_tokens = 15`, in a **single non-causal draft forward pass** conditioned on target auxiliary hidden states) and `"method": "dspark"` (DFlash-style parallel block forward + lightweight sequential Markov head). The analytic model below prices DFlash2 from first principles as **1 parallel draft forward pass** (`L_draft = 5` layers + `lm_head` over `c_rep × B` tokens) plus **1 target verification forward pass** (`c_rep × B` tokens for GEMMs/norms/collectives, with KV cache HBM reads amortized `1×` per sequence across all `B` query tokens in RPA/FlashAttention and attention FLOPs scaled by `B`), contrasted against sequential `K = B - 1` MTP drafting.

### 6.1 TPU7x Operational Intensity Ridge Points (Why NVFP4 Flips Earlier)

| Precision | MXU Peak /TC (L1 / L0) | HBM BW /TC (L1 / L0) | Hardware Ridge (`FLOPs/B`, L1 / L0) | Weight Bytes/Param | **Token Ridge Point (`tokens/replica`, L1 / L0)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BF16 (`W16A16`)** | `977.3` / `1,153.5 TF` | `3,479` / `3,690 GB/s` | `280.9` / `312.6` | `2.0000 B` | **`280.9` / `312.6` tokens** |
| **FP8 (`W8A8`)** | `1,954.6` / `2,307.0 TF` | `3,479` / `3,690 GB/s` | `561.8` / `625.2` | `1.0000 B` | **`280.9` / `312.6` tokens** |
| **NVFP4 (`W4A16`, `gs=16`)** | `977.3` / `1,153.5 TF` | `3,479` / `3,690 GB/s` | `280.9` / `312.6` | `0.5625 B` | **`79.0` / `87.9` tokens** (**3.56× lower!**) |

### 6.2 Single-User Latency Impact (`c_rep = 1`, `L_draft = 5`, `8K/1K` and `128K/256`)

Because `B ≤ 16` sits deep below all three ridge points at `c_rep = 1`, target verification costs nearly the exact same time as a 1-token decode step, while DFlash2's 1-pass parallel draft avoids the `K = 15` serial draft penalty of autoregressive MTP:

| Precision & Layout (`Base TPOT`) | Block `B` (`K`) | Mean Accepted `τ` | `8K/1K`: Verify / Draft (ms) | `8K/1K`: Eff. ITL (`tok/s/user`) | `8K/1K` Speedup (**DFlash2** vs Seq MTP) | `128K/256`: Eff. ITL (`tok/s`) & Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BF16 `8×TP2`** (`7.34 ms` @ 8K, `7.57 ms` @ 128K) | `4` (`3`) | `2.5` | `7.36` / `1.06` | `3.37 ms` (`297`) | **2.18×** vs 2.06× | `3.47 ms` (`288`) — **2.18×** |
| | `8` (`7`) | `4.0` / `5.0` | `7.39` / `1.06` | `2.11` (`473`) / `1.69 ms` (`592`) | **3.47× / 4.34×** vs 2.66× / 3.32× | `2.18` / `1.74 ms` — **3.48× / 4.35×** |
| | `16` (`15`) | `6.0` / `8.0` | `7.44` / `1.07` | `1.42` (`705`) / **`1.06 ms` (`939`)** | **5.17× / 6.89×** vs 2.88× / 3.85× | `1.46` / `1.10 ms` — **5.18× / 6.91×** |
| **FP8 W8A8 `8×TP2`** (`3.91 ms` @ 8K, `4.03 ms` @ 128K) | `4` (`3`) | `2.5` | `3.94` / `0.73` | `1.87 ms` (`536`) | **2.10×** vs 1.84× | `1.92 ms` (`521`) — **2.10×** |
| | `8` (`7`) | `4.0` / `5.0` | `3.97` / `0.73` | `1.18` (`851`) / `0.94 ms` (`1063`) | **3.33× / 4.16×** vs 2.19× / 2.73× | `1.21` / `0.97 ms` — **3.34× / 4.17×** |
| | `16` (`15`) | `6.0` / `8.0` | `4.04` / `0.74` | `0.80` (`1254`) / **`0.60 ms` (`1672`)** | **4.91× / 6.54×** vs 2.16× / 2.88× | `0.84` / `0.63 ms` — **4.82× / 6.42×** |
| **NVFP4 W4A16 `8×TP2`** (`2.42 ms` @ 8K, `2.54 ms` @ 128K) | `4` (`3`) | `2.5` | `2.44` / `0.59` | `1.21 ms` (`826`) | **2.00×** vs 1.63× | `1.26 ms` (`792`) — **2.01×** |
| | `8` (`7`) | `4.0` / `5.0` | `2.47` / `0.59` | `0.77` (`1308`) / `0.61 ms` (`1635`) | **3.16× / 3.95×** vs 1.77× / 2.22× | `0.80` / `0.64 ms` — **3.18× / 3.98×** |
| | `16` (`15`) | `6.0` / `8.0` | `2.54` / `0.60` | `0.52` (`1914`) / **`0.39 ms` (`2552`)** | **4.63× / 6.17×** vs 1.62× / 2.17× | `0.56` / `0.42 ms` — **4.52× / 6.02×** |
| **NVFP4 W4A16 `4×TP4`** (`1.51 ms` @ 8K, `1.62 ms` @ 128K) | `16` (`15`) | `6.0` / `8.0` | `1.88` / `0.39` | `0.38` (`2638`) / **`0.28 ms` (`3517`)** | **3.98× / 5.30×** vs 1.73× / 2.31× | `0.40` / `0.30 ms` — **4.06× / 5.41×** |

*GQA-16 × `B=16` Attention Physics at 128K:* Because Muse-Glimmer has `h_g = 32 / 2 = 16` Q heads per KV head, verifying `B = 16` tokens applies `256` query vectors to each KV block (`512 FLOPs/B` in FP8 KV), pushing the 13 full attention layers past the BF16 MXU ridge point (`+0.17 ms` verification compute jump from `B=8` to `B=16` at `128K` in FP8/NVFP4).

### 6.3 High-Concurrency Throughput Crossover (`8K/1K`, `8×TP2`, Decode Step Speedup `tok/s_spec / tok/s_base`)

| Precision | Config `(B, τ)` | `c_rep=1` (`c=8`) | `c_rep=4` (`c=32`) | `c_rep=8` (`c=64`) | `c_rep=16` (`c=128`) | `c_rep=32` (`c=256`) | `c_rep=64` (`c=512`) | `c_rep=128` (`c=1024`) | First Loss Point (`< 1.0×`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **BF16** | `B=8, τ=4` | `3.47×` | `3.41×` | `3.33×` | `3.19×` | `2.96×` | `1.90×` | `1.18×` | `> 128/rep` (`> 1024` slice) |
| | `B=16, τ=6` | `5.17×` | `4.97×` | `4.73×` | `4.33×` | `2.64×` | `1.50×` | **`0.93×`** | **`c_rep=128` (`c=1024`)** |
| **FP8 W8A8** | `B=8, τ=4` | `3.33×` | `3.21×` | `3.07×` | `2.83×` | `2.49×` | `1.63×` | `1.04×` | `> 128/rep` (`> 1024` slice) |
| | `B=16, τ=6` | `4.91×` | `4.51×` | `4.08×` | `3.47×` | `2.14×` | `1.24×` | **`0.78×`** | **`c_rep=96` (`c=768`)** |
| | `B=16, τ=8` | `6.54×` | `6.01×` | `5.45×` | `4.63×` | `2.85×` | `1.65×` | `1.05×` | `> 128/rep` (`> 1024` slice) |
| **NVFP4 W4A16** | `B=8, τ=4` | `3.16×` | `3.01×` | `2.84×` | `2.06×` | `1.26×` | **`0.78×`** | **`0.64×`** | **`c_rep=48` (`c=384`)** |
| | `B=8, τ=5` | `3.95×` | `3.76×` | `3.55×` | `2.58×` | `1.58×` | **`0.98×`** | **`0.79×`** | **`c_rep=64` (`c=512`)** |
| | `B=16, τ=6` | `4.63×` | `4.13×` | `2.92×` | `1.70×` | **`0.97×`** | **`0.59×`** | **`0.48×`** | **`c_rep=32` (`c=256`)** |
| | `B=16, τ=8` | `6.17×` | `5.51×` | `3.89×` | `2.26×` | `1.29×` | **`0.79×`** | **`0.64×`** | **`c_rep=48` (`c=384`)** |

**Operational Guidance for DFlash2:**
1. **Use `B=16` for interactive/low-concurrency (`c_rep ≤ 16` on FP8/BF16, `c_rep ≤ 8` on NVFP4)**; step down to **`B=8` (or disable specdec)** at high concurrency (`c_rep ≥ 32` on NVFP4, `c_rep ≥ 96` on FP8) because rejected draft tokens directly waste saturated MXU FLOPs (asymptotic compute-bound ratio `≈ τ / (B × (1 + L_draft/52))`).
2. **Amdahl's Law at `128K–1M` Context:** DFlash2 accelerates **decode TPOT** identically at `128K` (`4.5×–6.9×` single-user streaming speed), but does not accelerate prompt prefill (`TTFT`), which accounts for `50%–98%` of E2E request time at `128K–1M / 256`.
3. **Hybrid KV & DCP Constraint (`vllm-torchtpu`):** Do not combine DFlash/DSpark with `--decode-context-parallel-size > 1` on Muse-Glimmer: `vllm-torchtpu` requires `--disable-hybrid-kv-cache-manager` under `DCP > 1` [^13], which disables SWA window capping across the 39 sliding layers (bloating 1M KV memory by `3.98×`). Pure TP (`DCP=1`) avoids this restriction, provided draft KV page sizes match target blocks.

---

## 7. Independent Hand Recomputes (Executed Python Verification)

All 6 checks executed in Python and verified against `roofline.py` and `sol_analyzer`:

| # | Recomputed Quantity | Closed-Form Formula | Recomputed Value | Tool Reference | Status / Finding |
| :-: | :--- | :--- | :---: | :---: | :--- |
| 1 | **Largest prefill compute row:** `Dense: FFi + FFg` (`T=8192`, `TP=2`, BF16 vendor) | `2 × 8192 × 6656 × 9984 × 2 / 1153.5e12 × 1e3` | **`1.88777 ms/layer`** (`98.164 ms` ×52; FP8: `49.082 ms`) | `roofline.py`: `1.88777 ms/layer` | **EXACT MATCH** |
| 2 | **MXU-padded op:** `Attn: QK` prefill (`head_dim=128 → 256`, 2× padding) | `2 × 16 × 8192 × 8192 × 256 / 1153.5e12 × 1e3` (`549.76` vs `274.88 GFLOP` useful) | **`0.47660 ms/layer`** non-causal (`0.23830 ms` causal) | `roofline.py`: `0.47660 ms/layer` | **EXACT MATCH + FINDING:** `roofline.py` prices single-chunk prefill QK/AV non-causally (`2×` vs causal FlashAttention), plus `head_dim=128` adds `2×` MXU contraction padding |
| 3 | **Single-user decode weight read** (`TP=2`, excl. embed lookup, WITH `o_gate`, `3479` L1 / `3690 GB/s` L0) | `26.511 GB` (BF16) / `13.930 GB` (FP8 sel) / `8.426 GB` (NVFP4 gs=16) ÷ `3479 GB/s` | **`7.620 ms`** (BF16 L1; `7.185` L0) / **`4.004 ms`** (FP8) / **`2.422 ms`** (NVFP4) | `3.15×` NVFP4 vs BF16 weight speedup | **VERIFIED** |
| 4 | **`1M/256` KV cache per seq per TC (`TP≥2`)** | `(39×2×1×128×2×2048 + 13×2×1×128×2×1048832) / 2^30` | **`0.03809 + 6.50159 = 6.53967 GiB`** BF16 (`3.26984 GiB` FP8; SWA = `0.58%`) | KV budget engine: `6.5397 GiB` | **EXACT MATCH** |
| 5 | **Prefill `8K` TP AllReduce (`109.05 MB`):** `TP2` D2D vs `TP4` 1D ICI vs `TP8` 2D ICI | `TP2`: `109.05e6 / 698.4e9 × 1e3 + 0.8589e-3` | **`0.1570 ms`** (`16.33 ms` ×104) vs `TP4`: **`1.1746 ms`** (`122.16 ms`, **7.48×**) vs `TP8`: **`0.8872 ms`** (`92.27 ms`) | `sol_analyzer`: `0.1570 / 1.1746 / 0.8872 ms` | **EXACT MATCH + FINDING:** `roofline.py:1592-1600` calls `cc.all_reduce(mach, axes=None)`, mis-pricing `TP=2` over all 16 cores (`0.7537 ms`) instead of the 2-core D2D axis |
| 6 | **Steady-state throughput identity** (`Mid 8K/1K`, `fp8_full`, `TP2xDP8`, `c=128`) | `8 × 15.9688 × (1024/1023) / ((0.01564×156.477 + 0.98436×4.049)/1000)` | **`19,876.7 tok/s`** (`T_avg = 6.4334 ms`) | `sol_analyzer`: `19,876.7 tok/s` | **EXACT MATCH** |

---

## 8. Caveats, Limitations & Unmodelled Components

1. **Ceiling Assumptions:** `roofline.py` assumes `kernel_efficiency = 1.0` and fully exposed collectives (no overlap); `sol_analyzer` L1 uses XProf sustained TPU7x clocks (`977.3 / 1954.6 TFLOP/s`, `3479 GB/s` + HBM LUT) and exposes collectives by default (`overlapped_output_tok_s` and `l0_sol_output_tok_s` give overlap/vendor upper bounds). Neither models host scheduling overhead, XLA layout/copy passes (~5–7% in real profiles), or online FP8 activation-quantization kernels (bounded via `fp8_online_unfused` +12% L2 preset).
2. **TPU7x FP4 / NVFP4 Hardware & VPU Sensitivity:** Vendor TPU7x documentation does not state a native FP4 MXU peak [^1], and TorchTitan's `NVFP4Linear` is NVIDIA Blackwell SM100+ only [^14]. In `vllm-torchtpu`, NVFP4 `Linear` layers run as W4A16 on the BF16 MXU [^6]. Empirical TPU7x microbenchmarks show fine-grained sub-channel block scaling (`B = 32..1024`) adds **`+20.5% to +27.6%` VPU overhead** (`+24.3%` at `B=32`) vs `+8.1%` for per-channel scaling (`B=K`) because scale expansion executes on the 32-bit VPU (240:1 FP8-MXU:VPU theoretical / 865:1 empirical) [^7]; hence we bracket NVFP4 between `L1` (zero VPU overhead) and `L2 VPU (+24.3%)`.
3. **Unmodelled Components in `roofline.py` (and `config.json` gaps in `sol_analyzer`):**
   - `sliding_window_attention` (`39/52` layers, `window=2048`): modelled natively by `sol_analyzer`; **unmodelled in `roofline.py`**.
   - `attention_output_gate` (`o_gate`, `52` layers, `+1.42B` params = `+5.36%`): absent from `config.json` keys so omitted by raw `sol_analyzer` and `roofline.py`; explicitly audited in Section 1.1, Section 3.2, and Section 7.
   - `vision_encoder_and_projector` (`50` ViT layers, `~1.94B` params): omitted under `--language-model-only` text serving; multimodal requests add vision encoding cost + `~3.9 GB` BF16 weights.
   - `nvfp4_w4a16_dequant` and `dflash2_speculative_drafter`: not built into `roofline.py`; modelled explicitly via `sol_analyzer` overrides and first-principles block-parallel equations in Section 2 & Section 6.
   - `layer_rope_theta = 0` (NoPE on 13 full layers): `sol_analyzer` still charges negligible `0.0001 ms` RoPE on global layers.
4. **Attention Kernel Constraints on TPU7x:** RPA v3 (`FLASH_ATTN`) hit a scoped VMEM OOM (`71.34 MiB` vs `63.94 MiB` usable limit) on `Gemma-4-31B-it` on `tpu7x-4`, where `--attention-backend CUSTOM` (`batched_rpa`) is the workaround [^15]; `head_dim = 128` caps TPU7x attention MXU utilization at 50% (`256×256` MXU) [^11]; FP8 KV parity is only recorded for `fp8_e4m3` (not `e5m2`, and not yet verified with sliding window) [^12].
5. **`roofline.py` Code Findings (Reported, Not Edited):** (a) `roofline.py:1592-1600` (`coll_tp_attn`, `coll_tp_ffn`) invokes `cc.all_reduce(mach, ...)` with `axes=None`, pricing `TP=2` over all 16 cores (`0.7537 ms`) instead of the 2-core D2D axis (`0.1570 ms` in `sol_analyzer`); (b) single-chunk prefill `Attn: QK` / `AV` omits the `0.5×` causal mask factor.

---

## References (Knowledge Base Sources)

[^1]: [Google Cloud TPU 7x (Ironwood) Specifications](https://docs.cloud.google.com/tpu/docs/tpu7x) (vendor-docs, retrieved 2026-12-30).
[^2]: [TPU7x (Ironwood) Performance Optimizations](https://docs.cloud.google.com/tpu/docs/ironwood-performance) & [Cloud TPU System Architecture](https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm) (checked 2026-10-25).
[^3]: [How to Think About TPUs (Scaling Book)](https://jax-ml.github.io/scaling-book/tpus/) (vendor-docs, checked 2026-10-25).
[^4]: [JAX `tpu_info.py`](https://github.com/jax-ml/jax/blob/<config-digest>/jax/_src/tpu_info.py) & [`tpu_info` Chip Table](https://github.com/AI-Hypercomputer/cloud-accelerator-diagnostics/blob/main/tpu_info/tpu_info/device.py) (checked 2026-10-25 / 2026-10-27).
[^5]: [TorchTPU Feature Set (`docs/feature_set.md`)](https://github.com/google-pytorch/torch_tpu/blob/main/docs/feature_set.md) (first-party-verified, retrieved 2026-12-26).
[^6]: [`vllm-torchtpu` Quantization Reference (`docs/user_guide/quantization.md`)](https://github.com/vllm-project/vllm-torchtpu/blob/main/docs/user_guide/quantization.md) (first-party-verified, retrieved 2026-12-26).
[^7]: Knowledge-base page `precision_ladder.md` (The Cloud TPU Precision Ladder: FP32 Emulation to FP8 W8A8, empirical TPU v7 sub-channel VPU sweep).
[^8]: [TorchTPU Case Study: Muse Glimmer 30B Autoregressive Inference](https://github.com/google-pytorch/torch_tpu/blob/main/docs/case_studies_muse_glimmer_30b_inference.md) (first-party-verified, retrieved 2026-12-31).
[^9]: [TorchTitan Muse Glimmer Model Concepts](https://github.com/google-pytorch/tpu-agent-suite/blob/main/package/data/knowledgebase/wiki/codebases/torchtitan/doc-concepts/muse-glimmer-model.md) (first-party-verified, retrieved 2026-12-31).
[^10]: [Google's Training Supercomputers from TPU v2 to Ironwood (`arXiv:2606.15870`)](https://arxiv.org/abs/2606.15870) (paper, retrieved 2026-12-31).
[^11]: [Ragged Paged Attention (RPA v3) for TPU (`arXiv:2604.15464`)](https://arxiv.org/html/2604.15464) (paper, retrieved 2026-12-31).
[^12]: Knowledge-base page `fp8-kv-cache-rpa.md` (FP8 KV cache with ragged paged attention: `e4m3fn`, retrieved 2026-10-12).
[^13]: [`vllm-torchtpu` Speculative Decoding Guide (`docs/user_guide/speculative_decoding.md`)](https://github.com/vllm-project/vllm-torchtpu/blob/main/docs/user_guide/speculative_decoding.md) (first-party-verified, retrieved 2026-12-31).
[^14]: [TorchTitan NVFP4 Training Concepts (`nvfp4-training.md`)](https://github.com/google-pytorch/tpu-agent-suite/blob/main/package/data/knowledgebase/wiki/codebases/torchtitan/doc-concepts/nvfp4-training.md) (first-party-verified, retrieved 2026-12-31).
[^15]: Knowledge-base page `vllm-torchtpu-attention-backend.md` (RPA v3 VMEM OOM vs `batched_rpa` `CUSTOM` backend).

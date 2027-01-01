# vLLM-TorchTPU vs. SGLang-TorchTPU: Muse-Glimmer-1.5-30B on TPU v7x-8

Direct comparison of **`vllm-torchtpu`** and **`sglang-torchtpu`** serving `meta-models/Muse-Glimmer-1.5-30B` (`--language-model-only`, `27.85B` text parameters, Online FP8 `W8A8` weights, FP8 KV cache, DVFS P-state 7) on **Cloud TPU v7x-8** (`8` chips / `16` TensorCores, `8×TP=2` sharding; plus `2×TP=8` for `1M` context). Every number is backed by raw JSONs in `results/v7x-8/` (`n=1` server launch per configuration; narrow `<3%` margins are noted as near-ties under unmeasured run-to-run variance).

---

## 1. Executive Verdict by Regime

| Workload Regime | Leader | Measured Winner vs. Runner-Up | Key Hardware Root Cause (XProf) |
| :--- | :--- | :--- | :--- |
| **Short/Mid Context Autoregressive (`128..8K`, `c=1..512`)** | **`vllm-torchtpu` FP8 Opt (`bkv=1024`)** | `1K/512 c=1`: **`158.6`** vs `123.9 tok/s` (`+28.0%`); `1K/512 c=512`: **`29,562.5`** vs `22,159.0` Opt 2 (`+33.4%`) / `24,659.3` Opt 1 (`+19.9%`) | vLLM's `bkv=1024` cuts `RPAd` `5.84×` (`20.25 → 3.45 ms`) and runs `decode_c1` in `6.15 ms` vs SGLang's `7.87 ms` (`~1.7 ms` lower fixed step overhead). |
| **Long & Ultra-Long Context (`32K..512K`, `8×TP=2`)** | **`sglang-torchtpu` FP8 Opt 2 (`ps=512`, `small_m=0`)** | `32K c=64`: **`3,945.4`** vs `3,340.2 tok/s` (`+18.1%`); `256K c=8`: **`114.8`** vs `85.8` (`+33.8%`); `512K c=8`: **`41.5`** vs `28.5` (**`+45.3%` / `1.45×`**, TTFT `45.94 s` vs `68.44 s` = **`1.49×` faster**, TPOT `8.59 ms` vs `11.26 ms` = **`1.31×` lower**) | SGLang's `pallas_tpu_rpa_batched` with `--page-size 512`, `RPA_EXP2_SOFTMAX=1`, and `RPA_SKIP_FULL_TILE_MASK=1` cuts `32K` Full `RPAm` `-17.6%`, scales flatly to `512K` (`8.55 ms` TPOT vs vLLM `bkv=1024`'s `11.30 ms`), and avoids vLLM's `512K` prefill slope penalty. |
| **Cold Ultra-Long `1M` Context (`2×TP=8`)** | **`vllm-torchtpu` FP8 `2×TP=8`** | `1M c=1` cold (`hit=0%`): **`3.25 tok/s`** (`75.20 s` TTFT, `13.72 ms` TPOT, `5/5` Needle `128K–999K`); `512K c=1` cold (`hit=0%`): **`27.44 s` TTFT** (**`2.49×`** faster than vLLM `8×TP=2` `68.37 s`, **`1.63×`** faster than SGLang Opt 2 `44.77 s`) | `TP=8` (`mnbt=16384`) spreads attention and prefill FLOPs across 4 chips per replica (`1` full host), cutting cold `512K` TTFT `2.49×` vs vLLM `8×TP=2`. *(With `78.6%` warm prefix cache hit, `1M` TTFT drops to `25.61 s`.)* |
| **Interactive Natural Text + DFlash-2 (`c=1..64`)** | **Near-tie (`c=1` `2.6%`, `c=8` `0.6%` within `n=1` variance)** | `c=1`: vLLM **`397.1 tok/s/user`** (`2.52 ms`, `3.24` tok/step) vs SGLang **`387.1 tok/s/user`** (`2.58 ms`, `3.12` tok/step); `c=8`: SGLang **`2,554.4`** vs vLLM `2,538.1 tok/s`; `c=64`: vLLM **`10,585.6`** (`224.7 tok/s/u`, `4.45 ms`) vs SGLang `10,204.8 tok/s` (`203.5 tok/s/u`, `4.92 ms`, `72.5 ms` vs `324.8 ms` TTFT) | Both sustain `>3.0` accepted tok/step (`95–96%` GSM8K, `100%` Needle); XProf shows SGLang's `c=1` TPU step (`7.931 ms` p50) is `-2.15%` faster than vLLM's (`8.105 ms`) via FP8 draft (`-513 µs`) and `twoshot_all_reduce_tp2` (`2.60 µs`), while vLLM edges `c=1` per-user tok/s via higher acceptance (`3.24` vs `3.12`). |
| **Short-Prompt Burst + DFlash-2 (`128/128 c=64..256`)** | **`sglang-torchtpu` DFlash-2** | `128/128 c=64`: **`22,996.0`** vs `12,886.7 tok/s` (**`1.78×`**); `128/128 c=256`: **`27,969.5`** vs `10,500.3 tok/s` (**`2.66×`**, TTFT `149 ms` vs `1,491 ms`) | SGLang's experimental `TpuBlockSpecWorker` avoids vLLM's `c=256` chunked-prefill/spec queuing slowdown on short bursts. |
| **Long-Context `64K` + DFlash-2 (`64K/256`)** | **`sglang-torchtpu` DFlash-2** | `64K c=1`: **`91.9`** vs `80.1 tok/s` (**`+14.7%`**, TTFT `2.37 s` vs `3.01 s`); `64K c=16`: **`758.2`** vs `653.8 tok/s` (**`+16.0%`**, TTFT `3.59 s` vs `4.57 s`) | SGLang's faster `pallas_tpu_rpa_batched` prefill (`-21.5%` TTFT) carries directly into DFlash-2 long-context serving. |
| **High-Batch Synthetic `1K/512` + DFlash-2** | **`vllm-torchtpu` DFlash-2** | `1K/512 c=256`: **`40,901.9`** vs `28,042.2 tok/s` (**`1.46×`**); `1K/512 c=512`: **`36,717.9`** vs `30,208.4 tok/s` (**`1.22×`**) | vLLM sustains lower high-batch verify TPOT (`3.97` vs `6.46 ms` at `c=256`, `9.51` vs `12.38 ms` at `c=512`); XProf shows SGLang `bs=64/replica` hits `33.02 ms` `RPAm-p512-b1-q768` (`44.4%`), `4.58 ms` full-vocab FP32 logits/argmax, and `3.35 ms` Draft `topk.2` `{0,1}` cliff. |

---

## 2. Autoregressive Comparison (`8×TP=2`, Online FP8 + FP8 KV, `512K` Context)

| Benchmark Cell | vLLM FP8 Opt (`bkv=1024`) | SGLang FP8 Opt 2 (`ps=512`, `small_m=0`) | SGLang / vLLM Throughput | vLLM TTFT p50 | SGLang TTFT p50 | vLLM TPOT Mean | SGLang TPOT Mean |
| :--- | ---: | ---: | :-: | ---: | ---: | ---: | ---: |
| `isl128_osl128_c1` | **160.2 tok/s** | 123.7 tok/s | 0.77× | **18 ms** | 28 ms | **6.15 ms** | 7.92 ms |
| `isl128_osl128_c256` | **25,385.4 tok/s** | 22,188.1 tok/s | 0.87× | 206 ms | **169 ms** | **8.08 ms** | 9.56 ms |
| `isl1k_osl512_c1` | **158.6 tok/s** | 123.9 tok/s | 0.78× | **65 ms** | 79 ms | **6.19 ms** | 7.93 ms |
| `isl1k_osl512_c64` | **8,506.6 tok/s** | 7,325.0 tok/s | 0.86× | 280 ms | **181 ms** | **6.90 ms** | 8.18 ms |
| `isl1k_osl512_c256` | 22,158.1 tok/s | 22,476.8 tok/s *(near-tie)* | 1.01× | **647 ms** | 721 ms | 10.18 ms | **9.59 ms** |
| `isl1k_osl512_c512` | **29,562.5 tok/s** | 22,159.0 tok/s *(Opt 1: 24,659.3)* | 0.75× *(0.83×)* | **773 ms** | 1,363 ms | **15.23 ms** | 18.70 ms |
| `isl8k_osl1k_c128` | 9,581.2 tok/s | **10,335.9 tok/s** | **1.08×** | **1,513 ms** | 1,692 ms | 11.40 ms | **10.38 ms** |
| `isl32k_osl1k_c64` | 3,340.2 tok/s | **3,945.4 tok/s** | **1.18×** | **4,146 ms** | 4,175 ms | 14.48 ms | **11.90 ms** |
| `isl64k_osl256_c16` | 533.6 tok/s | **611.4 tok/s** | **1.15×** | 4,397 ms | **3,531 ms** | 12.51 ms | **11.92 ms** |
| `isl128k_osl256_c8` | 217.3 tok/s | **254.8 tok/s** | **1.17×** | 7,454 ms | **5,678 ms** | **7.51 ms** | 8.26 ms |
| `isl256k_osl256_c8` | 85.8 tok/s | **114.8 tok/s** | **1.34×** | 21,516 ms | **15,104 ms** | 8.76 ms | **8.43 ms** |
| `isl512k_osl256_c1` | 3.6 tok/s | **5.5 tok/s** | **1.52×** | 68,370 ms | **44,768 ms** | 11.30 ms | **8.55 ms** |
| `isl512k_osl256_c8` | 28.5 tok/s | **41.5 tok/s** | **1.45×** | 68,436 ms | **45,943 ms** | 11.26 ms | **8.59 ms** |
| `pc_isl8k_p6144_hr100_c64` | **5,742.9 tok/s** | 4,522.2 tok/s* *(Base: 5,296.1)* | 0.79× | 664 ms | **651 ms** *(469 ms)* | **8.33 ms** | 11.09 ms |
| `pc_isl32k_p28k_hr100_c32` | 2,089.6 tok/s | 1,937.8 tok/s* *(Base: **2,301.6**)* | 0.93× *(1.10×)* | 1,249 ms | **742 ms** *(650 ms)* | **8.85 ms** | 11.43 ms |

*\*Run 9 SGLang Opt 2 recorded `0.0` `sglang:cache_hit_rate` delta on `pc_*` cells (vs. `+0.75` on Run 7 Base).*

---

## 3. Native DFlash-2 Speculative Decoding Comparison (`8×TP=2`, `128K` Context)

### A. Natural-Text Interactive Prompts (`natural_text_spec_bench.json`, 8 Coding/Math/Prose Prompts, `~30` In / `512` Out Tokens)

| Concurrency | vLLM DFlash-2 (`per_user` / `agg` / `TPOT`) | SGLang DFlash-2 (`per_user` / `agg` / `TPOT`) | vLLM Mean Tok/Step | SGLang Mean Tok/Step | Matched Per-User/TPOT Speedup vs Own FP8 Autoreg. (`c=1`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`c=1`** (`8` reqs) | 397.1 tok/s/u / 392.3 tok/s / 2.52 ms | 387.1 tok/s/u / 380.1 tok/s / 2.58 ms | `3.24` | `3.12` | vLLM **`2.46×`** (`397.1/161.5`) / SGLang **`3.07×`** (`387.1/126.1`) |
| **`c=8`** (`24` reqs) | 395.8 tok/s/u / 2,538.1 tok/s / 2.53 ms | 385.2 tok/s/u / 2,554.4 tok/s / 2.60 ms | `3.24` | `3.12` | Near-tie (`0.6%` agg delta) |
| **`c=64`** (`128` reqs) | **224.7 tok/s/u** / **10,585.6 tok/s** / **4.45 ms** | 203.5 tok/s/u / 10,204.8 tok/s / 4.92 ms | `3.15` | `3.01` | — |

### B. Synthetic Serving Suite Highlights (`core_cold` + `long_cold`, `8×TP=2`, DFlash-2 Enabled)

| Benchmark Cell | vLLM DFlash-2 (`tok/s` / `TPOT`) | SGLang DFlash-2 (`tok/s` / `TPOT`) | SGLang / vLLM |
| :--- | ---: | ---: | :-: |
| `isl128_osl128_c1` | 917.7 / 0.92 ms | **937.7 / 0.87 ms** | 1.02× *(near-tie)* |
| `isl128_osl128_c64` | 12,886.7 / 1.73 ms | **22,996.0 / 1.97 ms** | **1.78×** |
| `isl128_osl128_c256` | 10,500.3 / 11.67 ms | **27,969.5 / 5.81 ms** | **2.66×** |
| `isl512_osl256_c64` | 17,421.4 / 1.82 ms | **22,803.4 / 1.79 ms** | **1.31×** |
| `isl512_osl256_c256` | **31,431.7 / 4.08 ms** | 29,289.9 / 5.90 ms | 0.93× |
| `isl1k_osl512_c256` | **40,901.9 / 3.97 ms** | 28,042.2 / 6.46 ms | 0.69× |
| `isl1k_osl512_c512` | **36,717.9 / 9.51 ms** | 30,208.4 / 12.38 ms | 0.82× |
| `isl32k_osl1k_c64` | **5,609.4 / 6.99 ms** | 4,741.2 / 8.36 ms | 0.85× |
| `isl64k_osl256_c16` | 653.8 / 6.03 ms | **758.2 / 6.80 ms** | **1.16×** |

---

## 4. Practical Deployment Guidance

- **General-purpose high-throughput autoregressive serving (`<=16K` context):** Use **`vllm-torchtpu` Online FP8 (`8×TP=2`, `VLLM_TPU_RPA_DECODE_MAX_BKV=1024`)** (`29,562.5 tok/s` peak, `6.19 ms` `c=1` TPOT).
- **Long-context multi-tenant serving (`32K–512K`):** Use **`sglang-torchtpu` Online FP8 Opt 2 (`8×TP=2`, `--page-size 512`, `SGLANG_TPU_ENABLE_FP8_LINEAR_SMALL_M_KERNEL=0`, `RPA_EXP2_SOFTMAX=1`, `RPA_SKIP_FULL_TILE_MASK=1`)** (`+15%` to `+45.3%` higher throughput and up to `1.49×` faster TTFT than vLLM `8×TP=2`).
- **Interactive coding / agentic chat (`<=128K`):** Enable **DFlash-2 speculative decoding** on either engine (`387–397 tok/s/user`, `~2.55 ms` TPOT, `95–96%` GSM8K). Choose **SGLang DFlash-2** for short-prompt bursts (`128/128 c=64..256`) and `64K` TTFT, or **vLLM DFlash-2** for peak `1K/512` throughput (`40,901.9 tok/s`) and shared-prefix caching (`8,760.8 tok/s`).
- **Ultra-long `512K–1M` context with low cold TTFT:** Use **`vllm-torchtpu` Online FP8 `2×TP=8` (`bkv=1024`, `mnbt=16384`)** (`27.44 s` cold TTFT at `512K`, `75.20 s` cold TTFT at `1M`, `5/5` Needle up to `999.2K` actual tokens).

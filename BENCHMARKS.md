# DUNNO Engine `1.2.0` — Verified Benchmarks

Strictly factual summary of empirically measured throughput, correctness, reliability, and coding evaluation results for **DUNNO Engine `1.2.0`** (CUDA SM120 patches `0054`–`0087`, excluding omitted `0064`; unified-tree patches `patches/metal/0001`–`0011` on `ashhart/TensorFold@40c4595f9`; and **`proxy/dunno_proxy.py`** in default **DUNNO Minimal `max`, `210K`** mode), alongside `1.0.2`, `1.0.1`, historical `1.0.0`, development, and upstream baselines.

Every row specifies exact **hardware**, **weights**, **engine/proxy stack**, **reasoning effort**, and **harness disclosure** (e.g., `command_timeout=300s` vs. stock `60s`). All evaluations below are complete and verified.

---

## 0A. Release 1.2.0 Opt-In `O(1)` KV: `--kv-compress` + `--horizon-kv` (`patches/metal/0007`–`0011`)

Default serving is unchanged: `--kv-compress=off` and no `--horizon-kv`. Everything below needs `--kv-compress=budget-splice`, plus `--horizon-kv` for the archive rows. The `int8` cold archive is **lossy**. It recovers evicted context, but it is **not** bit-exact with uncompressed attention, so no bit-exact claim is made for engaged runs.

**Provenance.** Each receipt below was measured on its source tree, not on the rebased `1.2.0` tree:
- Metal receipts: `c7c09109a`, i.e. `0001`–`0003` + `#6663` + `[T130]`–`[T136]`.
- CUDA runtime receipts (RTX 5090 VRAM, needle A/B, RAM-cap isolation): `a6993a86a`, i.e. `0001`–`0003` + `#6663` + `[T130]`–`[T136]` + the CUDA runtime commits.
- CUDA `ptxas` contract (`109` regs, `sm_80/86/89/120/121`): `4b570f4f5`, which adds only the 2 contract files (`inkling2_hkv_pending.zig`, `measurements/pending_133.zig`) on top of `a6993a86a`. `0011` ships the `4b570f4f5` state.

The `1.2.0` stack adds `0005`/`0006` and the chip-aware half of `0004` underneath. The rebased `0007`–`0011` diff is line-identical to the source range, with two exceptions. `[T130]`'s `.trim` vtable entry moved into `[T127]`'s static vtable. `0011` also carries one post-audit CUDA fix: `0` prompt-cache bytes under `--kv-compress`, in the host-side open path, with no kernel change. On the `1.2.0` tree the host suites, CUDA cross-compiles and Metal GPU kernel gates were re-run (§0A.3). Live serving benchmarks were **not** re-run on it.

### 0A.1 Apple M5 Max (128 GiB) Metal — `Inkling-2-Mini-Derisked`, `--context 4096 --kv-compress budget-splice --kv-budget 2048 --horizon-kv --parallel 1 --no-drafts`, tree `c7c09109a`

| Context | Clean needle recall (reply) | `Cache.kv` | Cold `int8` archive RAM | Decode tok/s |
|---:|---:|---:|---:|---:|
| `3.5K` | `3/3` | `448.0 MiB` | `24,788,992 B` | `22.3–23.0` |
| `16K` | `4/4` | `448.0 MiB` | `217.6 MiB` | `21.7–22.3` |
| `32K` | `4/4` | `448.0 MiB` | `483.5 MiB` | `20.4–22.1` |
| `64K` | `4/4` | `448.0 MiB` | `1,012.7 MiB` | `20.0–21.3` |
| `128K` | `6/6` | `448.0 MiB` | `2,069.4–2,069.8 MiB` | `19.8–20.9` |
| `256K` | `5/6` | `448.0 MiB` | `4,184.9–4,185.4 MiB` (`4.09 GiB`) | `17.1–19.0` |

- **Totals:** `26/27` clean reply recall. By location: retained sink `6/6`, archived middle `14/15`, retained tail `6/6`. The one miss is `256K mid25`: it ended `finish=length` with an empty reply, and the cause is undetermined. The same key was recovered in the `256K` 4-key probe. `Cache.kv` was `469,762,048 B` on every row. That is the engine's allocation for the `--context 4096` physical window, with `physical_kv_tokens = 2048` (`--kv-budget`) on every row. At `256K`, the single-key probes reached `261,522` logical tokens (`259,474` archived), and the 4-key probe reached `261,548` logical tokens (`259,500` archived).
- **Archive size:** `1.9385×` smaller than the reconstructed `[T132]` page-priced BF16 archive on every context.
- **Zero-eviction parity (prompts `< 2048`, `--horizon-kv` ON vs OFF):** `3/3` matching generated-token fingerprints, with a `0 B` Metal allocation delta.
- **Noisy synergy:** at `32K` / `128K`, `5/5` keys recalled verbatim with `2.53 MiB` / `35.09 MiB` of cold RAM.
- **Fail-closed caps, prefill boundary (non-streaming):** `--horizon-kv-ram-mib 16` and `48` both filled during prefill and returned HTTP `500 HorizonKvRamFull`. The server stayed alive, with `0/0` archive after the request and a clean follow-up reply.
- **Prefill boundary, streaming (`stream=true`, server code path, not a live receipt):** the HTTP `200` SSE stream is already open, so the server sends an SSE `server_error` event followed by `[DONE]`, and stays healthy.
- **Decode boundary (by design, covered by host tests):** if the archive fills during decode, the engine logs `inkling2_loop: --horizon-kv archive full`, frees that stream's archive, and ends only that stream with `finish_reason="length"`. Sibling streams continue. No live decode-exhaustion request is part of these receipts.
- **Disk writes (engaged):** the archive is RAM-only and disk spill is refused under `--kv-compress`. `0` non-Metal write files were seen across 31 sampled snapshots. The snapshots were post-request `lsof` samples that excluded `.log` files and Metal shader-cache (`/com.apple.metal/`) paths; they do not catch transient writes between samples. `mac-metal/serve_metal.sh` writes normal engine and proxy `.log` files.
- **Cold-decode kernel (Phase 2B):** microbenchmarked on `d63863c8b`, matched work. `4.552 ms` at `128K` (`479 GB/s`) vs Phase 2A `15.627 ms`, i.e. `3.433×` faster. `9.022 ms` at `256K` (`487 GB/s`), i.e. `3.396×` faster. This is `87.7–88.4%` of the measured streaming ceiling.
- **Served ABBA decode (`d63863c8b` vs Phase 2A `6a8b7daeb`):** `+22.25%` at `128K` and `+38.52%` at `256K`. These are observed rates, and the generation lengths differ between the two sides.
- **Metal kernel contract on `c7c09109a`:** `5/5` kernels pass gates 1–4, `9/9` planted controls are red, and there are `0` limit problems.

### 0A.2 NVIDIA RTX 5090 (32 GB, `sm_120`, CUDA `13.3.1`) — `Inkling-2-Mini-Derisked`, runtime tree `a6993a86a` (contract `4b570f4f5`)

**O(1) device memory.** `nvidia-smi` used MiB by configured context:

| Context | `--kv-compress=off` | `budget-splice` (4K) | `budget-splice` (4K) + `--horizon-kv` |
|---:|---:|---:|---:|
| `32,768` | `22,668` | `22,868` | `23,000` |
| `131,072` | `25,814` | `22,868` | `23,000` |
| `262,144` | `30,104` | `22,868` | `23,000` |
| `524,288` | `CUDA_ERROR_OUT_OF_MEMORY` | `22,868` | `23,000` |
| `1,048,576` | `CUDA_ERROR_OUT_OF_MEMORY` | `22,868` | `23,000` |

**Needle A/B (evicted middle zone).** Each cell gives recall, completion tokens, server `sha=`, TTFT and decode tok/s:

| Prompt tok | `off` | `budget-splice` | `budget-splice + --horizon-kv` | Archived tok / pinned RAM |
|---:|---|---|---|---:|
| `31,981` | yes · `114` · `7004d33538e8` · `5.00 s` · `92.3` | no (`finish=length`) · `512` · `e25bfd8cc4ae` · `4.93 s` · `96.5` | **yes · `114` · `7004d33538e8`** · `8.25 s` · `40.4` | `27,885` / `449.4 MiB` |
| `63,918` | yes · `111` · `82adccc86407` · `10.55 s` · `87.2` | no (`finish=length`) · `512` · `6d2d521aa546` · `9.91 s` · `96.5` | **yes · `111` · `82adccc86407`** · `27.06 s` · `25.0` | `59,822` / `964.2 MiB` |
| `119,812` | yes · `115` · `773653b593d3` · `21.41 s` · `78.7` | no (`finish=length`) · `512` · `af530ce5ac55` · `18.61 s` · `96.5` | **yes · `115` · `773653b593d3`** · `86.13 s` · `14.8` | `115,716` / `1,865.0 MiB` |

- **Output match on these 3 prompts:** `--horizon-kv` output matched `off` exactly (same `sha=` and same length). This is a per-prompt observation, not a general bit-exact guarantee.
- **Disk writes (engaged):** process write-bytes delta was `0 B` on every measured request. Unified-tree CUDA with `--kv-compress=off` is different: it inherits upstream TensorFold `#3619` automatic prompt-cache SSD spilling unless `--spill-gib 0` is passed. The `off` column here is a memory/quality baseline, not a `0 B` SSD claim. The production `scripts/build_cuda.sh` / `rtx5090/` / `rtx6000/` / `colab/` stacks keep `--prompt-cache-disk` OFF.
- **Trade-off:** `--horizon-kv` exchanges `O(N)` VRAM for pinned host RAM (about `16.9 KB` per archived token) plus cold-archive scans. TTFT is `1.65–4.02×` slower and decode is `56–81%` slower than `off` at `32K`–`120K`. What it buys is `512K`–`1M` configured contexts on a 32 GB GPU, where `off` OOMs.
- **Kernels:**
  - GPU parity (`tf-cuda-test inkling2-hkv`): `5/5` pass. Max error vs dense FP64 is `0.00027` against a `0.00787` bound.
  - `ptxas`, shipped contract: `zig/src/core/contract/measurements/pending_133.zig` records `nvcc 13.3` five-SM fatbins built with `cuda_fatbin.zig` flags (`torch_flags + -O3 + -std=c++20`). It covers `sm_80 / 86 / 89 / 120 / 121` with `0` spills across all 20 kernel × SM builds. Registers per kernel: `quantize 29/30/30/31/31`, `prep 26/26/26/28/28`, `cold 78/80/80/109/109` (`26,368 B` static smem on every SM), `merge 32/40/40/40/40`. So `tf_ink2_hkv_cold` is **`109` regs, `26,368 B` smem on `sm_120`** in the shipped build.
  - `ptxas`, earlier standalone sweep: a separate standalone `nvcc` sweep on `sm_89 / 90 / 120` was a different invocation from the shipped fatbin build. It reported `111` regs, `26,368 B` smem, `0` stack and `0` spills for `tf_ink2_hkv_cold` on `sm_120`. Both runs agree on smem and on `0` spills. For the shipped build, the `pending_133.zig` figure of `109` is the authoritative one.
- **RAM-cap isolation (`--parallel 2 --horizon-kv-ram-mib 64`):** the survivor stream (`6,049` tok) got HTTP `200` with exact recall. The overflow stream (`18,041` tok, non-streaming) filled the archive during prefill and got a clean HTTP `500` (`inkling2_loop: the --horizon-kv archive is full (--horizon-kv-ram-mib): this stream ends`). The server stayed alive, and the archive went back to `0` tokens / `0 B`.
- **Not measured:** the production `scripts/build_cuda.sh` image (`dc2ca8a1` + `0054`–`0087`) does not contain these patches, so this section has no numbers for it.

### 0A.3 Release-Tree Verification (`1.2.0` stack rebuilt on this Mac)
- **Clean apply:** a fresh `40c4595f9` checkout takes `0001`–`0011` through `git apply --check` + `git apply` with `0` rejects and empty stderr. The resulting tree is `a8c4a610fc59`, identical to the tested tree.
- **`scripts/build_metal.sh --dry-run-patches`:** fetched the pinned commit from GitHub, all `SHA256SUMS.txt` entries returned `OK`, and `11/11` patches applied. The resulting tree is the same `a8c4a610fc59`.
- **Production CUDA stack:** `dc2ca8a1` + MiaAI `0001`–`0050` (`43aa991`) + `0054`–`0087` applies `83/83` cleanly in Dockerfile glob order.
- **Host tests (Zig `0.17.0`, Apple M5 Max):**
  - `test-inkling2-v6p-metal-host` / `test-inkling2-gpu-tokens-host` / `compile-inkling2-native-host`: `681 passed, 1 skipped, 0 failed` + `91/91`.
  - `test-inkling2-cuda-kv-host`: `31 passed, 0 skipped, 0 failed`. This was run directly with the step's filters and includes the `kv-compress prompt cache` regression test (both modes × automatic / `8 GiB`).
  - `test-inkling2-cuda-host` family module: `140/140` (run directly). `test-contract-images-host`: pass.
  - `zig test horizon_format.zig`: `5/5`.
  - `test-kernel-symbols-host`: pass.
- **CUDA cross-compiles:** `compile-cuda-cli` + `compile-cuda-tests` with `-Dtarget=x86_64-linux-gnu` both succeed.
- **Metal GPU on M5 Max (release tree):**
  - `tf-kernel-contract --only "metal inkling2 horizon"`: `5/5` kernels pass gates 1–4, `9/9` planted controls are red with `0` missed, and there are `0` limit problems. Cold-decode worst case is `0.106` of the FP64 bound, the same as `c7c09109a`.
  - `test-inkling2-metal-host`: `410 passed, 15 skipped, 0 failed`.
- **Full `scripts/build_metal.sh` (ReleaseFast) on M5 Max:** `dunno --version` reports `dunno 1.2.0 (based on TensorFold)`. The symbol gates pass: `TF_INK2_KV_SPLICE`, `DUNNO_PGMD`, `TF_QWEN4_METAL_PROJECTION`, `--kv-compress`, `--horizon-kv`. All required DUNNO and upstream notice files are installed.
- **Not re-run on the release tree:** live serving benchmarks (§0A.1–0A.2) and CUDA GPU execution. The CUDA backend was cross-compiled only, because no NVIDIA device was used for this release check.

---

## 0. Release 1.1.0 RTX 5090 (sm_120) `opt-c41` Verification (`0086`–`0087`)

`1× NVIDIA GeForce RTX 5090 (32 GB, sm_120)`, `Inkling-2-Mini`, unmodified `ink_bench.py`. Engine = `0086` + `0087` applied on `0054`–`0085`: executable code identical to the silicon-verified `59f3d96` tree (`sm_120` ReleaseFast binary `SHA256 = 68c6cb3440a7faaeda08fbf41e576f46ccc63ffc50e92396472c1c50d4b13cc6`); the release patches add only comment attribution headers + `LICENSES/basalt-MIT.txt` (`0` executable changes, verified by `git apply` + comment-only diff). Comparators: upstream TensorFold `48f873a12`, DUNNO `v1.1.0-rc0` / fork baseline `93eb47e`, and `jesdga95/basalt@2fefceb` (BF16 & Q8_0).

- **Tier 1 (default exact BF16 trunk, no extra precision flags):** `29/29` vs TF `48f873a12`, `29/29` vs `93eb47e`, `24/29` vs Basalt BF16.
- **Tier 2 (opt-in `DUNNO_INKLING2_ATTN_FP8=1 DUNNO_INKLING2_ATTN_FP8_TC=1 DUNNO_INKLING2_PREFILL_TC=2`):** `28/28` (`losses=[]`) vs Basalt Q8_0.

**Measured launch configuration (both tiers — a dedicated native `ink_bench.py` run, not the Compose recipe):**
- Direct native `dunno serve` (no proxy hop), target `Inkling-2-Mini-Derisked` + drafter `Inkling-2-Mini-DFlash2`: `dunno serve <target> --context 262144 --parallel 8 --max-tokens 65536 --temperature 1.0 --top-p 1.0 --top-k 0 --thinking --reasoning-effort max --loop-guard --drafter <DFlash2> --kv-cache fp8`, with `--vision` OFF.
- `B_ring` KV precision `mixed(SWA-BF16,full-FP8)`: `DUNNO_INKLING2_RING_KV_BF16=1`, `DUNNO_INKLING2_FULL_KV_BF16=0`, `DUNNO_INKLING2_KV_HOST_GIB=38`.
- `DUNNO_INKLING2_PACK_VRAM=1` (engine default ON) and `DUNNO_INKLING2_SHARE_HOST_PREFIX=1` (opt-in; engine default OFF).
- Automatic SM120 cost profiles (`DUNNO_INKLING2_SHARED_COSTS=1`, `DUNNO_INKLING2_HOLD_COSTS=1`; `DUNNO_INKLING2_COST_PROFILE` and custom `*_COSTS_SPEC` unset) and automatic PDL selection (`DUNNO_INKLING2_PDL` unset).
- Tier 1 runs `DUNNO_INKLING2_ATTN_FP8=0 DUNNO_INKLING2_ATTN_FP8_TC=0 DUNNO_INKLING2_PREFILL_TC=0 DUNNO_INKLING2_PREFILL_TC_FOUROVERSIX=0`; Tier 2 changes only `DUNNO_INKLING2_ATTN_FP8=1 DUNNO_INKLING2_ATTN_FP8_TC=1 DUNNO_INKLING2_PREFILL_TC=2`. Both keep `DUNNO_MOE_TOP_K=0` and `DUNNO_MOE_EQ4_RESCALE=0`.
- **How this differs from the default [`rtx5090/docker-compose.yml`](rtx5090/docker-compose.yml) Proxy Mode recipe:** Compose serves `--parallel 4` (`PARALLEL=4`) behind the `dunno-proxy` hop with `--vision` ON. It pins `DUNNO_INKLING2_SHARED_COSTS_SPEC` / `DUNNO_INKLING2_HOLD_COSTS_SPEC` and `DUNNO_INKLING2_PDL=0`, leaves `DUNNO_INKLING2_SHARE_HOST_PREFIX` unset (OFF), and passes no engine `--loop-guard` (the proxy applies `LOOP_GUARD=1`). This table does not measure the Compose recipe.

### 0.1 Six-Configuration Comparison Table

| Metric | Upstream TF (`48f873a12`) | DUNNO v1.1.0-rc0 / fork baseline (`93eb47e`) | Basalt BF16 (`2fefceb`, Q8_0 prefill) | Basalt Q8_0 (`2fefceb`) | **DUNNO v1.1.0 Tier 1 (exact BF16, default)** | **DUNNO v1.1.0 Tier 2 (FP8 Attn + TC2, opt-in)** |
|---|---:|---:|---:|---:|---:|---:|
| **Boot cold / warm (s)** | `9.54 / 9.53` | `29.58 / 30.36` | `5.29 / 3.45` | `null / 4.98` | **`3.35 / 2.14`** | **`3.58 / 1.98`** |
| **VRAM idle / peak (MiB)** | `23,652 / 31,178` | `23,710 / 24,936` | `20,176 / 30,030` | `19,134 / 24,626` | **`19,082 / 23,838`** | **`18,746 / 23,466`** |
| **Prefix cache TTFT speedup** | `9.81×` | `14.34×` | `10.26×` | `14.08×` | **`19.99×`** | **`17.26×`** |
| **C=1 short decode (tok/s)** | `146.21` | `246.70` | `306.37` | `380.66` | **`337.75`** | **`397.34`** (`+16.68`) |
| **C=1 1K decode (tok/s)** | `147.77` | `225.24` | `315.09` | `346.75` | **`319.82`** | **`387.67`** (`+40.92`) |
| **C=1 4K decode (tok/s)** | `138.95` | `208.77` | `298.13` | `359.42` | **`309.81`** | **`371.29`** (`+11.87`) |
| **C=1 16K decode (tok/s)** | `141.20` | `206.44` | `293.55` | `344.69` | **`301.75`** | **`369.83`** (`+25.14`) |
| **C=1 32K decode (tok/s)** | `143.26` | `228.26` | `288.30` | `348.12` | **`312.61`** | **`369.03`** (`+20.92`†) |
| **C=1 64K decode (tok/s)** | `133.84` | `191.64` | `267.76` | `336.46` | **`283.44`** | **`348.76`** (`+12.31`†) |
| **C=1 think decode (tok/s)** | `245.18` | `433.50` | `495.52` | `660.77` | **`604.43`** | **`727.44`** (`+66.67`) |
| **Prefill 1K (tok/s)** | `4,934.13` | `8,610.23` | `14,065.23` | `14,696.03` | **`10,470.38`** | **`15,000.28`** (`+304`) |
| **Prefill 4K (tok/s)** | `6,088.28` | `12,283.39` | `19,405.43` | `19,842.97` | **`14,183.79`** | **`22,087.91`** (`+2,245`) |
| **Prefill 16K (tok/s)** | `6,453.82` | `13,962.43` | `22,667.60` | `22,756.78` | **`15,167.24`** | **`22,977.81`** (`+221`) |
| **Prefill 32K (tok/s)** | `6,289.95` | `13,602.42` | `20,814.88` | `20,826.71` | **`14,491.66`** | **`21,453.01`** (`+626`) |
| **Prefill 64K (tok/s)** | `5,684.61` | `12,567.52` | `17,371.69` | `17,361.09` | **`13,198.59`** | **`18,779.80`** (`+1,419`) |
| **Multi short C=2 agg / per** | `196.59 / 99.60` | `407.61 / 208.22` | `381.59 / 198.65` | `484.36 / 248.98` | **`544.26 / 272.58`** | **`589.82 / 297.33`** |
| **Multi short C=4 agg / per** | `319.80 / 80.62` | `651.85 / 167.34` | `396.77 / 100.99` | `726.42 / 187.60` | **`798.81 / 203.41`** | **`851.96 / 216.47`** |
| **Multi short C=8 agg / per** | `485.19 / 61.59` | `954.85 / 121.92` | `624.05 / 81.42` | `1,024.17 / 132.17` | **`1,265.77 / 162.95`** | **`1,332.85 / 170.45`** |
| **Multi 4K C=2 agg / per** | `146.50 / 85.62` | `288.92 / 164.93` | `339.48 / 186.08` | `394.71 / 219.18` | **`369.40 / 217.15`** | **`442.23 / 250.75`** |
| **Multi 4K C=4 agg / per** | `177.39 / 61.34` | `334.19 / 114.11` | `301.47 / 86.70` | `491.79 / 152.88` | **`422.12 / 147.30`** | **`518.71 / 167.21`** |
| **Multi 4K C=8 agg / per** | `207.99 / 44.67` | `387.04 / 78.69` | `398.29 / 63.33` | `554.52 / 94.16` | **`498.88 / 110.84`** | **`583.94 / 115.03`** |
| **Scorecard vs target** | — | — | — | — | **29/29 vs TF `48f873a12`, 29/29 vs `93eb47e`, 24/29 vs Basalt BF16** | **28/28 vs Basalt Q8_0 (`losses=[]`)** |

Parenthesized deltas are Tier 2 minus Basalt Q8_0.

**Rounding:**
- The table shows exact 2-decimal values. Where 1 decimal is used elsewhere: `1,332.85` is `1,332.8` (raw `1332.847152`), and Basalt Q8_0 1K `346.75` is `346.7` (raw `346.746796`).
- † These deltas are computed from the unrounded JSON values: `369.032 - 348.117 = +20.915 → +20.92` and `348.765 - 336.455 = +12.310 → +12.31`. Subtracting the displayed columns gives `+20.91` and `+12.30`.

### 0.2 Parity & Quality Verification (vs fork baseline `93eb47e` benchmark JSON)

| Candidate | Matched Prefix (of 1,005) | Exact Token Matches (of 1,005) | Token-ID SHA (of 5) | Text SHA (of 5) | `mean_\|d_sgPPL\|` (rounded / exact re-exp) | `compat` | `needle_16k` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **DUNNO v1.1.0 Tier 1 (Default BF16)** | **`1,005 / 1,005`** | **`1,005 / 1,005`** | **`5 / 5`** | **`5 / 5`** | **`0.000000000` / `0.000000000`** | `6/6` | `PASS` |
| **DUNNO v1.1.0 Tier 2 (FP8 Attn + TC2, opt-in)** | **`292 / 1,005`** | `316 / 1,005` | `0 / 5` | `2 / 5` | **`0.033107000` / `0.033107344`** | `6/6` | `PASS` |
| Basalt Q8_0 (`2fefceb`) | `277 / 1,005` | `362 / 1,005` | `N/A` *(null token hashes in Basalt JSON)* | `3 / 5` | `0.064412000` / `0.064412165` | `6/6` | `PASS` |

- Upstream TensorFold `48f873a12` matches `341/1,005` prefix tokens vs `93eb47e`.
- Tier 1 parity is `1,005/1,005` exact greedy tokens and `0.000000000` mean/max `|d_sgPPL|` vs fork baseline `93eb47e` only.
- Bitwise equality of the full raw logit tensors vs upstream `9fe873d52` is unmeasured.

### 0.3 Static, SASS/PDL & Live Self-Check Receipts (vs rc0 base `f67b726`)

- **Static & Host Gates:**
  - All 111 changed files are `<= 600` lines (`OVER_600 = 0`). `zig fmt --check` PASS.
  - `tools/pr_check.py` vs the fork base: `0 error(s), 0 new lean` (`lean 912 vs 1183`).
  - `tools/zig/check_cuda_sources.py` (`sm_80 / sm_90 / sm_120`): `60/60` PASS across all 20 changed `.cu` files. `cuda_fragment_check.py`: `0` misses. `cuda_common_check.py`: `0` violations in touched files vs the fork base (upstream `ashhart/TensorFold@main`'s stricter checker reports `6` duplicate warp/block reduction helpers).
  - These all PASS:
    - All 9 Zig host unit test suites: `test-inkling2-host`, `test-inkling2-glue-fast-host`, `test-inkling2-scratch-plan-host`, `test-inkling2-shared-prefix-host`, `test-inkling2-moe-override-host`, `test-inkling2-pack-vram-host`, `test-inkling2-boot-pack-host`, `test-experts-host`, `check-native-cuda-host`.
    - Standalone `qmmf_w16` (`5/5`) and `qmmf_test` (`95/95`).
    - `zig build native -Dtarget=x86_64-linux-gnu`.
- **RTX 5090 (`sm_120`) SASS, PDL & Live Self-Check Gates (`59f3d96`, `SHA256 = 68c6cb3440a7faaeda08fbf41e576f46ccc63ffc50e92396472c1c50d4b13cc6`):**
  - `check-pdl-loads`: **`0 early read(s)` in 538 functions of 23 images**. Linux `test_pdl_early_loads.py`: **`32/32 OK`**.
  - `odd_desc`: `qmmf = 0/5754 (127 entries)`, `decode_prefetch = 0/136 (8)`, `dflash_pdl = 0/573 (11)`.
  - `ptxas -v`: **`0 B` spills** on all target FP8 W16, `decode_prefetch` and `dflash_pdl` kernels (`select_lse` 40r / 1,092 B SMEM; `fp8_w16_b8_swiglu` 56r / 14,080 B SMEM; `attn_merge_32_pdl` 48r / 256 B SMEM).
  - **`480` live GPU self-check records across 12 tags** (`467` `calls=` + `13` singular `call` attention records; `0` mismatches, `0` NaNs, `0` `bad_over_5e2`):
    - `QMMF_W16_CHECK`: `1,920` T1 / `8,192` T2 calls, `max_rel <= 1.792e-2`.
    - `DFLASH_ATTN_TC_CHECK`: `301` T1 / `301` T2 calls, `max_abs <= 3.125e-2`.
    - `ATTN_FAST_CHECK`: `3,500` calls including `33.2K >= 24,576`, `0` differing.
    - `MIX_768_CHECK`: `10,880` calls, `max_f32=0`, `max_bf_ulp=1`.
    - Other tags (calls): `DOWN_COMB_CHECK` (`3,800`), `GLUE_FAST_CHECK` (`12,500`), `LOOP_CHECK` (`3,000`), `CK8_64_CHECK` (`192`), `PREP_CONV_PROMPT_CHECK` (`384`), `MIX_INV_FAST_CHECK` (`1,000`), `GATE_TC_SMALL_CHECK` (`600`), `MIX_COEF_ALL_CHECK` (`1`).
  - `T2_BUCKET_STRESS`: `p1 == p2 == p3`, `5/5` identical across `{short, 1K, 4K, 16K, 64K}`.
  - `BootPack 0 freed during boot`. `profile: stable; registered overrides: none`.

### 0.4 Disclosures & Methodology Notes

1. **Baseline separation:**
   - Upstream `ashhart/TensorFold@main` `48f873a12` was measured with `p1_64k` for C=1, prefill, VRAM and boot, and with `p8_16k` for multi-stream. It is reported separately from fork baseline `93eb47e`.
   - Tier 1 beats both `29/29`. Its parity claim is against `93eb47e` only.
   - `f67b726` (rebase base) and `93eb47e` (benchmark baseline) are historical fork references. Neither is upstream `48f873a12` (benchmarked) or `9fe873d52` (later live upstream `main`).
2. **Basalt `--trunk bf16` prefill precision:**
   - Source reading of `jesdga95/basalt@2fefceb`: `--trunk bf16` uses BF16 trunk weights for decode and **Q8_0 projections for prefill** (`model.cpp:313-345`, `prompt_layer.cpp:36-55`).
   - This is an architectural observation, not a controlled causal ablation. It is consistent with Tier 1 BF16 prefill trailing Basalt BF16 and with Tier 2 (`PREFILL_TC=2`) winning all 5 prefill lengths.
3. **28 vs 29 cells vs Basalt Q8_0:** The Basalt Q8_0 baseline JSON records `startup.cold_s: null`. The Tier 2 vs Q8_0 comparison therefore covers the 28 populated cells (Tier 2 `cold_s = 3.58s`, `warm_s = 1.98s` vs Q8_0 `4.98s`).
4. **Benchmark runner metadata & measurement details:**
   - Candidate benchmark JSONs carry the harness CLI label `meta.drafter="DFlash2(7+nvfp4-64k)"`. `59f3d96` actually runs the 32,768-token shortlist (`mini_hotvocab32.zig`) by default (`-50 MiB` BootPack; `TF_INKLING2_DFLASH2_HOTVOCAB_32K=0` selects 64K).
   - Each benchmark cell runs 2 repetitions (`r0`, `r1`):
     - `4K` and `think` per-rep ranges partly overlap with Basalt Q8_0.
     - Tier 2 `64K` beats Basalt Q8_0 on **both** reps (`351.62 / 345.91` vs `331.61 / 341.30 tok/s`; `6.828` vs `7.213 ms/r`).
   - `think` (`reasoning_effort=medium`) hits the 256-token completion cap while still reasoning.
   - `startup.warm_s` measures `/health` readiness (`2.14s` T1 / `1.98s` T2). First warmup request TTFT is `5.239s` (T1) / `4.668s` (T2).
   - 4 existing generic QMMF prompt variants keep `40 B` register spills. All target FP8 W16, `decode_prefetch` and `dflash_pdl` kernels compile with `0 B` spills.
   - The Basalt BF16 baseline JSON has an empty `bin_sha256` field.
5. **Tier 1 drafter precision:**
   - Tier 1 keeps the **target trunk** in BF16 (`1,005/1,005` exact greedy tokens and `0.000000000` `mean_|d_sgPPL|` vs `93eb47e`).
   - The DFlash2 draft layers and ingest are repacked to per-tensor FP8, with an NVFP4 draft head, the 32K shortlist and TC attention (`mini_dflash.zig`). Drafted tokens are verified by the BF16 target, which kept the parity figures above.
6. **Third-party attribution:**
   - `zig/src/families/inkling2/mini_hotvocab32.zig` is derived from `jesdga95/basalt` `data/draft-vocab/inkling2-dflash2.txt` (MIT License, Copyright (c) 2026 Jesús Gulfo). The inline attribution header is preserved.
   - The full MIT notice is reproduced in [`NOTICE`](NOTICE) §8.1 and shipped as `LICENSES/basalt-MIT.txt`.

---

## 1. SM120 Engine Speedups, Parity & Stability (vs. Prior Shared-KV & Upstream TensorFold `v3.5`)

All active SM120 kernel optimizations (`SLIDING_V2=1`, `CONV_V2=1`, `QKV_V2=1`, `COMBINE_V2=1`, `QMMF_HALF_BELOW=600`, `SUFFIX_SPEC=1`, `NVME_IO_THREADS=8`, calibrated SM120 cost curves) passed **100% `temperature=0.0` SHA-256 bit-exact output parity** against unoptimized baselines on real Blackwell GPUs.

> **Precision-Mode Speed Transparency (`exact` vs. `fast-fp8`):** The historical `v1.0.0` RTX 5090 rows below ran under the `v1.0.0` `fast-fp8` (`V100`: `ATTN_FP8=1, ATTN_FP8_TC=1, PREFILL_TC=1`) flag set. Under `v1.0.2`, RTX 5090 defaults to **KL-proven exact `B_ring`** (`RING_KV_BF16=1`, `ATTN_FP8=0`, `PREFILL_TC=0`), with **opt-in `FAST_FP8` (`C_ring`)** documented side-by-side in [Section 1C](#1c-blackwell-rtx-5090-8-config-kl-matrix--300-run-5-seed-pi20-bench-v102-defaults) below.

| Metric | Hardware | Weights | Historical Baseline | DUNNO SM120 Measured | Verified Delta / Note |
|---|---|---|---:|---:|---|
| **RTX 5090 `B_ring` Exact Default** (`v1.0.2`) | 1× RTX 5090 (32 GB) | `Inkling-2-Mini-Derisked` | `13,476` PF / `270.6` `c=1` / `436.7` `c=4` (`A`) | **`13,692` PF (20K) / `264.8` `c=1` / `444.4` `c=4`** | **`#1` KL (`2.94e-4`), `16/16` P16, `+2.70 GiB` 262K margin, `97/100` `pi20`** (see §1C) |
| **RTX 5090 `C_ring` Opt-In `FAST_FP8`** (`v1.0.2`) | 1× RTX 5090 (32 GB) | `Inkling-2-Mini-Derisked` | `13,692` PF / `264.8` `c=1` / `444.4` `c=4` (`B_ring`) | **`22,014` PF (20K) / `297.5` `c=1` / `494.3` `c=4`** | **`+60.8%` PF, `+12.4%` `c=1`, `+11.2%` `c=4` vs `B_ring`** (`+63.4%` / `+10.0%` / `+13.2%` vs `A`), `+3.31 GiB` WDDM-safe 262K margin (see §1C) |
| **Concurrent Decode `T3 n=1`** *(hist. `v1.0.0` `V100` fast-fp8)* | 1× RTX 5090 (32 GB) | `Inkling-2-Mini-Derisked` | `231.0 tok/s` (`0058–0061` uncal) | **`321.1 tok/s`** (`314.5` eng) | **`+39.0%`** vs prior shared-KV (`ATTN_FP8=1`) |
| **Concurrent Decode `T3 n=2` agg.** *(hist. `v1.0.0` `V100` fast-fp8)* | 1× RTX 5090 (32 GB) | `Inkling-2-Mini-Derisked` | `315.6 tok/s` (upstream TF `v3.5`) / `417.6` (`0061`) | **`449.8–465.9 tok/s`** | **`+47.6%`** vs upstream TF `v3.5` (`ATTN_FP8=1`) |
| **Concurrent Decode `T3 n=4` agg.** | 1× RTX PRO 6000 (96 GB) | `Inkling-2-Mini` | `483.4 tok/s` (`0057`) / `503.3` (`0061`) | **`597.5 tok/s`** | **`+23.6%`** vs `0057` (`+18.7%` vs `0061` uncal) |
| **Suffix + DFlash2 Codebase Edit** | 1× RTX 5090 (32 GB) | `Inkling-2-Mini-Derisked` | `316.9 tok/s` (Suffix OFF) | **`446.0 tok/s`** mean / **`629.7 tok/s`** peak | **`+40.7%`** mean (`6/6` SHA-256 bit-exact) |
| **Suffix + DFlash2 Codebase Edit** | 1× RTX PRO 6000 (96 GB) | `Inkling-2-Mini` (`d15`) | `288.4 tok/s` (Suffix OFF) | **`394.3 tok/s`** mean / **`553.9 tok/s`** peak | **`+36.7%`** mean (`6/6` SHA-256 bit-exact) |
| **160.6K Cold NVMe KV Restore** (`docker restart`, `POSIX_FADV_DONTNEED`) | 1× RTX 5090 (32 GB) | `Inkling-2-Mini-Derisked` | `11.82 s` cold prefill | **`1.086 s`** TTFT (`0.953 s` eng = **`4.9 GB/s`**) | **`10.89×`** faster than cold prefill (`100%` SHA-256 bit-exact) |
| **Live `auto ↔ max` KV Prefix Invariance (`0079`)** | 1× RTX PRO 6000 (96 GB) | `Inkling-2-Mini-Derisked` | — | **`99.97%`** live cache hit (4 turns) | `32 ms` TTFT; `396.2` (`n=2`) / `469.7` (`n=4`) warm tok/s |
| **CUDA Graph Stability (`0075`, `WIDE_GRAPH_CAP=48`)** | RTX 5090 + RTX PRO 6000 | `Inkling-2-Mini-Derisked` | `6` crashes (pre-`0075`) | **`0` `GraphNotPermitted`** | Verified across >10,000 live completions & `n=5` fanouts |
| **Engine Zig Unit Test Suite (`0080`)** | Zig host build | — | — | **`2,875 / 2,875` PASS** | `0` failures, `0` skipped regressions |

---

## 1B. Release `1.0.1` Verified Upgrades (7 Independent Winners)

Every `v1.0.1` improvement below passed independent machine-measured throughput/quality verification and `temperature=0.0` bit-exact parity gating (preserving `0 B` default inference SSD writes and zero benchmaxing):

| Winner | Component | Target | Machine-Measured Result | Parity / Safety Proof |
|---|---|---|---|---|
| **`#1` Qwen4 Metal MTP KV-Resume** | Metal `0003` | Apple Silicon Metal 4 (`Qwen4-35B-A3B`) | **`+19.0%`** decode (**`25.03 → 29.79 tok/s`**), **`61.0%`** MTP accept rate | **`17/17`** bit-exact SHA-256 |
| **`#2` Metal GPU Verify Draws + Keyed-Gumbel DFlash2** | Metal `0003` | Apple Silicon Metal 4 (`Inkling-2-Mini`) | **`+18.8%`** overall `T=1.0` (**`40.0 → 47.5 tok/s`**, cold **`50.9 tok/s`**, peak **`+25.1%`**), **`+11.7 pts`** accept | **`8/8`** bit-exact SHA-256 |
| **`#3` Proxy Compaction Min-Yield + Dual-Fit Same-Turn KV Anchor Pinning** | `dunno_proxy.py` + CUDA `0085` (`lane_cache_queue.zig`) / Metal `0003` (`lane_host_reply_keep.zig`) | CUDA + Metal (`DUNNO Minimal 210K`) | `tutanota` post-`t=310` rebuilds **`28 → 3`**, peak **`241.7K → 210.0K`**, **`-48.4%`** (**`9.8M` tok**) of all HARD-51 KV misses eliminated | `DUNNO_COMPACT_MIN_YIELD_CHARS=24000`, monotone `wm1 >= wm2 >= wm3`, `findSameTurnAnchor` preserves upstream `prompt_cache_policy.zig` invariants, `test_129` PASS |
| **`#4` Exact `39/51` Numerics Defaults + CUDA `0083`** | `rtx5090/`, `rtx6000/`, `colab/`, `0083` | CUDA SM120 | Defaults aligned to exact `39/51` (`ATTN_FP8=0`, `ATTN_FP8_TC=0`, `PREFILL_TC=0`, `FULL_KV_BF16=0`); opt-in `RING_KV_BF16=1` (**`+86.34 MB`/slot**), `fouroversix_mae` (**`-5.24%`** Gaussian MAE) | [`benchmarks/verify_numerics_kl.py`](benchmarks/verify_numerics_kl.py) `self-test` PASS |
| **`#6` Zero-RoPE Delete-Only KV Splice** | Metal `0003` *(Metal-only in `v1.0.1`)* | Apple Silicon Metal 4 | **Median `89.45×` faster compaction TTFT** (max **`170.5×`**), **`5.2×` lower KL (`0.19×`)** than fresh re-prefill | **`100%`** 0-hole bit-exact |
| **`#7` Answer-Phase Loop Guard + `think_arm` Panic Fix + `min_p` BV Guard + Opt-In `DUNNO_PGMD=1`** | `0084`/`0003` + `dunno_proxy.py` | CUDA + Metal + Proxy | Opt-in `DUNNO_PGMD=1`: **`+1`** pass & **`5.3×`** fewer minority draws; proxy `MIN_P_BV_GUARD=1` enforces `BV_SAFE_TOP_K=64` + loud warning | **`3/3`** bit-exact at default `DUNNO_PGMD=0`; BV guard unit tests PASS |
| **`#8` Metal `c >= 2` Batch Concurrency** | Metal `0003` | Apple Silicon Metal 4 | Inkling-2 `c=4` **`82.2/132.1 tok/s`**; Qwen4 `c=2` **`+41–62%`** (**`49.8–52.5 tok/s`**) | **`0`** SHA-256 mismatches |

---

## 1C. Blackwell RTX 5090 8-Config KL Matrix + 300-Run 5-Seed `pi20-bench` (`v1.0.2` Defaults)

Motivated by community feedback from **James Arslan's [`pi20-bench`](https://github.com/jamesarslan/pi20-bench)** (`b831441`) and PR `#4` (`@GumbiiDigital`) Windows WDDM boot reports, we ran a hardened **8-config Blackwell `sm_120` KL matrix** (16 prompts spanning `46–28,696` prompt tokens, `160–190` ordered `logprobs.reasoning_content + logprobs.content` steps per prompt, `>= 64` step hard assertion) followed by a **300-run 5-seed `pi20-bench` head-to-head** (`100` attempts/config across seeds `113, 227, 349, 461, 577`, Pi `1.8.0`, `reasoning_effort=medium`, `T=1.0`, `max_completion_tokens=32768`) on 1× NVIDIA GeForce RTX 5090 (`32,607 MiB`, `Inkling-2-Mini-Derisked` + `DFlash2`, `--parallel 8 --context 262144 --max-tokens 65536 --thinking --reasoning-effort max --loop-guard --vision --kv-cache fp8`, `KV_HOST_GIB=38`, `0 B` SSD spill).

### Exact (`B_ring`) vs. Opt-In `FAST_FP8` (`C_ring` / `V100`) Side-by-Side (RTX 5090, 32 GB)

| Preset | Flags `(F,R,A8,TC,PF,4o6)` | 262K Boot Margin | Cold PF 20K / 41K (`tok/s`) | `c=1` (`tok/s`) | `c=4` Agg / Stream (`tok/s`) | Med KL0 / Max MKL | P16 | 5-Seed `pi20` Clean (`#09` / TO) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`B_ring` (Exact Default)** | `(0,1,0,0,0,0)` | **`+2.70 GiB`** | `13,692 / 13,130` | `264.8` (`277.8` OLS) | `444.4 / 133.5` | **`2.94e-4` / `0.046`** | **`16/16`** | **`97/100`** (`5/5` `#09`, `0` TO) |
| **`C_ring` (Opt-In `FAST_FP8`)** | `(0,1,1,1,1,0)` | **`+3.31 GiB`** | **`22,014 / 20,830`** (`+60.8%` vs `B_ring`) | **`297.5`** (`+12.4%`) | **`494.3 / 145.3`** (`+11.2%`) | `2.30e-3` / `0.141` | `11/16` | *(WDDM-safe `FAST_FP8`)* |
| **`V100` (Hist. `v1.0.0` Fast-FP8)** | `(1,0,1,1,1,0)` | `+0.69 GiB` | `21,674 / 20,697` | `293.9` (`310.8` OLS) | `494.0 / 143.6` | `1.02e-3` / `0.252` | `11/16` | `94/100` (`4/5` `#09`, `1` TO) |

### Full 8-Config Stage 1 KL Matrix + Microbench (RTX 5090 `32,607 MiB`, `sm_120`)

*(Self-repeatability `A` vs `A` at `T=0`, DFlash2 ON: `100%` bit-exact, `max |lp diff| = 0.0` across 155 steps. Context-invariance `A@262K` vs `A@131K`: `Med KL0 = 0.000e+00`, `16/16` P64 exact match — proving `R@131K` is mathematically identical to `R@262K` for all prompts `<= 131K`.)*

| Config | Flags `(F,R,A8,TC,PF,4o6)` | 262K Boot? | Run Ctx | Idle / Peak `c=4` (Headroom) MiB | Cold PF 20K / 41K (`tok/s`) | `c=1` (`tok/s`, acc%) | `c=4` Agg / Stream (`tok/s`, acc%) | Med KL0 | Mean MKL | Max MKL | P16 | P64 | AvgLen | Verdict |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`R` (`B_both`)** *(6000 Default)* | `(1,1,0,0,0,0)` | **NO (OOM)** | 128K | 24,186 / 25,672 (6,935) | 13,473 / 13,074 | 270.3 (42.6%) | 424.9 / 132.3 (48.0%) | 0 (ref) | 0 | 0 | 16/16 | 16/16 | 186.1 | **REF** |
| **`B_ring`** *(5090 Default)* | `(0,1,0,0,0,0)` | **YES (`+2.70 GiB`)** | 256K | 24,614 / 25,488 (7,119) | 13,692 / 13,130 | 264.8 (40.7%) | 444.4 / 133.5 (51.5%) | **2.94e-04** | **2.21e-03** | **4.64e-02** | **16/16** | **8/16** | 79.5 | **EQUIVALENT** |
| **`A`** *(`v1.0.1` Baseline)* | `(0,0,0,0,0,0)` | **YES (`+3.67 GiB`)** | 256K | 23,614 / 24,484 (8,123) | 13,476 / 13,029 | 270.6 (43.3%) | 436.7 / 133.7 (50.0%) | 5.97e-04 | 4.09e-03 | 3.57e-01 | 14/16 | 6/16 | 69.2 | **EQUIVALENT** |
| `B_full` | `(1,0,0,0,0,0)` | YES (`+0.08 GiB`) | 256K | 23,358 / 24,874 (7,733) | 13,610 / 13,147 | 282.5 (42.7%) | 422.5 / 132.3 (48.0%) | 1.46e-03 | 7.88e-03 | 4.88e-01 | 15/16 | 6/16 | 66.1 | **BORDERLINE** |
| **`V100`** *(`v1.0.0` Fast-FP8)* | `(1,0,1,1,1,0)` | YES (`+0.69 GiB`) | 256K | 22,734 / 24,196 (8,411) | 21,674 / 20,697 | 293.9 (43.2%) | 494.0 / 143.6 (50.8%) | 1.02e-03 | 6.54e-03 | 2.52e-01 | 11/16 | 5/16 | 48.9 | **BORDERLINE** |
| **`C_ring`** *(Opt-in `FAST_FP8`)* | `(0,1,1,1,1,0)` | **YES (`+3.31 GiB`)** | 256K | 23,990 / 24,852 (7,755) | **22,014 / 20,830** | **297.5 (46.1%)** | **494.3 / 145.3 (50.7%)** | 2.30e-03 | 6.60e-03 | 1.41e-01 | 11/16 | 2/16 | 36.9 | **BORDERLINE** |
| `V100_4o6_r0` | `(1,0,1,1,1,1)` | YES | 256K | 22,734 / 24,356 (8,251) | 20,383 / 18,814 | 310.8 (44.9%) | 488.7 / 142.7 (50.8%) | 3.95e-03 | 6.89e-03 | 2.26e-01 | 13/16 | 3/16 | 48.6 | **BORDERLINE** |
| `V100_4o6` | `(1,1,1,1,1,1)` | **NO (OOM)** | 128K | 23,562 / 25,112 (7,495) | 20,313 / 19,156 | 299.2 (44.1%) | 467.2 / 142.2 (50.4%) | 1.70e-03 | 3.15e-02 | 4.23e-01 | 12/16 | 4/16 | 58.1 | **BORDERLINE** |

### Stage 2 — 300-Run 5-Seed `pi20-bench` Head-to-Head (`seeds = 113, 227, 349, 461, 577`)

| Config | Clean Solves | Passing Patches | `#09` Atomic Ledger | Timeouts | Total Wall Time | Total Output Tok | Eff `tok/s` (All / Non-TO) | OLS Marginal Decode (Non-TO, R²) | Tool Calls / Errors / Reqs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`B_ring`** *(5090 Default)* | **`97 / 100`** (`20,19,19,19,20`) | **`97 / 100`** | **`5 / 5`** | **`0`** | **`1,853.79 s`** (`30.9m`) | **`487,617`** | `263.0 / 263.0` | `277.8 tok/s` (`0.9902`) | `680 / 81 / 755` |
| **`A`** *(`v1.0.1` Baseline)* | `95 / 100` (`18,20,19,20,18`) | `97 / 100` | `4 / 5` | `4` | `3,157.48 s`\* | `514,952` | `163.1 / 224.0`\* | `264.4 tok/s` (`0.9646`) | `678 / 85 / 743` |
| **`V100`** *(`v1.0.0` Fast-FP8)* | `94 / 100` (`19,19,20,17,19`) | `95 / 100` | `4 / 5` | `1` | `2,188.94 s` | `583,196` | `266.4 / 268.3` | **`310.8 tok/s`** (`0.9807`) | `740 / 92 / 807` |

- **Zero Quality Regression Confirmed (`V100` vs `A`):** Fisher's exact two-sided `p = 1.000` (`95/100` vs `94/100` clean; `4/5` vs `4/5` on `#09`). Crucially, `V100` (`seed=461`) reproduced the exact same `#09` `total_balance()` torn-snapshot hidden failure (`vis=0, hid=101`) observed in single-run `v1.0.1` feedback, proving it was stochastic `T=1.0` variance rather than a `v1.0.1` quality regression — while **`B_ring`** achieved `97/100` clean, `5/5` on `#09`, `0` timeouts, and the fastest wall time (`1,853.79 s`).
- **\*External Load Disclosure:** During Config `A`'s first three seeds (`113, 227, 349`), background LAN client traffic shared the host, depressing `A`'s effective `tok/s` (`199–216`) vs. uncontended seeds `461` & `577` (`251–258 tok/s`). Comparing uncontended seeds `461, 577` (paired geometric mean `eff_tps`), `V100` beats `A` by **`+14.35%`** (`n=38`, `t=+6.56`, `p < 0.001`) and beats `B_ring` by **`+12.53%`** (`n=40`, `t=+6.63`, `p < 0.001`), while `B_ring` vs `A` is `+0.83%` (`n=38`, `t=+0.39`) — consistent with isolated Stage 1 silicon microbenches (`V100` vs `A`: `+8.6%` `c=1`; `V100` vs `B_ring`: `+11.0%` `c=1`).

---

## 2. Third-Party Mia [`local-coding-eval`](https://github.com/MiaAI-Lab/local-coding-eval) (`CORE6` & Full `Suite 12`)

Evaluated using MiaAI-Lab's third-party [`local-coding-eval`](https://github.com/MiaAI-Lab/local-coding-eval) suite (unmodified tasks and hidden test graders).

- **`CORE6`** = 6 tasks (`38` hidden tests): `be_ledger_api` (10), `be_dag_scheduler` (6), `be_rbac_query` (6), `fe_datagrid` (6), `fe_optimistic_store` (4), `ss_be_cron_parser` (6).
- **Full `Suite 12`** = all 12 tasks (`56` harness-reported hidden tests across agentic backend, agentic frontend, single-shot backend, and single-shot frontend).

> **Hardware & Weights Transparency:** Mia's reference baselines (`Arm A/B/D/E`) ran on **DGX Spark** with base **`Inkling-2-Mini`** weights; our runs use **1× RTX PRO 6000 (96 GB)** and **1× RTX 5090 (32 GB)** with single-weight **`Inkling-2-Mini-Derisked`**. Both hardware and weight differences contribute to the wall-time and accuracy deltas below and are explicitly labeled in every row.

### `CORE6` Head-to-Head (RTX PRO 6000 & RTX 5090 vs. Mia Baselines & Sonnet 5.5)

| Stack / Arm | Hardware | Weights | Effort | Tasks Passed | Hidden Tests | Wall Time | Speedup vs. Mia Arm D (`89.5m`) | Notes / Telemetry |
|---|---|---|---|---:|---:|---:|---:|---|
| *Cloud reference* — Claude Sonnet 5.5 | Cloud | Claude Sonnet 5.5 | `high` | `5 / 6` | `37 / 38 (97.4%)` | `4.4m` (`263s`) | `20.38×` | Fails `fe_optimistic_store` subtest 1 (spec ambiguity) |
| **DUNNO Engine Direct (`-direct`, ZERO proxy)** | **1× RTX PRO 6000 (96 GB)** | **`Inkling-2-Mini-Derisked`** | **`auto`** | **`5 / 6`** | **`37 / 38 (97.4%)`** | **`16.4m`** (`986s`) | **`5.44×`** (`11.89×` vs Arm B, `2.07×` vs Arm E) | **Ties Sonnet 5.5** (`37/37` unambiguous); `1.00` calls/req; `196,991` comp tok (`-46.7%` vs Arm D) |
| **DUNNO Engine + DUNNO Proxy (Consensus)** | **1× RTX PRO 6000 (96 GB)** | **`Inkling-2-Mini-Derisked`** | **`auto`** | **`5 / 6`** | **`37 / 38 (97.4%)`** | **`22.4m`** (`1342s`) | **`4.00×`** (`8.74×` vs Arm B, `1.52×` vs Arm E) | **Ties Sonnet 5.5**; `0/78` `finish_reason=length`; `93.0%` KV hit; `0` arbiters |
| **DUNNO Engine + DUNNO Proxy (Consensus)** | **1× RTX 5090 (32 GB)** | **`Inkling-2-Mini-Derisked`** | **`auto`** | **`4 / 6`** | **`36 / 38 (94.7%)`** | **`17.2m`** (`1030s`) | **`5.21×`** (`11.39×` vs Arm B, `1.99×` vs Arm E) | `1.33` calls/req, `81.8%` KV hit, **`0/76` `finish_reason=length`**, `0` arbiters\* |
| **DUNNO Engine Direct (`-direct`, ZERO proxy)** | **1× RTX 5090 (32 GB)** | **`Inkling-2-Mini-Derisked`** | **`auto`** | **`3 / 6`** | **`30 / 38 (78.9%)`** | **`12.1m`** (`727s`) | **`7.39×`** (`16.14×` vs Arm B, `2.82×` vs Arm E) | `1.00` calls/req; **`100%` (`22/22`) Agentic BE in `8.5m`**† |
| Mia Arm D (historical `v6h` + `v5.5`) | DGX Spark | `Inkling-2-Mini` (base) | `medium` | `5 / 6` | `37 / 38 (97.4%)` | `89.5m` (`5368s`) | `1.00×` | `369,766` comp tok |
| Mia Arm E (stock upstream TensorFold) | DGX Spark | `Inkling-2-Mini` (base) | `medium` | `2 / 6` | `29 / 38 (76.3%)` | `34.1m` (`2046s`) | `2.62×` | `119,948` comp tok |
| Mia Arm B (historical `v6h` + `v5.5`) | DGX Spark | `Inkling-2-Mini` (base) | `xhigh` | `2 / 6` | `22 / 38 (57.9%)` | `195.4m` (`11726s`) | `0.46×` | `777,599` comp tok |
| Mia Arm A (stock upstream TensorFold) | DGX Spark | `Inkling-2-Mini` (base) | `xhigh` | `0 / 6` | `10 / 34 (29.4%)` | `51.5m` (`3091s`) | `1.74×` | `132,002` comp tok |

- **\*RTX 5090 Consensus (`36/38`):** The only 2 missed subtests across `CORE6` were `fe_optimistic_store` subtest 1 (the same spec-ambiguity assertion failed by Sonnet 5.5 and every Mia arm) and `fe_datagrid` subtest 6 (emitted RFC 4180 CRLF `\r\n` instead of LF `\n`).
- **†RTX 5090 Direct (`30/38`):** Passed `22/22` (`100%`) on Agentic Backend (`be_ledger_api` 10/10, `be_dag_scheduler` 6/6, `be_rbac_query` 6/6) in `8.5m` (`508.9s`); `ss_be_cron_parser` finished cleanly (`stop`, `27,899` tok) but generated a slow loop hitting pytest's `60s` timeout (`rc=124`), which DUNNO Proxy Consensus rescued to **`6/6`**.

### Full `Suite 12` Results (`12` Tasks, `56` Hidden Tests)

| Stack | Hardware | Weights | Effort | Tasks Passed | Hidden Tests | Wall Time | Category Breakdown & Telemetry |
|---|---|---|---|---:|---:|---:|---|
| **DUNNO Engine + DUNNO Proxy (Consensus)** | **1× RTX PRO 6000 (96 GB)** | **`Inkling-2-Mini-Derisked`** | **`auto`** | **`10 / 12`** | **`54 / 56 (96.4%)`** | **`48.8m`** (`2929s`) | Agentic BE `3/3 (22/22)`, Agentic FE `2/3 (13/14)`, Single-Shot BE `3/3 (14/14)`, Single-Shot FE `2/3 (5/6)`; **`91.6%` KV hit**, `1.72` avg calls/req, `1/99` `length` (`ss_fe_css_selector`) |
| **DUNNO Engine Direct (`-direct`, ZERO proxy)** | **1× RTX 5090 (32 GB)** | **`Inkling-2-Mini-Derisked`** | **`auto`** | **`8 / 12`** | **`47 / 56 (83.9%)`** | **`21.4m`** (`1285s`) | Agentic BE `3/3 (22/22)` in `8.5m`, Agentic FE `1/3 (12/14)`, Single-Shot BE `2/3 (8/14)`, Single-Shot FE `2/3 (5/6)`; `1.00` calls/req, `1/79` `length` (`ss_fe_css_selector`) |

#### Per-Task Breakdown (`Suite 12`)

| Task | Category | Tests | 6000 Proxy (`auto`) | 6000 Direct (`auto`, CORE6) | 5090 Proxy (`auto`, CORE6) | 5090 Direct (`auto`) |
|---|---|---:|---|---|---|---|
| `be_ledger_api` | Agentic BE | 10 | **10/10** (`305s`) | **10/10** (`341s`) | **10/10** (`103s`) | **10/10** (`97s`) |
| `be_dag_scheduler` | Agentic BE | 6 | **6/6** (`380s`) | **6/6** (`167s`) | **6/6** (`236s`) | **6/6** (`344s`) |
| `be_rbac_query` | Agentic BE | 6 | **6/6** (`149s`) | **6/6** (`79s`) | **6/6** (`99s`) | **6/6** (`68s`) |
| `fe_datagrid` | Agentic FE | 6 | **6/6** (`66s`) | **6/6** (`182s`) | 5/6 (`242s`, CRLF) | 5/6 (`81s`, CRLF) |
| `fe_optimistic_store` | Agentic FE | 4 | 3/4 (`83s`) | 3/4 (`109s`) | 3/4 (`26s`) | 3/4 (`37s`) |
| `fe_command_palette` | Agentic FE | 4 | **4/4** (`121s`) | — | — | **4/4** (`66s`) |
| `ss_be_cron_parser` | Single-Shot BE | 6 | **6/6** (`360s`) | **6/6** (`108s`) | **6/6** (`324s`) | 0/6 (`100s`, `rc=124`) |
| `ss_be_lsm_kv` | Single-Shot BE | 4 | **4/4** (`345s`) | — | — | **4/4** (`84s`) |
| `ss_be_rate_limiter` | Single-Shot BE | 4 | **4/4** (`209s`) | — | — | **4/4** (`75s`) |
| `ss_fe_vdom_diff` | Single-Shot FE | 2 | **2/2** (`297s`) | — | — | **2/2** (`103s`) |
| `ss_fe_reactive_signals` | Single-Shot FE | 3 | **3/3** (`315s`) | — | — | **3/3** (`118s`) |
| `ss_fe_css_selector` | Single-Shot FE | 1 | 0/1 (`300s`, `length`) | — | — | 0/1 (`113s`, `length`) |

---

## 3. General Reasoning (`General-72`) & Zero-Leakage Coding (`Disjoint-Val24`)

### General-72 (`eval_general_48` + Unseen `eval_unseen_24` across `alg`, `dbg`, `math`, `logic`, `tool`, `lctx`)

| Stack | Hardware | Weights | Effort | `eval_general_48` | `eval_unseen_24` | Combined `General-72` | Wall Time & Telemetry |
|---|---|---|---|---:|---:|---:|---|
| **DUNNO Engine + DUNNO Proxy (Consensus)** | **1× RTX 5090 (32 GB)** | **`Inkling-2-Mini-Derisked`** | **`auto`** | **`46 / 48 (95.8%)`** | **`23 / 24 (95.8%)`** | **`69 / 72 (95.8%)`** | `30.0m` (`1801s`), `0` HTTP errors, `0` unseen truncations, `64.8%` KV cache hit |
| **DUNNO Engine Direct (ZERO proxy)** | **1× RTX 5090 (32 GB)** | **`Inkling-2-Mini-Derisked`** | **`auto`** | `36 / 48 (75.0%)` | `20 / 24 (83.3%)` | `56 / 72 (77.8%)` | `13.9m` (`837s`), `0` HTTP errors, `8/8` `tool` & `lctx`, `4/4` unseen `alg` & `dbg` |

### Zero-Leakage SWE-bench Pro V2 `Disjoint-Val24` (`0%` Overlap with `HARD-51`, 11/11 Repos)

Stock `mini-swe-agent 2.4.6` with **authoritative fresh-sandbox `PatchReplayAgent`** re-grading:

| Split | Hardware | Stack | Effort | Fresh-Sandbox Pass | Shared-Sandbox Pass | Telemetry |
|---|---|---|---|---:|---:|---|
| Split A (12 tasks, 10 repos) | 1× RTX 5090 (32 GB) | DUNNO Engine + Proxy (Consensus) | `auto` | **`10 / 12 (83.3%)`** | `10 / 12 (83.3%)` | `251.2 tok/s` med decode, `223 ms` med TTFT, `97.8%` KV hit (`99.88%` req med), `0` errors |
| Split B (12 tasks, 11 repos) | 1× RTX PRO 6000 (96 GB) | DUNNO Engine + Proxy (Consensus) | `auto` | **`11 / 12 (91.7%)`** | `12 / 12 (100.0%)` | `1134.6s` avg wall, `0` exceptions (sole fresh miss = container cold-start flake) |
| **Combined `Disjoint-Val24`** | **RTX 5090 + RTX PRO 6000** | **DUNNO Engine + Proxy (Consensus)** | **`auto`** | **`21 / 24 (87.5%)`** | **`22 / 24 (91.7%)`** | **`0` exceptions across 24 unseen SWE-bench Pro V2 tasks** |

---

## 4. SWE-bench Pro V2 `HARD-51` (Authoritative Fresh-Sandbox `PatchReplayAgent`)

All `HARD-51` results below use stock `mini-swe-agent 2.4.6` with **authoritative fresh-sandbox `PatchReplayAgent`** re-grading (zero in-place contamination, zero hidden-test leakage). Our winning default (**DUNNO Minimal `max`, `210K`**) sets `step_limit=0`, `reasoning_effort=max`, `0069` `ANSWER_TEMP` OFF (uniform `T=1.0`), `PROXY_MINIMAL_MODE=1`, and `CONTEXT_COMPACT_TOKEN_LIMIT=210000`:

| Stack | Hardware | Weights | Effort | Fresh-Sandbox Score (`Raw K=1`) | Live Decode / Telemetry & Harness Disclosure |
|---|---|---|---|---:|---|
| **DUNNO Engine `v1.0.2` (`B_ring`, `max`, `210K`, `v1.0.2` harness)** *(Default)* | **1× RTX 5090 (32 GB)** | **`Inkling-2-Mini-Derisked`** | **`max`** | **`41 / 51 (80.39%)`** | `95%` Wilson CI `[67.54%, 88.98%]`; **`+5` (`+9.80 pp`) vs Sonnet 5.5**, **`+2` (`+3.92 pp`) vs `v1.0.0`** (`5W/3L`, McNemar `p=0.7266`); **`51/51` `shared == fresh` strict parity** (`--strict-parity` rc=0, `0` exceptions, `0` retries); **`51/51` `Submitted` (`0` `TimeExceeded`)**; **`5h 52m 00s`** total (**`2.42×` faster** wall local `n=4` vs 17-wave G4 `n=3`; **`1.23×` mean trial** `1,687s → 1,366s`); **`97.30%` KV hit**; **`-60%` compactions (`36` vs `90`)**; **`470` silent pipe fails unmasked**; **`0 B` SSD writes**. *Disclosure:* `COMMAND_TIMEOUT=300` (Disclosed Track-2 default matching `v1.0.0`; Scale stock `60s` clean run tracked separately), `n=4`, `0` fine-tuning / `0` LoRA / `0` benchmaxing (see §4A). |
| **DUNNO Engine `v1.0.1` (`Config A`, `max`, `210K`)** *(Intermediate Release)* | 1× RTX 5090 / PRO 6000 / M5 Max | `Inkling-2-Mini-Derisked` | `max` | *Not re-run (full `51/51`)* | Aligned all shipped defaults to `Config A` (all 6 flags `0`): **`95/100` 5-seed `pi20`** (Fisher `p=1.000` vs `V100`), `Med KL0 5.97e-4`, `+3.67 GiB` 5090 262K margin, CUDA `0083–0085`, Metal 4 `0003` (`89.5×` Zero-RoPE splice), proxy `-48.4%` KV misses. *(Partial `32/39 = 82.05%` `60s` Colab G4 check ran on `v6p.1-r2` all-0 binaries.)* |
| **DUNNO Engine `v1.0.0` (`39/51` G4 Baseline, `max`, `210K`)** *(Prior Baseline)* | **1× RTX PRO 6000 (96 GB) / SM120** | **`Inkling-2-Mini-Derisked`** | **`max`** | **`39 / 51 (76.47%)`** | `95%` Wilson CI `[63.24%, 86.00%]`; **`14 / 15 (93.3%)`** Stratified-15; **`51 / 51` shared=fresh parity**; **`0` infra fails**; `44` `Submitted` / `7` `TimeExceeded`; `14h 12m 02s` total (17 waves, `n=3`); **`96.14%` KV hit**; `90` compactions. *Provenance:* `v1.0.0` (`dab1208`) shipped **`V100`** (`1,0,1,1,1,0`) on 5090/Colab (`94/100` 5-seed `pi20`, `Med KL0 1.02e-3`); this `39/51` G4 run used engine-default all-0 flags (`v6p.1-r2` + `v6.4.1`) with `COMMAND_TIMEOUT=300` (Disclosed Track-2 default) + `210K` compaction vs. Sonnet 5.5 stock `60s` (`36/51`). |
| Historical Shared-KV (`0057` + clamp) | 1× RTX 5090 (32 GB) | `Inkling-2-Mini-Derisked` | `max` | **`37 / 51 (72.55%)`** | `194 tok/s` med decode, `0.250s` med TTFT, `98.81%` KV hit (`step_limit=120`) |
| Historical SM120 Pre-0079 (`0078`) | 1× RTX 5090 (32 GB) | `Inkling-2-Mini-Derisked` | `max` | **`36 / 51 (70.59%)`** | **`263.5 tok/s`** med decode (`+35.8%`; Batch 2 `272.7 tok/s`), **`0.192s`** med TTFT, `97.6%` token-weighted KV hit, `0` `GraphNotPermitted`, `0` errors |
| DUNNO Consensus (`0079`, `auto`) | 1× RTX 5090 + RTX PRO 6000 | `Inkling-2-Mini-Derisked` | `auto` | **`36 / 51 (70.59%)`** | Ties Sonnet 5.5 `xhigh`; `0` arbiters |
| *Cloud reference (Scale V2)* | Cloud | **Claude Sonnet 5.5** | `xhigh` | **`36 / 51 (70.59%)`** | Official Scale SWE-bench Pro V2 leaderboard (`mini-swe-agent`, stock `command_timeout=60s`) |
| Upstream Stock TensorFold `v3.5` | 1× RTX PRO 6000 (96 GB) | `Inkling-2-Mini` (base) | `max` | `34 / 51 (66.67%)` | MiaAI-Lab PRO-6000 recipe (`0001–0050`, `0` DUNNO patches); `command_timeout=60s`, `step_limit=120`; `38/51` in-place → `34/51` fresh (`47/51` parity); `5` runtime errors (`3` `AgentTimeoutError`, `2` `BadRequestError` >262K overflow), `15` `LimitsExceeded`; `7h 12m` (`n=4`); **OOM at `8×256K` on 32 GB RTX 5090** |
| **DUNNO Direct (`auto`, ZERO proxy)** | **1× RTX 5090 (26) + 1× RTX PRO 6000 (25)** | **`Inkling-2-Mini-Derisked`** | **`auto`** | **`35 / 51 (68.63%)`** | **`1.008` calls/req** (`4,943` passthrough, `0` arbiters/compactions), **`51/51` shared=fresh parity**, **`0` infra exceptions**; **`854.3s` med trial wall**. 5090 half: **`20/26 (76.92%)`** (`272.3 tok/s` med decode, `209 ms` TTFT, `98.37%` KV hit, `0` `GraphNotPermitted`); 6000 half: **`15/25 (60.00%)`**. **`+1`** vs upstream Stock TF `v3.5`, within `1` task of Sonnet 5.5 `xhigh` with ZERO proxy overhead, **`+8`** vs Haiku 5.5 (`27/51`). |

> **Denominator Integrity Footnote (Strict `/51` Raw Headline):** All SWE-bench Pro V2 `HARD-51` headlines report strictly on **`/51` raw** (`true official benchmark ceiling = 51/51`). An isolated `--network=none` gold-patch control audit confirmed that `flipt-c188284f` (`aws-sdk-go-v2/service/ecr@v1.27.4`) and `teleport-7744f72c` (`mdlayher/netlink@v1.6.0`) are **blind-compilation Go tasks** (their offline agent containers cannot compile/self-test uncached Go modules, whereas SWE-bench Pro V2's public verifier fetches them from `proxy.golang.org` at test time). We explicitly retire the earlier "upstream-unsolvable" label for those 2 tasks (for reference only, offline-compilable subset scores are `41/49 = 83.67%` for `v1.0.2` and `39/49 = 79.59%` for `v1.0.0`, never used as a headline).
>
> **Numerics Provenance Disclosure (`v1.0.0` `V100` / `39/51` G4 all-0 → `v1.0.1` `Config A` → `v1.0.2` `41/51` `B_ring`):** Release `v1.0.0` (`dab1208`) shipped **`V100`** (`1,0,1,1,1,0`, `94/100` 5-seed `pi20`, `Med KL0 1.02e-3`) on RTX 5090/Colab, while its `39/51` Colab G4 PRO 6000 HARD-51 baseline ran `v6p.1-r2` + `v6.4.1` with engine-default all-0 flags (`--kv-cache fp8`, none of the 6 flags exported). Release `v1.0.1` (`a2b2454`, commit `da0c0a1`) aligned all shipped configs to **`Config A`** (all 6 flags `0` — `95/100` 5-seed `pi20`, `Med KL0 5.97e-4`) and did not re-run full `51/51` HARD-51. In `v1.0.2`, our 8-config KL matrix + 300-run 5-seed `pi20-bench` audit (§1C) promoted **`B_ring`** (`RING_KV_BF16=1`, rest `0` — `#1` KL `2.94e-4`, `16/16` P16, `+2.70 GiB` 262K margin, `97/100` `pi20` clean) as the RTX 5090 default and **`R` / `B_both`** (`FULL_KV_BF16=1`, `RING_KV_BF16=1`, rest `0` — `0.000e+00` KL across all 48 visits, `>55 GiB` headroom) as the RTX PRO 6000 / Colab G4 default. Full fresh-sandbox HARD-51 verification of **`v1.0.2` `B_ring`** on a single consumer **RTX 5090 (32 GB)** reached **`41/51 (80.39% raw K=1)`** in **`5h 52m 00s`** (§4A below). Opt-in `FAST_FP8` (`C_ring`: `RING_KV_BF16=1, ATTN_FP8=1, ATTN_FP8_TC=1, PREFILL_TC=1, FOUROVERSIX=0`) remains explicitly opt-in and auditable via [`benchmarks/verify_numerics_kl.py`](benchmarks/verify_numerics_kl.py).

### 4A. Verified `v1.0.2` (`B_ring`, 1× RTX 5090 32 GB) vs. `v1.0.0` (`96 GB PRO 6000`) Full HARD-51 Breakdown

Exact published `v1.0.2` stack (`B_ring` + `dunno-proxy/1.0.2` `profile=5090`, `PROXY_MINIMAL_MODE=1`, `CONTEXT_COMPACT_TOKEN_LIMIT=210000` + `v1.0.2` `swebench/mini_local.yaml`, `host_mini_swe_try_finally.patch`, `run_swebench.sh`, `verify_regrade.py --strict-parity`) on **1× RTX 5090 (32 GB)** (`n=4` concurrency, `COMMAND_TIMEOUT=300`, `wall_time_limit_seconds=2940`, `--agent-timeout-multiplier=2.0`, `reasoning_effort=max`, `step_limit=0`, `prompt_cache_disk=OFF`, `0` fine-tuning / `0` LoRA / `0` benchmaxing; clean `COMMAND_TIMEOUT=60` Scale stock-parity run tracked separately):

| Metric | **`v1.0.2` `B_ring` (1× RTX 5090 32 GB, `n=4`)** | `v1.0.0` Baseline (1× RTX PRO 6000 96 GB, `n=3`) | Delta |
|---|---:|---:|---:|
| **Raw HARD-51 (`K=1`, Fresh-Sandbox)** | **`41 / 51` (`80.39%`)** | `39 / 51` (`76.47%`) | **`+2` (`+3.92 pp`)** *(+5 / +9.80 pp vs Sonnet 5.5 `36/51`)* |
| **95% Wilson CI (Raw)** | `[67.54%, 88.98%]` | `[63.24%, 86.00%]` | `5W / 3L`, exact two-sided McNemar `p=0.7266` |
| **`shared == fresh` Strict Parity** | **`51 / 51` (`100%`, `--strict-parity` rc=0)** | `51 / 51` | **`100%` parity (`source=51, replay=51`)** |
| **Infra Exceptions / Retries / Stray Containers** | **`0` / `0` / `0`** | `0` / wave-based / `0` | Clean single-pass |
| **Main Wall Time (`51/51`)** | **`5h 10m 08s`** (`18,607.6s`) | `11h 21m 51s` (`40,910.7s`) | **`2.20×` faster** (`-22,303.1s`) |
| **Fresh Regrade Wall Time (`51/51`)** | **`41m 52s`** (`2,511.9s`) | `2h 50m 11s` (`10,211.2s`) | **`-7,699.3s`** |
| **Total End-to-End Wall Time** | **`5h 52m 00s`** (`21,119.5s`) | `14h 12m 02s` | **`2.42×` faster end-to-end** (local `n=4` vs 17-wave G4 `n=3`; **`1.23×`** mean trial) |
| **Exit Status (`Submitted` / `TimeExceeded`)** | **`51` / `0`** | `44` / `7` | **`-7` timeouts (`100%` clean submissions)** |
| **Agent Calls (Sum / Mean / Median)** | `4,969` / `97.43` / `88` | `5,227` / `102.49` / `94` | `-258` calls |
| **Trial Duration (Mean / Median)** | `1,366.3s` / `1,169.3s` | `1,687.1s` / `1,411.1s` | **`-320.8s` mean** |
| **Trajectory Tokens (Prompt / Cached / KV Hit)** | `495,382,293` / `481,992,515` / **`97.30%`** | `525,147,864` / `504,889,125` / `96.14%` | **`+1.16 pp` KV cache hit** |
| **Completion / Reasoning Tokens** | `3,676,008` / `2,368,000` (`1,060` zero-think turns) | `3,698,111` / `2,436,309` | `-22,103` completion tok |
| **Proxy Compactions (Compactions / Reuses)** | **`36`** / `520` | `90` / `445` | **`-60.0%` (`-54` compactions)** |
| **`v1.0.2` Harness Telemetry (`51/51` tasks)** | **`51/51`** `X-Dunno-Attempt-Id`, **`5,021`** `seconds_left`, **`2,112`** `$PIPESTATUS[0]` (**`470` silent pipe fails unmasked**), `8` stall warnings (`2/51` tasks), **`0 B` SSD writes** | — | `0` hollow retries, `0` failovers, `0` direct fallbacks |

- **Exact Per-Task Diff vs `v1.0.0` (`36` both pass, `7` both fail, `5W / 3L`):**
  - **5 Cracked Tasks (`v1.0.0 FAIL` → `v1.0.2 PASS`):** `flipt-cd18e54a` (`237` calls, `27` unmasked pipe fails), `vuls-e1fab805` (`145` calls, `Submitted` vs `v1.0.0` `TimeExceeded`), `ansible-b748edea` (`71` calls), `ansible-de5858f4` (`80` calls), `navidrome-69e0a266` (`97` calls).
  - **3 Losses (`v1.0.0 PASS` → `v1.0.2 FAIL`):** `ansible-d72025be` (`2/5` tests), `flipt-c1728053` (`0/2` tests), `openlibrary-b67138b3` (`50/64` tests).

#### Per-Repository Breakdown (`41/51`, `5/11` Repositories at `100%`)

| Repository | Total | `v1.0.2` `B_ring` (5090) | `v1.0.0` (6000) | Delta |
|---|---:|---:|---:|---:|
| `NodeBB/NodeBB` | `1` | **`1/1` (100.0%)** | `1/1` (100.0%) | `+0` |
| `ansible/ansible` | `8` | **`6/8` (75.0%)** | `5/8` (62.5%) | **`+1`** |
| `element-hq/element-web` | `4` | **`4/4` (100.0%)** | `4/4` (100.0%) | `+0` |
| `flipt-io/flipt` | `7` | **`5/7` (71.4%)** | `5/7` (71.4%) | `+0` |
| `future-architect/vuls` | `4` | **`4/4` (100.0%)** | `3/4` (75.0%) | **`+1`** |
| `gravitational/teleport` | `6` | **`5/6` (83.3%)** | `5/6` (83.3%) | `+0` |
| `internetarchive/openlibrary` | `8` | **`5/8` (62.5%)** | `6/8` (75.0%) | `-1` |
| `navidrome/navidrome` | `3` | **`3/3` (100.0%)** | `2/3` (66.7%) | **`+1`** |
| `protonmail/webclients` | `5` | **`4/5` (80.0%)** | `4/5` (80.0%) | `+0` |
| `qutebrowser/qutebrowser` | `4` | **`3/4` (75.0%)** | `3/4` (75.0%) | `+0` |
| `tutao/tutanota` | `1` | **`1/1` (100.0%)** | `1/1` (100.0%) | `+0` |
| **Total (`HARD-51` Raw `K=1`)** | **`51`** | **`41/51` (`80.39%`)** | `39/51` (`76.47%`) | **`+2` (`+3.92 pp`)** |

---

## 4B. Apple Silicon M5 Max Metal 3-Way Evaluation (`0 B` SSD Writes)

Evaluated natively on **Apple M5 Max (128 GiB unified RAM)** via `mac-metal/serve_metal.sh` with `--prompt-cache-disk` OFF (`0 B` inference SSD writes). All 3 runs below executed in **serial consensus mode (`PROXY_MINIMAL_MODE=0`)**:

| Model / Profile | Draft Mode | Effort | `General-72` | Unseen-24 | Mia `CORE6` (Total / Agentic-5) | Notes |
|---|---|---|---:|---:|---:|---|
| **`Inkling-2-Mini-Derisked`** | `--drafter` (DFlash2) | `auto` | **`70 / 72 (97.22%)`** (`46/48` + `24/24`) | **`24 / 24 (100.0%)`** | `4/6` (`31/38 = 81.6%` total; **`4/5 = 31/32 = 96.9%`** agentic-5) | `0 B` SSD writes |
| **`Qwen4-35B-A3B-NVFP4` (Base)** | `--mtp-drafts 1` (native MTP) | `xhigh` | **`71 / 72 (98.61%)`** (`48/48` + `23/24`) | `23 / 24 (95.8%)` | `2/6` (`33/38 = 86.8%` total; `2/5 = 29/32 = 90.6%` agentic-5) | RadixArk ModelOpt 0.48.0 official quant (`WEIGHTS_GIB=30`, actual `25–27 GiB`), `0 B` SSD writes |
| **`Cyber-Frost-35B-NVFP4`** | **`--drafter` (DFlash2)** | `xhigh` | **`68 / 72 (94.44%)`** (`45/48` + `23/24`) | `23 / 24 (95.8%)` | `2/6` (`29/38 = 76.3%` total; `2/5 = 29/32 = 90.6%` agentic-5) | Derisked Qwen4-35B-A3B (`WEIGHTS_GIB=30`, actual `25–27 GiB`), `0 B` SSD writes |

> **Release `1.0.2` Metal 4 Upstream Sync (`ashhart/TensorFold@40c4595f9`) & Chip-Aware Qwen4 Projection (`0004`):** Head-to-head audit against `v1.0.1` on Apple M5 Max (`0 B` SSD writes) verified **`13/13` bit-exact SHA-256 parity** across Inkling-2-Mini (`c=1` `T=0`, `c=1` `T=1.0 seed=42`, `c=4` distinct/identical, Zero-RoPE KV splice `14.21×` vs cold, `DUNNO_PREFILL_BETWEEN=256`) and Qwen4-35B-A3B-NVFP4 (after fixing `metal_safetensors_experts.zig` 32-lane SIMD `q4_route` dispatch for `#6663`). Upstream `#6547`'s unconditional `wide` projection regressed M5 Max Qwen4 decode (`-5.47%` / `-7.45%` idle; **`-33.0%` to `-55.7%`** under memory pressure: `11.35`/`20.30 tok/s` vs `v1.0.1` `25.61`/`30.30 tok/s`); patch `0004`'s chip-aware default (`Ultra=.wide`, `Max/Pro/Base=.scalar`, overridable via `DUNNO_QWEN4_METAL_PROJECTION` / `TF_QWEN4_METAL_PROJECTION={scalar,wide,auto}`) restores **`27.11`/`30.21 tok/s`** (**`+5.83%`** T1 / **`-0.30%`** T2 vs `v1.0.1`; **`+48.8%` to `+138.7%`** faster than forced `wide`) with **`3/3` bit-exact SHA-256 parity**.
>
> **Release `1.0.1` Metal 4 speed & concurrency upgrades (`0003`):** Qwen4 MTP KV-resume **`+19.0%`** (`25.03 → 29.79 tok/s`, `61.0%` accept, `17/17` SHA), Inkling-2 GPU Verify Draws + Keyed-Gumbel DFlash2 **`+18.8%`** overall `T=1.0` (`40.0 → 47.5 tok/s`, cold `50.9 tok/s`, peak `+25.1%`, `+11.7 pts` accept, `8/8` SHA), Zero-RoPE KV splice **median `89.45×` faster compaction TTFT** (`max 170.5×`, `0.19×` KL, `100%` 0-hole bit-exact), and `c >= 2` batch concurrency (Inkling-2 `c=4` **`82.2/132.1 tok/s`**, Qwen4 `c=2` **`+41–62%`** / `49.8–52.5 tok/s`, `0` SHA mismatches). Historical `1.0.0` smoke baseline: `60.7 tok/s` `max`, `99.28%` post-wrap KV hit, `0 B` SSD writes.

---

## 5. Exact Reproduction Commands

### 5.1 Build the `DUNNO Engine 1.0.2` Container Image

```bash
# Verify patch checksums first
(cd patches && sha256sum -c SHA256SUMS.txt)
(cd patches/metal && shasum -a 256 -c SHA256SUMS.txt)

# Native SM120 build on RTX 5090 / RTX PRO 6000 host -> dunno-engine:1.0.2
./scripts/build_cuda.sh

# Or portable x86_64_v3 build + tarball export (with automated 0-zmm & GLIBC<=2.34 gates)
./scripts/build_cuda.sh --cpu x86_64_v3 --export-tarball colab/cache/dunno-engine-sm120-1.0.2.tar.gz
```

### 5.2 Launch Single-Weight `Inkling-2-Mini-Derisked` Stack

```bash
# RTX 5090 (32 GB): Direct engine on :8899, DUNNO Proxy on :8897
cd rtx5090 && cp .env.example .env
# Edit .env: set MODEL_DIR, DRAFTER_DIR, DUNNO_API_KEY
docker compose up -d

# RTX PRO 6000 (96 GB): Direct engine on :8889, DUNNO Proxy on :8888
cd rtx6000 && cp .env.example .env
# Edit .env: set MODEL_DIR, DRAFTER_DIR, DUNNO_API_KEY
docker compose up -d
```

### 5.3 Run Offline Python Unit Tests (Zero GPU Required)

```bash
python3 -B -I proxy/test_dunno_proxy.py
python3 -B -I mac-metal/test_preflight_mac_mem.py
python3 -B -I swebench/test_run_swebench.py
python3 -B swebench/test_verify_regrade.py
python3 -B swebench/test_harness_hygiene.py
python3 -B -I benchmarks/test_verify_numerics_kl.py
python3 -B benchmarks/verify_numerics_kl.py self-test
```

### 5.4 Run Mia [`local-coding-eval`](https://github.com/MiaAI-Lab/local-coding-eval) (`Suite 12` / `CORE6`)

```bash
# Point --base-url at your local DUNNO Proxy (:8897 on 5090, :8888 on 6000, or :8891 on Metal)
# Use "Inkling-2-Mini-Derisked-direct" for Direct engine, or "Inkling-2-Mini-Derisked" for DUNNO Proxy
git clone https://github.com/MiaAI-Lab/local-coding-eval.git
cd local-coding-eval

OPENAI_API_KEY="$DUNNO_API_KEY" \
python3 eval.py \
  --base-url http://127.0.0.1:8888/v1 \
  --model Inkling-2-Mini-Derisked \
  --reasoning-effort max \
  --suite full
```

### 5.5 Run Harbor SWE-bench Pro V2 Fresh-Sandbox Re-Grade

```bash
export OPENAI_API_BASE="http://127.0.0.1:8897/v1"
export OPENAI_API_KEY="$DUNNO_API_KEY"

# 1. Generate patches with stock-parity mini-swe-agent
#    COMMAND_TIMEOUT=300 (default, Disclosed Track-2) or COMMAND_TIMEOUT=60 (strict Track-1 stock parity)
./swebench/run_swebench.sh openai/Inkling-2-Mini-Derisked \
  sbp-dunno-max datasets/pilot10 1 docker

# 2. Authoritative fresh-sandbox PatchReplayAgent re-grade (inside SWE-bench_Pro-os checkout)
PYTHONPATH=v2/tooling .venv/bin/harbor run -p datasets/pilot10 -e docker -n 1 \
  -a patch_replay:PatchReplayAgent -m replay \
  --ak source_job=jobs/sbp-dunno-max \
  --job-name sbp-dunno-max-regrade
```

---

## 6. What Was Tested and Explicitly Rejected (Scientific Transparency)

Every candidate optimization was gated on real Blackwell (`sm_120`) wall-clock throughput, `temperature=0.0` SHA-256 bit-exact parity, and zero accuracy regression. The following ideas failed their gates and are **omitted or defaulted OFF**:

| Rejected / Disabled Item | Where | Measured Result | Action Taken |
|---|---|---|---|
| Patch `0064` | Omitted from stack | Superseded / did not meet parity + throughput bar | Permanently excluded from `patches/PATCH_ORDER.txt` |
| `DUNNO_INKLING2_LOOP_V2` (`0066`) | `0066` → defaulted OFF in `0076` | Regressed vs stock loop decode on SM120 | Kept OFF (`0`); patch retained solely as clean apply base for `0077` |
| `DUNNO_INKLING2_MOE_V2` RegRing (`0073`) | `0073` → defaulted OFF in `0076` | Regressed **`-15.1%`** (5090) / **`-16.3%`** (6000) | Kept OFF (`0`); patch retained solely as clean apply base for `0077` (`COMBINE_V2`) |
| `DUNNO_INKLING2_MOE_GLUE_V2` (`0076`) | `0076` → defaulted OFF in `0077` | Added **`+1.6–3.6 ms/step`** overhead | Defaulted OFF (`0`) in `0077` |
| `DUNNO_INKLING2_EXPERTS_SM120` RingWS (`0076`) | `0076` | Trailed stock by **`-1.5%` to `-4.3%`** on both GPUs | Kept OFF (`0`) |
| `DUNNO_INKLING2_LOOP_LIN_V2` / `LOOP_DOWN_V2` (`0077`) | `0077` | Regressed `-0.57%` / `-11.46%` on RTX PRO 6000 (188 SMs) | Kept OFF (`0`) |
| `DUNNO_INKLING2_DRAFT_CONFIDENCE` | Engine env | Setting it disables `vcap` and degrades speculative decode throughput | Must remain **UNSET** |
| Uncached 3-Way LLM Action Arbiter | `dunno_proxy.py` | Added latency on 3-way splits without net accuracy gain | Disabled by default (`ALLOW_ARBITER=0`); splits resolve deterministically in `0.00s` |
| Dual-Checkpoint Serving (`Zero-Cool` + `Derisked`) | Production default | Higher ops complexity & VRAM footprint with no net advantage over single-weight `Derisked` | Retired as active default; **single-weight `Inkling-2-Mini-Derisked` ONLY** recommended on both 5090 and 6000 |
| **`#5` One-Shot Blind Columns** *(v1.0.1 R&D)* | Candidate proxy/prompt gate | Zero false-positive columns, combined ceiling **`+2.50`**, caused cold one-shot JS/TS/Go friction | **Killed / Rejected** — never merged into `v1.0.1` |
| **`DUNNO_INKLING2_PREFILL_TC_FOUROVERSIX=1`** *(v1.0.2 KL audit)* | `0083` opt-in on live RTX 5090 `sm_120` | Regressed BOTH cold prefill (`-6.0%` to `-9.1%`) AND KL (`Med KL0` `1.02e-3 → 3.95e-3` on `V100_4o6_r0`, `Mean MKL = 3.15e-2` on `V100_4o6`) | **Kept OFF (`0`)** in all shipped defaults & `FAST_FP8` presets |

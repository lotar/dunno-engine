# Changelog

All notable changes to **DUNNO** (**Deep Unified Neural Network Optimizer**) are documented in this file.

## [1.2.0] — 2027-01-01

Minor feature release (`VERSION=1.2.0`) that adds opt-in, default-OFF `O(1)` KV compaction (`--kv-compress`) and the HorizonKV RAM cold archive (`--horizon-kv`) for Inkling 2 Mini. Both live on the unified `ashhart/TensorFold@40c4595f9` tree (Apple Silicon Metal 4 plus that tree's CUDA backend) as `patches/metal/0007`–`0011`. Defaults are unchanged: `--kv-compress=off` and no `--horizon-kv`. The default `scripts/build_cuda.sh` / `rtx5090/` / `rtx6000/` / `colab/` stacks and `mac-metal/serve_metal.sh` keep `--prompt-cache-disk` OFF (`0 B` inference KV/prompt-cache disk spill; normal `.log` files are still written). When `--kv-compress` / `--horizon-kv` are engaged, the archive is RAM-only and disk spill is refused. One caveat: a direct `dunno serve` on the unified-tree CUDA build with `--kv-compress=off` inherits upstream TensorFold `#3619` automatic prompt-cache SSD spilling unless `--spill-gib 0` is passed. The production CUDA SM120 image stack (`patches/0054`–`0087` on `jschmied/TensorFold@dc2ca8a1` + MiaAI-Lab `0001`–`0050`) is byte-identical to `v1.1.0`.

### Added — Unified TensorFold tree (`patches/metal/0007`–`0011`, all opt-in, default OFF)
- **`0007` `[T130]` `--kv-compress {off,noise-shed,budget-splice}` + `--kv-budget N`:** in-flight delete-only Zero-RoPE KV compaction. `budget-splice` holds physical KV at a fixed budget and `noise-shed` sheds noise spans. Both are guarded by `kv_evict_guard`, which Bloom-indexes evictions. The prompt cache is disabled while `--kv-compress` is on. `budget-splice` on its own drops evicted middle context by design.
- **`0008` `[T132]` `--horizon-kv` Phase 0–1 (requires `--kv-compress=budget-splice`):** a RAM-only cold archive of budget-splice's clean global-visit evictions, attended to through an FP32 merge. `--horizon-kv-ram-mib` (default 16 GiB) caps the archive. If it fills during prefill, a non-streaming request gets HTTP `500` (`HorizonKvRamFull` on Metal, a descriptive archive-full message on CUDA). A streaming (`stream=true`) request, whose HTTP `200` SSE stream is already open, gets an SSE `server_error` event followed by `[DONE]`. Either way the archive is freed and the server stays healthy. If it fills during decode, the engine logs `inkling2_loop: --horizon-kv archive full`, frees that stream's archive, and ends only that stream with `finish_reason="length"`; sibling streams continue.
- **`0009` `[T133]` Phase 2A:** a per-64 `int8` + FP16-scale cold archive, `1.9385×` smaller than the Phase 0–1 BF16 archive.
- **`0010` `[T136]` Phase 2B:** a 4-simdgroup, 2-tokens/step `uint2` Metal cold-decode kernel, plus fixes for live-NaN merge propagation, FP32 `P`, and the 8-key decode contract tile.
- **`0011` CUDA backend:** `--kv-compress` + `--horizon-kv int8` for CUDA Inkling 2 Mini on the same unified tree: shared `kv_compress_core.zig` / `horizon_format.zig`, CUDA prep/quantize/cold/merge kernels, and `nvcc 13.3` `ptxas` contract records. The prompt cache is `0` bytes whenever `--kv-compress` is on, as on Metal, whether `--prompt-cache-gib` is automatic or explicit. This is enforced in `familyOpen`, the one place every CUDA pool, host-store and staging budget reads it from, and covered by a regression test for both modes. `scripts/build_cuda.sh` does **not** apply `0011` (see Notes).
- **Not bit-exact when engaged:** the `int8` archive is lossy by design. Verified results, and the exact trees they were measured on, are in [`BENCHMARKS.md`](BENCHMARKS.md) §0A.

### Changed
- `scripts/build_metal.sh` now requires `0005`–`0011` for `1.2.0+` and checks that the built binary carries the `--kv-compress` / `--horizon-kv` flags. `patches/metal/PATCH_ORDER.txt` and `SHA256SUMS.txt` are updated. `0001`–`0006` are byte-identical to `v1.1.0`.
- Version synced to `1.2.0` in the compose/env image tags, proxy release, Colab, mac-metal, benchmark headers, and build-script fallbacks.
- `NOTICE` / `CREDITS.md`: the `v1.2.0` license boundary for `0007`–`0011`, credit for `@KGoldenboy` PR `#12`, and `Symbolia-Assurance/hybrid-cls-v2` as an architectural inspiration (no code copied).

### Notes — Rebase & Verification Provenance
- `0007`–`0011` are the 10 source commits `620845e93`..`4b570f4f5`. Their original base, `90cb2ec36`, was `0001`–`0003` plus only the `#6663` half of `0004`, without `0005`/`0006`. They were rebased onto the `v1.1.0` `0001`–`0006` tree. Two files conflicted. In `zig/src/native/inkling2.zig`, `[T130]`'s new `.trim = M.snapTrim` vtable entry went into `[T127]`'s static `snapshotVTable`. In `zig/build/inkling2_host.zig`, both test filters were kept. Apart from the `.trim` line, the rebased diff is line-identical to the source range. `0011` adds one post-audit fix on top: the CUDA prompt cache is now `0` under `--kv-compress`.
- The CUDA backend targets the unified tree. 23 of the 44 paths `0011` targets (9 of them newly created files) do not exist in the `dc2ca8a1` + MiaAI + `0054`–`0087` CUDA tree, so landing it there is a port, not a rebase. That port is deferred. The Docker/Colab CUDA image therefore has no new flags in `1.2.0`.

## [1.1.0] — 2026-12-28

Minor feature release (`VERSION=1.1.0`) adding the RTX 5090 `opt-c41` CUDA SM120 stack (`patches/0086`–`0087`), two Apple Silicon Metal 4 stability fixes (`patches/metal/0005`–`0006`), and a full 2-lane audited attribution, legal notice & distribution-compliance pass. Default exact serving is unchanged (`ATTN_FP8=0`, `PREFILL_TC=0`, `FOUROVERSIX=0`, `--prompt-cache-disk` OFF, `0 B` inference SSD writes).

### Added — CUDA SM120 (`patches/0086`–`0087`)
- **`0086-v110-cuda-base-moe-override-and-gumbel-clamp.patch`:** shared host-prefix VMM, boot VRAM packer, Gumbel clamp, and opt-in default-OFF test-time MoE active-expert override (`DUNNO_MOE_TOP_K`) with [Watch Your Norms](https://arxiv.org/abs/2612.13386) Eq. 4 denominator rescale (`DUNNO_MOE_EQ4_RESCALE`; Ebing & Glavaš, EMNLP 2026), cited inline in `mini_moe_override.zig`, `ops.zig`, and `ops.cu`.
- **`0087-v110-inkling2-5090-opt-c41.patch`:** RTX 5090 `opt-c41` two-tier SM120 optimization stack (111 engine files, all `<= 600` lines; `0` early PDL reads; `0 B` spills on target kernels): BF16X trunk projections, evict-first NVFP4/MXFP8 MoE, FP8 `w16` decode GEMM, PDL/DFlash2 tensor-core ring attention, GPU parallel BootPack, and the 32K Basalt DFlash2 hot vocabulary default ON (`TF_INKLING2_DFLASH2_HOTVOCAB_32K=0` restores 64K).
  - **Tier 1 (default exact BF16):** `29/29` vs upstream TensorFold `48f873a12`, `29/29` vs fork baseline `93eb47e` (`1,005/1,005` exact greedy tokens, `0.000000000` `mean_|d_sgPPL|`), `24/29` vs `jesdga95/basalt@2fefceb` BF16.
  - **Tier 2 (opt-in `DUNNO_INKLING2_ATTN_FP8=1 DUNNO_INKLING2_ATTN_FP8_TC=1 DUNNO_INKLING2_PREFILL_TC=2`):** `28/28` (`losses=[]`) vs Basalt `2fefceb` Q8_0. Full tables in [`BENCHMARKS.md`](BENCHMARKS.md) §0.

### Fixed — Apple Silicon Metal 4 (`patches/metal/0005`–`0006`)
- **`0005` `[T127]`:** the prompt-cache snapshot vtable now lives in static comptime memory (fixes a dangling stack vtable that segfaulted on cold wake from `--idle-unload`).
- **`0006` `[T128]`:** holds & wakes the engine for token-route renders, uses a single drain count, and rebinds the audio locator on reload — eliminating the `--vision + --idle-unload` use-after-free.
- Published `0001`–`0004` are unchanged. Apple Silicon M5 `O(1)` KV compression (`--kv-compress` / `--horizon-kv`) is deferred to `v1.2.0`.

### Upstream TensorFold Contributions
- Merged upstream: [`ashhart/TensorFold#12301`](https://github.com/ashhart/TensorFold/pull/12301) (*"pdl: cover the router and qmmf kernels in the SASS fixtures"*) and [`ashhart/TensorFold#12302`](https://github.com/ashhart/TensorFold/pull/12302) (*"qmmf: pack BF16 weights tile by tile across host threads"*).

### Attribution, Legal Notices & Distribution Compliance (2-Lane Audited)
- **`NOTICE`:** exact Apache-2.0 / MIT / `MITNC-1.0` license boundary (pre-December 19, 2026 work and community PRs stay Apache-2.0; third-party MIT components, quoted upstream context, and inherited portions of mixed helpers are excluded from `MITNC-1.0`) plus 7 verbatim MIT copyright & permission notices (TensorFold pre-`0.6.0`, `jesdga95/basalt`, `knapcio`, `tonyd2wild` — corrected from the old Apache-2.0 label — `blaesus` / `pico`, `mini-swe-agent`, Scale AI).
- **`CREDITS.md`:** reconciled license statement, corrected/expanded upstream credits (Basalt, `knapcio`, `tonyd2wild`, `blaesus`, `@jschmied`, `@pmeenan`, `@kckylechen1`, `@ashhart`, `@spavlenko`, `@ZReich`, `@jmpijll`), a new DUNNO Community Contributors section, and primary-source research citations.
- **Community PRs & feedback credited:** Terrell A Lancaster (`@Blackfrost-AI`) PRs `#1` / `#2`, James Arslan (`@jamesarslan`) PRs `#7` / `#9`, Gumbii Digital (`@GumbiiDigital`) PR `#4`.
- **`scripts/build_cuda.sh` & `scripts/build_metal.sh`:** both builds now require and ship `LICENSE`, `LICENSE-MITNC`, `NOTICE`, `CREDITS.md`, and `VERSION` (failing the build if any is missing), preserve upstream TensorFold notices (Metal now installs them too), verify them in the CUDA image and tarball, and declare OCI `licenses="Apache-2.0 AND MIT AND LicenseRef-MITNC-1.0"`.
- **Inline headers:** restored `tonyd2wild` (MIT) attribution across the `0087` DFlash2 refactor, full Basalt MIT notice + `SPDX-License-Identifier: MIT` in `mini_hotvocab32.zig` (plus `LICENSES/basalt-MIT.txt`), Watch Your Norms citations, and `swebench/mini_local.yaml` mini-swe-agent provenance header — comment-only, `0` executable changes.
- **Checksums:** `patches/SHA256SUMS.txt` now covers foundation `0054`–`0061`, ordered `0062`–`0087`, and `PATCH_ORDER.txt`.

## [1.0.2] — 2026-12-12

Strict bugfix, numerics-parity, and upstream-Metal-sync patch release (`VERSION=1.0.2`) bundling KL-proven Blackwell defaults (`rtx5090/`, `rtx6000/`, `colab/`), hardened KL & SWE-bench/proxy hygiene (`proxy/`, `swebench/`, `benchmarks/`), and the Apple Silicon Metal 4 upstream sync + chip-aware Qwen4 Metal projection fix (`patches/metal/0001`–`0004` on `ashhart/TensorFold@40c4595f9`) — preserving `0 B` default inference SSD writes (`--prompt-cache-disk` OFF) and full TensorFold/MiaAI upstream attribution.

### Fixed & Hardened
- **KL-Proven Blackwell Precision Defaults (`rtx5090/`, `rtx6000/`, `colab/dunno_colab_g4.sh`, `BENCHMARKS.md`, `RECOMMENDED_ENV.md`):**
  - Backed by a hardened **8-config Blackwell `sm_120` KL matrix** (16 prompts spanning `46–28,696` prompt tokens, `160–190` ordered `reasoning_content + content` logprob steps/prompt) and a **300-run 5-seed [`pi20-bench`](https://github.com/jamesarslan/pi20-bench)** audit (`100` attempts/config across seeds `113, 227, 349, 461, 577`; thanking **James Arslan** for the `pi20-bench` feedback!):
  - **RTX 5090 (32 GB) Exact Default → `B_ring` (`RING_KV_BF16=1`, rest `0`):** `#1` KL (`2.94e-4` Med KL0, `0.046` Max MKL, `16/16` P16), `#1` 5-seed `pi20-bench` (`97/100` clean, `5/5` `#09` Atomic Ledger, `0` timeouts, `1,853.79s` wall), and `+2.70 GiB` 262K boot margin (40/48 attention visits in BF16; resolves PR `#4` (`@GumbiiDigital`) Windows WDDM boot tightness).
  - **RTX 5090 Opt-In `FAST_FP8` Preset (`C_ring`: `RING_KV_BF16=1, ATTN_FP8=1, ATTN_FP8_TC=1, PREFILL_TC=1, FOUROVERSIX=0`):** Documented explicitly alongside `B_ring` (`22,014 tok/s` cold 20K prefill `+60.8%` vs `B_ring`, `297.5 tok/s` `c=1` `+12.4%`, `494.3 tok/s` `c=4` `+11.2%`, `+3.31 GiB` WDDM-safe 262K boot margin).
  - **RTX PRO 6000 (96 GB) & Colab G4 Default → `R` / `B_both` (`FULL_KV_BF16=1`, `RING_KV_BF16=1`, rest `0`):** Exact `0.000e+00` KL reference across all 48 attention visits with `>55 GiB` VRAM headroom.
  - **`DUNNO_INKLING2_PREFILL_TC_FOUROVERSIX=0`:** Kept OFF after live RTX 5090 `sm_120` testing showed it regressed both cold prefill speed (`-6.0%` to `-9.1%`) and KL (`Med KL0` `1.02e-3 → 3.95e-3`).
  - *Follow-up tracking note:* `DUNNO_INKLING2_SHARED_COSTS_SPEC` / `DUNNO_INKLING2_HOLD_COSTS_SPEC` in `rtx5090/docker-compose.yml` currently retain the measured RTX 5090 curve (captured under `V100` `ATTN_FP8=1`); dedicated `ATTN_FP8=0` (`B_ring`) cost-curve recalibration is tracked alongside `v1.0.2`.
- **Hardened KL Verification Harness (`benchmarks/verify_numerics_kl.py` + `benchmarks/test_verify_numerics_kl.py`):**
  - Fixed the silent `reasoning_content` drop bug: `_extract_token_steps` now parses **ordered `logprobs.reasoning_content + logprobs.content`** starting at exact token 0 (never silently ignoring thinking tokens).
  - Updated `capture` defaults to `--reasoning-effort medium` (top-level `reasoning_effort`, supporting `medium`/`max`), `--max-tokens 192`, and a hard `>= 64` logprob-step assertion (`--min-steps 64`), plus short-prefix rejection in `compare_captures` (degenerate `<64`-token outputs can never pass `EQUIVALENT`).
- **Apple Silicon Metal 4 Upstream Sync & Chip-Aware Qwen4 Projection (`patches/metal/0001`–`0004`, `scripts/build_metal.sh`):**
  - Synced pinned Apple Silicon Metal base to `ashhart/TensorFold@40c4595f9ee24e8da9daaad814eddf4c75c4ae85` (`+634` commits ahead of `ee3be612b`, gaining opt-in `DUNNO_PREFILL_BETWEEN` / `TENSORFOLD_PREFILL_BETWEEN`, `#7531` pipelined shared rounds, `#7545` Qwen4 DFlash2 tap gather, and `#5831` split residency sets; verified `13/13` bit-exact SHA-256 parity vs `v1.0.1`, `0 B` SSD writes).
  - Added `0004-dunno-v102-qwen4-metal-chip-projection.patch`:
    - Fixes `metal_safetensors_experts.zig` `q4_route` dispatch to 32-lane SIMD (`#6663`) restoring 100% bit-exact Qwen4-35B-A3B-NVFP4 inference.
    - Selects Qwen4 Metal dense projection default by Apple Silicon chip tier (**Ultra = `.wide`**, **Base / Pro / Max = `.scalar`**) with explicit `DUNNO_QWEN4_METAL_PROJECTION` / `TF_QWEN4_METAL_PROJECTION={scalar,wide,auto}` override — fixing upstream `#6547`'s M5 Max decode regression (`-5.5%`/`-7.5%` idle, `-33%` to `-56%` under memory pressure) with 100% bit-exact SHA-256 parity (`+5.83%` T1, `-0.30%` T2 vs `v1.0.1`).
- **Proxy & SWE-bench Evaluation Hygiene Hardening (`proxy/dunno_proxy.py`, `swebench/`):**
  - **Attempt-isolated compaction (`X-Dunno-Attempt-Id`) & atomic watermark rollback:** Isolates compaction watermarks per attempt/session and rolls back state atomically on upstream failure so retries never corrupt KV prefixes.
  - **Small-cap `<1024` `thinking_budget` guard (`DUNNO_SMALL_CAP_THINK_GUARD=1`):** Prevents thinking models under `--reasoning-effort max` from exhausting small `max_tokens` (`<1024`) caps inside `<think>` with empty `content`.
  - **Structured JSON-safe compaction (`DUNNO_COMPACT_STRUCTURED=1`) & opt-in delete-only compaction (`DUNNO_COMPACT_DELETE_ONLY=0`):** Preserves structured tool/JSON message invariants during compaction.
  - **`seed` forwarding & SSE partial-JSON EOF `502` rejection:** Forwards caller `seed` deterministically and rejects truncated/partial-JSON SSE EOF streams with HTTP `502` instead of silently truncating replies.
  - **SWE-bench harness hardening (`swebench/`):** Immutable tail `seconds_left` + `$PIPESTATUS[0]` + stall breaker in `mini_local.yaml` / `host_mini_swe_try_finally.patch`, patched host enforcement in `run_swebench.sh`, and `--strict-parity` verification in `verify_regrade.py` (with full offline unit tests in `swebench/test_harness_hygiene.py`).

### Verified Benchmark Addendum (2026-12-13)
- **Full SWE-bench Pro V2 `HARD-51` (`K=1`, Fresh-Sandbox Strict Parity) on 1× RTX 5090 (32 GB) — `41 / 51 (80.39% raw K=1)`:**
  - Verified exact published `v1.0.2` stack (`B_ring` + `dunno-proxy/1.0.2` + `v1.0.2` `swebench/` harness, single-weight `Inkling-2-Mini-Derisked`, `n=4`, `reasoning_effort=max`, `COMMAND_TIMEOUT=300` Track-2 default matching `v1.0.0`, `0` fine-tuning / `0` LoRA / `0` benchmaxing, `0 B` SSD writes; Scale stock `60s` clean run tracked separately).
  - **Score & Stats:** **`41 / 51 (80.39% raw K=1)`** (`95%` Wilson CI `[67.54%, 88.98%]`; **`+5` tasks / `+9.80 pp`** above Cloud **Claude Sonnet 5.5 `xhigh`** `36/51 = 70.59%`, **`+2` tasks / `+3.92 pp`** above `v1.0.0` `39/51 = 76.47%` on 96 GB PRO 6000; `5W / 3L`, exact two-sided McNemar `p=0.7266`).
  - **Verification & Efficiency:** **`51 / 51` (`100%`) `shared == fresh` strict parity** (`swebench/verify_regrade.py --strict-parity` exit `0`, `0` exceptions, `0` retries), **`51 / 51` `Submitted` (`0` `TimeExceeded`** vs `7` in `v1.0.0`), **`5h 52m 00s` total** (`5h 10m 08s` main + `41m 52s` fresh regrade — **`2.42×` faster** than `v1.0.0`'s `14h 12m 02s`), **`97.30%` KV cache hit ratio** (`+1.16 pp` vs `96.14%`), **`-60%` compactions** (`36` vs `90`), **`470` silent pipe failures unmasked** by `$PIPESTATUS[0]` across `51/51` tasks.
  - **Per-Task Diff vs `v1.0.0`:** Cracked `5` new tasks (`flipt-cd18e54a`, `vuls-e1fab805`, `ansible-b748edea`, `ansible-de5858f4`, `navidrome-69e0a266`) with `3` losses (`ansible-d72025be`, `flipt-c1728053`, `openlibrary-b67138b3`).
  - **Denominator Integrity Note:** Headlines report strictly on **`/51` raw** (retiring the earlier "upstream-unsolvable" label for the 2 blind-compilation Go tasks `flipt-c188284f` and `teleport-7744f72c`, whose modules are fetched by SWE-bench Pro V2's public verifier at grade time; official benchmark ceiling = `51/51`).

---

## [1.0.1] — 2026-12-11

Point release **`1.0.1`** (`VERSION=1.0.1`) integrating 7 independently verified inference-engine and proxy upgrades across CUDA SM120 (`0083`–`0085`), Apple Silicon Metal 4 (`0003-dunno-v101-metal-speed-kv-safety.patch`), and `proxy/dunno_proxy.py` (`130` unit tests) — preserving `0 B` default inference SSD writes and strict zero-benchmax discipline.

### Added & Improved
- **`#1` Qwen4 Metal MTP KV-Resume (`0003`):** Eliminates redundant MTP KV rebuilds on Metal 4 — **`+19.0%`** decode speed (**`25.03 → 29.79 tok/s`**, **`61.0%`** accept rate, **`17/17`** bit-exact SHA-256 parity).
- **`#2` Metal GPU Verify Draws + Keyed-Gumbel DFlash2 (`0003`):** Moves speculative verification draws on-GPU with keyed-Gumbel DFlash2 sampling — **`+18.8%`** overall `T=1.0` decode (**`40.0 → 47.5 tok/s`**, cold **`50.9 tok/s`**, peak **`+25.1%`**, **`+11.7 pts`** accept rate, **`8/8`** bit-exact SHA-256 parity).
- **`#3` Proxy Compaction Min-Yield + Dual-Fit Same-Turn KV Anchor Pinning (`proxy/dunno_proxy.py` + CUDA `0085` / Metal `0003`):**
  - Adds configurable `DUNNO_COMPACT_MIN_YIELD_CHARS=24000` pin (below ~250K hard-overflow safety threshold) and nested monotone quantized watermarks (`wm1 >= wm2 >= wm3 >= 0`) escalating only the oldest block when level-1 material runs out (`test_129` in `proxy/test_dunno_proxy.py`).
  - Paired with dual-fit same-turn pre-reply KV anchor pinning (`findSameTurnAnchor` in CUDA `0085` `zig/src/core/lane_cache_queue.zig` `keepDecoded` and Metal `0003` `zig/src/core/lane_host_reply_keep.zig` `keepReply`, preserving all upstream `prompt_cache_policy.zig` invariants): reduces `tutanota` post-`t=310` compaction rebuilds **`28 → 3`**, drops peak prompt **`241.7K → 210.0K`**, and eliminates **`-48.4%`** (**`9.8M` tokens**) of all HARD-51 KV misses.
- **`#4` Exact `39/51` Numerics Defaults + CUDA `0083` + KL Audit Harness:**
  - Aligns shipped `rtx5090/`, `rtx6000/`, `colab/dunno_colab_g4.sh`, `RECOMMENDED_ENV.md`, and `BENCHMARKS.md` defaults strictly to the verified `39/51` exact numerics (`DUNNO_INKLING2_ATTN_FP8=0`, `DUNNO_INKLING2_ATTN_FP8_TC=0`, `DUNNO_INKLING2_PREFILL_TC=0`, `DUNNO_INKLING2_FULL_KV_BF16=0`, `DUNNO_INKLING2_RING_KV_BF16=0`).
  - Adds opt-in CUDA `0083` higher-precision BF16 sliding rings (`DUNNO_INKLING2_RING_KV_BF16=1`, **`+86.34 MB`/slot**) and checkpoint-declared `fouroversix_mae` prefill quantization (`DUNNO_INKLING2_PREFILL_TC_FOUROVERSIX=1`, **`-5.24%`** Gaussian MAE), plus reproducible 4-config `T=0` KL harness [`benchmarks/verify_numerics_kl.py`](benchmarks/verify_numerics_kl.py).
- **`#6` Zero-RoPE Delete-Only KV Splice (Apple Silicon Metal `0003`):** Deletes compacted middle message spans directly out of live KV caches on Apple Silicon Metal without re-rotating RoPE — **`100%` 0-hole bit-exact**, **median `89.45×` faster compaction TTFT** (max **`170.5×`**), and **`5.2×` lower KL (`0.19×`)** than fresh re-prefill. *(CUDA `0085` ships dual-fit same-turn KV anchor pinning + `dunno_env.zig` prefix wildcard cleanup; Zero-RoPE KV splice is Apple Silicon Metal `0003`-only in `v1.0.1`.)*
- **`#7` Answer-Phase Loop Guard + `think_arm` Panic Fix + `min_p` BV Guard + Opt-In `DUNNO_PGMD=1` (`0084`/`0003` + `proxy/dunno_proxy.py`):**
  - Engine adds answer-phase loop guard, fixes `think_arm` panic edge case, and exposes opt-in `DUNNO_PGMD=1` (**`3/3`** bit-exact at default `DUNNO_PGMD=0`; **`+1`** pass & **`5.3×`** fewer minority draws at `DUNNO_PGMD=1`).
  - Proxy adds `min_p`/`top_p` Block-Verification guardrail (`MIN_P_BV_GUARD=1`, `BV_SAFE_TOP_K=64` + loud warning so callers passing `min_p > 0` or `0 < top_p < 1` never silently disable `mini_bv` Block Verification).
- **`#8` Metal `c >= 2` Batch Concurrency (`0003`):** Fixes Metal multi-stream batching — Inkling-2 `c=4` **`82.2/132.1 tok/s`** and Qwen4 `c=2` **`+41–62%`** (**`49.8–52.5 tok/s`**), **`0`** SHA-256 mismatches.

### Explicitly Rejected
- **`#5` One-Shot Blind Columns:** Audited and killed (`zero` false-positive columns, combined ceiling `+2.50`, caused cold one-shot JS/TS/Go friction).

---

## [1.0.0] — 2026-12-11

First unified **DUNNO (`1.0.0`)** release (`VERSION=1.0.0`; see [`VERSIONING.md`](VERSIONING.md)) combining the **DUNNO CUDA SM120 engine** (forked from TensorFold `dc2ca8a1` + pinned MiaAI-Lab `0001`–`0050` @ `43aa991` + local patches `0054`–`0082`, excluding omitted `0064`), the **DUNNO Apple Silicon Metal engine** (forked from TensorFold `ee3be612b`), and **DUNNO Proxy (`proxy/dunno_proxy.py`)** around our verified **DUNNO Minimal (`max`, `210K`)** default across RTX 5090, RTX PRO 6000, Google Colab G4, and Apple Silicon Metal.

### Added
- **DUNNO Brand, CLI, Environment & Telemetry Layer (`0082-dunno-rebrand.patch`):**
  - Primary binary `dunno` (installed under `/opt/dunno/native/bin/dunno` with `/usr/local/bin/dunno` and compat symlink `/usr/local/bin/tensorfold-native -> dunno`), `DUNNO_*` primary environment variables with automatic fallback bridge to legacy `TF_*`/`TENSORFOLD_*` vars, JSON telemetry key `"dunno"`, engine `/health` `"engine": "dunno"` / `"brand": "DUNNO Engine"` / `"based_on": "tensorfold"` (and proxy `/health` `"brand": "DUNNO"`), and OCI + `dunno.*` Docker labels.
- **Single-source SemVer (`VERSION` + `VERSIONING.md`):** Root [`VERSION`](./VERSION) (`1.0.0`) drives Docker image tag (`dunno-engine:1.0.0`), portable Colab tarball (`dunno-engine-sm120-1.0.0.tar.gz`), proxy `/health` (`"service": "dunno-proxy"`, `"brand": "DUNNO"`, `"full_name": "Deep Unified Neural Network Optimizer"`, `"based_on": "tensorfold"`, `"release": "1.0.0"`, `"version": "dunno-proxy/1.0.0"`, `"git_sha"`), and git release tags (`v1.0.0`).
- **Clean Auto KV Prefix Preservation & Chosen-Token NLL (`patches/0081-v6p1-clean-auto-kv-and-nll.patch`):**
  - Clean `0055`/`0079` `auto` KV prefix preservation (`first_forced_at` / `shouldKeepDecoded` skipping post-decode snapshots on forced warn/wrap/loop/length turns), general tool-call wrap (`"or the next tool call"`), and internal chosen-token NLL (with BV `in_cand` guard) across both CUDA SM120 and Apple Silicon Metal.
- **Reproducible CUDA SM120 Builder ([`scripts/build_cuda.sh`](scripts/build_cuda.sh)):**
  - Pins upstream TensorFold (`dc2ca8a1785d`) and MiaAI-Lab recipes (`UPSTREAM_RECIPE_REF=43aa991`), applies all local patches (`0054`–`0082`, verified via `patches/SHA256SUMS.txt`), builds `dunno-engine:1.0.0`, pins `-Dtarget=${ZIG_ARCH}-linux-gnu.2.34` + portable `zig cc` codecs on portable (`--cpu x86_64_v3` / `--export-tarball`) builds, bundles upstream licenses (`NOTICE`, `CREDITS.md`, `xgrammar`, `dlpack`, `picojson`, `libjpeg-turbo`, `libwebp`), and enforces automated **`0` AVX-512 `zmm`**, **max `GLIBC <= 2.34`**, and `0081`/`0082` symbol gates.
- **Unified Apple Silicon Metal Serving Stack (`mac-metal/`):**
  - Native macOS launcher ([`mac-metal/serve_metal.sh`](mac-metal/serve_metal.sh)), macOS Memory Preflight guard ([`mac-metal/preflight_mac_mem.py`](mac-metal/preflight_mac_mem.py) + 6 unit tests), `launchd` plist template (`com.dunno-engine.metal.plist.template`), and overridable `${VAR:-default}` profiles (`inkling2-mini-derisked`, `cyber-frost-35b`, `qwen4-35b-a3b-base`, defaulting `MODEL_ROOT="$HOME/models"`).
- **Stock-Parity SWE-bench Runner & Teardown Patch (`swebench/`):**
  - Stock-parity `max` config ([`swebench/mini_local.yaml`](swebench/mini_local.yaml)), clean Linux `uname` + try/finally teardown patch ([`swebench/host_mini_swe_try_finally.patch`](swebench/host_mini_swe_try_finally.patch)), and `COMMAND_TIMEOUT` (`300` Disclosed Track-2 default; `60` for strict Track-1 stock parity) in [`swebench/run_swebench.sh`](swebench/run_swebench.sh) with unit tests.
- **Complete Upstream Attribution ([`CREDITS.md`](CREDITS.md) & [`NOTICE`](NOTICE)):**
  - Comprehensive Apache-2.0 / MIT / BSD attribution covering TensorFold (`ashhart` & `jschmied`), MiaAI-Lab (`0001`–`0050`), Thinking Machines Lab, Blackfrost AI, Inco AI, z-lab, Qwen Team, RadixArk, Scale AI, Laude Institute, Princeton `mini-swe-agent`, `xgrammar`/`dlpack`/`picojson`, `libjpeg-turbo`, `libwebp`, Zig, and verified research papers.
- **Verified Benchmarks:**
  - **SWE-bench Pro V2 `HARD-51` Record (`DUNNO Minimal max`):** **`39/51 (76.47% raw K=1)`** (`14/15 = 93.3%` Stratified-15; `51/51` shared=fresh parity; `0` infra fails; `96.14%` KV hit; explicitly disclosing `command_timeout=300s` + `210K` stale-reasoning compaction vs. Claude Sonnet 5.5 stock `60s` `36/51`; includes the 2 blind-compilation Go tasks `teleport-7744f72c` and `flipt-c188284f`, official ceiling `51/51`).
  - **Apple Silicon M5 Max Metal 3-Way Evaluation (Serial Consensus Mode `PROXY_MINIMAL_MODE=0`, `0 B` SSD writes):** `Inkling-2-Mini-Derisked` **`70/72 (97.22%)`** General-72 (`46/48` + `24/24` unseen-24) & Mia `CORE6` `4/6` (`31/38 = 81.6%` total, **`4/5 = 31/32 = 96.9%`** agentic-5); `Qwen4-35B-A3B` Base **`71/72 (98.61%)`** & `CORE6` `2/6` (`33/38`); `Cyber-Frost-35B` **`68/72 (94.44%)`** & `CORE6` `2/6` (`29/38`).

### Changed & Removed
- **DUNNO Proxy (`proxy/dunno_proxy.py`, 128 unit tests):**
  - Defaulted `PROXY_MINIMAL_MODE=1` (`CONTEXT_COMPACT_TOKEN_LIMIT=210000`, `PRESUBMIT_SPEC_CRITIQUE=0`, `BG_DETACH_PENALTY=0`, `DISABLE_STUCK_QUORUM=1`, `ALLOW_ARBITER=0`); opt in to full 4-tier consensus via `PROXY_MINIMAL_MODE=0` or `--consensus-mode`.
  - Standardized `DUNNO Minimal (max, 210K)` across `rtx5090/`, `rtx6000/`, `colab/`, and `mac-metal/` with `DUNNO_*` env vars, uniform `T=1.0` (`0069` OFF), and `--prompt-cache-disk` OFF (`0 B` inference SSD writes).
- **Zero-Leftover Cleanup:** Removed superseded legacy builders (`build_v6h.sh`, `build_v6p.sh`), retired legacy proxies (`consensus_v5_proxy.py`, `verify_proxy.py`, `verify_proxy_v34.py` and their tests), obsolete `colab/switch_g4_arm.sh`, and orphaned legacy charts.

---

## Pre-1.0.0 Development Lineage (Historical Reference)

- **SM120 Optimization Stack (`0062`–`0080`, excl. `0064`):** Hybrid Suffix-Lookup + DFlash2 speculation (`+36.7%`–`+40.7%` codebase edit speed, `6/6` SHA-256 bit-exact), opt-in persistent NVMe KV cache with 8-thread `pread` (`10.89×` faster than 160K cold prefill at `4.9 GB/s`), verified SM120 fused kernels (`SLIDING_V2`, `CONV_V2`, `QKV_V2`, `COMBINE_V2`, `321.1 tok/s` `n=1` on RTX 5090, `597.5 tok/s` `n=4` on RTX PRO 6000), self-healing CUDA graph cache (`0075`, `0` `GraphNotPermitted`), soft think landing (`0070`+`0078`), native `reasoning_effort="auto"` (`0079`, `99.97%` live `auto ↔ max` KV cache hit), and Zig stream slice test fix (`0080`, `2,875 / 2,875` Zig tests passing).
- **Shared-KV & Paged Host Spill Foundation (`0054`–`0061`):** Shared KV pool, two-stage soft thinking landing, `32K` warn cap + native logprobs, 2,048-token paged global KV with host RAM spill + decode-end snapshotting (`37/51 = 72.55%` on RTX 5090), mixed BF16 full-attention KV, async pinned DMA + hot-slot VRAM residency, 256-entry LRU wide CUDA-graph cache + SM120 split-K scaling, and SM120 DFlash2 cost profiles.

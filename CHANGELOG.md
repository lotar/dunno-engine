# Changelog

All notable changes to `inkling-2-mini-rtx` are documented in this file.

## [1.0.0] — 2026-12-11

First unified SemVer release (`VERSION=1.0.0`; see [`VERSIONING.md`](VERSIONING.md)) combining **TensorFold `v6p.1`** (CUDA SM120 patches `0001`–`0050` + `0054`–`0081`; Apple Silicon Metal commit `0dd1753d4`) and **`unified_proxy_v6.py` (`v6.4.1`)** around our winning **`4-fixed Minimal max`** default across RTX 5090, RTX PRO 6000, Google Colab G4, and Apple Silicon Metal.

### Added
- **Single-source SemVer (`VERSION` + `VERSIONING.md`):** Root [`VERSION`](./VERSION) (`1.0.0`) drives Docker image tag (`tensorfold-inkling2:1.0.0`), portable Colab tarball (`tensorfold-sm120-1.0.0.tar.gz`), proxy `/health` (`"release": "1.0.0"` + `"git_sha"`), and git release tags (`v1.0.0`).
- **CUDA SM120 patch `0081-v6p1-clean-auto-kv-and-nll.patch`** (`patches/0081-v6p1-clean-auto-kv-and-nll.patch`, 19th ordered patch; updated `patches/PATCH_ORDER.txt` & `patches/SHA256SUMS.txt`):
  - Clean `0055`/`0079` `auto` KV prefix preservation (`first_forced_at` / `shouldKeepDecoded` skipping post-decode snapshots on forced warn/wrap/loop/length turns), general tool-call wrap (`"or the next tool call"`), and internal chosen-token NLL (with BV `in_cand` guard).
  - Companion Apple Silicon Metal `v6p.1` commit `0dd1753d4` adds matching Metal `first_forced_at` reply-keep gating, bare `end_message` + general tool-call wrap, unconditional `think_start`, and internal chosen-token NLL.
- **Reproducible `1.0.0` (`v6p.1`) builder** ([`scripts/build_v6p1.sh`](scripts/build_v6p1.sh)): builds `tensorfold-inkling2:1.0.0` (`0001`–`0050` + `0054`–`0081`), pins `-Dtarget=${ZIG_ARCH}-linux-gnu.2.34` + portable `zig cc` codecs on portable (`--cpu x86_64_v3` / `--export-tarball`) builds, and enforces automated **`0` AVX-512 `zmm`**, **max `GLIBC <= 2.34`**, and `0081` symbol gates across all 4 ELFs.
- **Unified Apple Silicon Metal serving stack (`mac-metal/`):** native macOS launcher ([`mac-metal/serve_metal.sh`](mac-metal/serve_metal.sh)), `HOST_RAM_RULES` memory/port preflight ([`mac-metal/preflight_mac_mem.py`](mac-metal/preflight_mac_mem.py) + 6 unit tests), `launchd` plist template (`com.tensorfold.metal.plist.template`), and overridable `${VAR:-default}` profiles (`inkling2-mini-derisked`, `cyber-frost-35b`, `qwen4-35b-a3b-base`, parameterized via `MODEL_ROOT`, tightened `WEIGHTS_GIB="30"` & `120K` compaction limit for 131K Qwen4).
- **Stock-parity SWE-bench harness config & teardown patch:** replaced [`swebench/mini_inkling_local.yaml`](swebench/mini_inkling_local.yaml) with stock-parity `max` config (`step_limit: 0`, verbatim official templates, `max_tokens` unset, `reasoning_effort: max`, `mode: yolo`), added [`swebench/host_mini_swe_try_finally.patch`](swebench/host_mini_swe_try_finally.patch) (clean Linux `uname` + try/finally teardown guard with explicit `if git add -A; then git diff --cached; else git diff HEAD; fi`), and wired `COMMAND_TIMEOUT` (`300` Disclosed Track-2 default; `60` for strict Track-1 stock parity) in [`swebench/run_inkling_swebench.sh`](swebench/run_inkling_swebench.sh) with unit tests.
- **Verified Benchmarks:**
  - **SWE-bench Pro V2 `HARD-51` New Record (`4-fixed Minimal max`):** **`39/51 (76.47%)`** (`39/49 = 79.59%` solvable excluding `teleport-7744f72c` and `flipt-c188284f` uncached Go modules in stock `no-network` containers; `14/15 = 93.3%` Stratified-15; `51/51` shared=fresh parity; `0` infra fails; `96.14%` KV hit; explicitly disclosing `command_timeout=300s` + `210K` stale-reasoning compaction vs. Claude Sonnet 5.5 stock `60s` `36/51`).
  - **Apple Silicon M5 Max Metal 3-Way Gate M1 (Serial Consensus Mode `PROXY_MINIMAL_MODE=0`, `0 B` SSD writes):** `Inkling-2-Mini-Derisked` (`v6p` `019f12efd` + DFlash2 + `v6.4` `auto`) **`70/72 (97.22%)`** (`46/48` + `24/24` unseen-24) & Mia `CORE6` `4/6` (`31/38 = 81.6%` total, **`4/5 = 31/32 = 96.9%`** agentic-5); `Qwen4-35B-A3B` Base (`019f12efd` + `--mtp-drafts 1` + `v6.4.1` `xhigh`) **`71/72 (98.61%)`** & `CORE6` `2/6` (`33/38`); `Cyber-Frost-35B` (`05a87be94` + `--drafter` DFlash2 + `v6.4` `xhigh`) **`68/72 (94.44%)`** & `CORE6` `2/6` (`29/38`). The `1.0.0` Metal `v6p.1` (`0dd1753d4`) binary is live smoke-verified (`60.7 tok/s`, `99.28%` post-wrap KV hit, `0 B` SSD writes) and has not yet re-run full Gate M1.

### Changed
- **Unified Proxy `v6.4.1`** ([`proxy/unified_proxy_v6.py`](proxy/unified_proxy_v6.py) + 128 unit tests):
  - Unified `5090`, `6000`, `colab`, and `mac-metal` (`inkling2`, `qwen4_moe`, `generic`) with `BackendCapabilities`, serialized authenticated capability probing, and `/health` `"release": "1.0.0"` + `"git_sha"`.
  - Defaulted `PROXY_MINIMAL_MODE=1` (`CONTEXT_COMPACT_TOKEN_LIMIT=210000` stale-reasoning compaction preserving `msgs[0]` & first non-empty user prompt aligned with `conversation_fingerprint`), `PRESUBMIT_SPEC_CRITIQUE=0`, `BG_DETACH_PENALTY=0`, `DISABLE_STUCK_QUORUM=1`; full multi-sample consensus remains opt-in via `PROXY_MINIMAL_MODE=0` or `--consensus-mode`.
  - Skipped implicit `logprobs=True` when `model_profile == "qwen4_moe"` (and auto-learns persistent `supports_logprobs=False` on 400/422), eliminating harmless HTTP 400 retries on Qwen4 Metal.
- **Standardized `4-fixed Minimal max` default across ALL platforms** (`rtx5090/`, `rtx6000/`, `colab/`, `mac-metal/`): `1.0.0` (`v6p.1`) image/tarball/binary (with fail-fast prebuilt tarball verification on Colab — zero silent v3.5 fallback), `REASONING_EFFORT=max`, `0069` `ANSWER_TEMP` OFF (uniform `T=1.0`), `PROXY_MINIMAL_MODE=1`, `CONTEXT_COMPACT_TOKEN_LIMIT=210000` (`120000` on 131K Qwen4), and `--prompt-cache-disk` OFF by default (`0 B` inference SSD writes).

---

## [v6p + Unified Proxy v6.2] — 2026-12-09

### Added
- **18 ordered TensorFold `v6p` engine patches** (`patches/0062`–`0080`, excluding rejected `0064`), with [`patches/PATCH_ORDER.txt`](patches/PATCH_ORDER.txt) and [`patches/SHA256SUMS.txt`](patches/SHA256SUMS.txt):
  - `0062` + `0072`: Hybrid Suffix-Lookup + DFlash2 speculative decoding (`+36.7%`–`+40.7%` codebase edit speed, `6/6` SHA-256 bit-exact) and multi-threaded `pread` NVMe KV restore (`10.89×` faster than 160K cold prefill at `4.9 GB/s`).
  - `0063`: Content-addressed persistent NVMe KV cache across container restarts (`TF_INKLING2_KV_DISK_DIR`).
  - `0065`–`0077`: Verified SM120 Blackwell decode/prefill kernels (`SLIDING_V2=1`, `CONV_V2=1`, `QKV_V2=1`, `COMBINE_V2=1`, `QMMF_HALF_BELOW=600`, dynamic `PROMPT_ROWS`, two-phase `ANSWER_TEMP=0.0`, calibrated SM120 speculative cost curves) achieving `321.1 tok/s` `n=1` (`+39.0%` vs `v6h`), `449.8–465.9 tok/s` `n=2` (`+47.6%` vs stock TF `v3.5`), and `597.5 tok/s` `n=4` on RTX PRO 6000 (`+23.6%` vs `v6g`).
  - `0075`: Self-healing wide CUDA-graph cache (`WIDE_GRAPH_CAP=48`, evict-before-capture, eager fallback) eliminating `GraphNotPermitted` crashes (`0` across >10,000 completions).
  - `0070` + `0078`: Soft thinking landing (`thinking_budget = max_tokens - reserve`) without capping early-ending answer length.
  - `0079`: Native `reasoning_effort="auto"` with KV-prefix-safe `max` chat template (`99.97%` live `auto ↔ max` KV cache hit), in-stream draft-confidence and backtracking-cue tier promotion, and per-request `adaptive_min_budget`.
  - `0080`: Zig typed slice coercion fix in `stream.zig` unit tests (`2,875 / 2,875` Zig tests passing).
- **Unified Proxy `v6.2`** ([`proxy/unified_proxy_v6.py`](proxy/unified_proxy_v6.py) + 58 unit tests in [`proxy/test_unified_proxy_v6.py`](proxy/test_unified_proxy_v6.py)):
  - Single-weight architecture serving `Inkling-2-Mini-Derisked` for both RTX 5090 (`--profile 5090`) and RTX PRO 6000 (`--profile 6000`).
  - KV-prefix-safe 4-tier routing integrated with `0079` (`--engine-has-0079 1`), Quorum-2 semantic bash consensus with early cancellation, `ALLOW_ARBITER=0` default (`0.00s` deterministic tie-break), Active Poll-Loop Breaker, watermark-quantized `>92%` context compaction, `LOOP_GUARD=1`, diff-aware Pre-Submit Audit (`max 2` intercepts), and `<model>-direct` passthrough.
- **Lightweight fallback proxy `verify_proxy_v34.py`** ([`proxy/verify_proxy_v34.py`](proxy/verify_proxy_v34.py) + 16 unit tests in [`proxy/test_verify_proxy_v34.py`](proxy/test_verify_proxy_v34.py)) with hollow-completion and transient-error 1× retry resilience.
- **Reproducible `v6p` builder** ([`scripts/build_v6p.sh`](scripts/build_v6p.sh)) with automatic patch SHA-256 verification and `v6p` symbol checks.
- **Documentation & Benchmarks:** Added [`RECOMMENDED_ENV.md`](RECOMMENDED_ENV.md), [`BENCHMARKS.md`](BENCHMARKS.md), and this [`CHANGELOG.md`](CHANGELOG.md), including complete verified Mia [`local-coding-eval`](https://github.com/MiaAI-Lab/local-coding-eval) (`CORE6` & `Suite 12`) results on both RTX PRO 6000 and RTX 5090, `General-72` (`69/72`), zero-leakage `Disjoint-Val24` (`21/24` fresh-sandbox), full `51/51` pure `v6p` Direct (`auto`, ZERO proxy) SWE-bench Pro V2 `HARD-51` (`35/51 = 68.63%`, `51/51` shared=fresh parity, `0` exceptions, `272.3 tok/s` med decode, `98.37%` KV hit, `854.3s` med trial wall = `-36.6%` faster vs `v6p` v1), and rejected-optimization records.

### Changed
- Upgraded [`rtx5090/docker-compose.yml`](rtx5090/docker-compose.yml), [`rtx5090/.env.example`](rtx5090/.env.example), [`rtx6000/docker-compose.yml`](rtx6000/docker-compose.yml), and [`rtx6000/.env.example`](rtx6000/.env.example) to `tensorfold-inkling2:shared-kv-v6p`, `--reasoning-effort auto`, verified SM120 flags, and `unified_proxy_v6.py` (`v6.2`) in single-weight `Inkling-2-Mini-Derisked` mode.
- Standardized single-weight **`Inkling-2-Mini-Derisked`** as the recommended default across both RTX 5090 (32 GB) and RTX PRO 6000 (96 GB).

---

## [v6h + Proxies v5.5 / v3.3]

- Added patches `0058`–`0061`: mixed-precision BF16 full-attention KV (`TF_INKLING2_FULL_KV_BF16=1`), async pinned DMA + hot-slot VRAM KV residency, 256-entry LRU wide CUDA-graph cache + SM120 split-K scaling, and SM120 DFlash2 cost profiles.
- Added Quorum-2 early-cancellation in `consensus_v5_proxy.py` (`v5.5`), real-time SSE `LOOP_GUARD=1`, and prefix-preserving `>262K` `CONTEXT_COMPACT=1`.

---

## [v6g + Consensus v5.4]

- Added patches `0054`–`0057`: Shared KV pool, two-stage soft thinking landing, `32K` `warn1` cap + native logprobs, and 2,048-token paged global KV with host RAM spill + `P0b` pruning + `P1` decode-end snapshotting (`37/51 = 72.55%` fresh-sandbox on SWE-bench Pro V2 `HARD-51` on 1× RTX 5090).

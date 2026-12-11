# Changelog

All notable changes to **DUNNO** (**Deep Unified Neural Network Optimizer**) are documented in this file.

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
  - **SWE-bench Pro V2 `HARD-51` Record (`DUNNO Minimal max`):** **`39/51 (76.47%)`** (`39/49 = 79.59%` solvable excluding `teleport-7744f72c` and `flipt-c188284f` uncached Go modules in stock `no-network` containers; `14/15 = 93.3%` Stratified-15; `51/51` shared=fresh parity; `0` infra fails; `96.14%` KV hit; explicitly disclosing `command_timeout=300s` + `210K` stale-reasoning compaction vs. Claude Sonnet 5.5 stock `60s` `36/51`).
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

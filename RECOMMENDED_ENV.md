# DUNNO Engine `1.0.1` — Recommended Environment Configuration

Empirically verified, copy-pasteable configurations for our winning default **DUNNO Minimal (`max`, `210K`)**: **DUNNO Engine `1.0.1`** ([`patches/`](patches/), ordered SM120 + DUNNO patches `0062`–`0085` excluding omitted `0064`; Apple Silicon Metal 4 patches `0001`–`0003`) + **`proxy/dunno_proxy.py`** (`PROXY_MINIMAL_MODE=1`, `CONTEXT_COMPACT_TOKEN_LIMIT=210000`, `DUNNO_COMPACT_MIN_YIELD_CHARS=24000`, `MIN_P_BV_GUARD=1`, `BV_SAFE_TOP_K=64`, `PRESUBMIT_SPEC_CRITIQUE=0`, `BG_DETACH_PENALTY=0`, `DISABLE_STUCK_QUORUM=1`) + **`0069` OFF** (uniform `T=1.0`) + **`REASONING_EFFORT=max`** + **`--prompt-cache-disk` OFF** (`0 B` inference SSD writes).

> **Environment Variable Compatibility:** `DUNNO_*` is the primary environment variable namespace across every DUNNO Engine `1.0.1` config, script, and container. The engine's startup bridge (`0082`) also continues to honor legacy `TF_*` / `TENSORFOLD_*` variables as a fallback if a caller has not migrated yet (`DUNNO_*` always takes precedence).

**Unified Single-Weight Architecture:** **1× RTX 5090 (32 GB)**, **1× RTX PRO 6000 Blackwell (96 GB) / Colab G4**, and **Apple Silicon Mac (Metal 4)** all serve **single-weight `Inkling-2-Mini-Derisked` ONLY** (with its matched `incoai/Inkling-2-Mini-DFlash2` draft head). No dual-checkpoint ensembling is required or recommended for production deployment.

All SM120 kernel optimizations listed below were verified on real Blackwell hardware (`1× RTX 5090 32 GB` and `1× RTX PRO 6000 96 GB`) with 100% `temperature=0.0` SHA-256 bit-exact parity checks and `2,875 / 2,875` passing Zig unit tests.

---

## 1. Choosing DUNNO Minimal (`max`, Default) vs. Opt-In Consensus (`PROXY_MINIMAL_MODE=0`) vs. Direct

| Mode | Recommended For | Key Trade-Offs |
|---|---|---|
| **DUNNO Minimal (`PROXY_MINIMAL_MODE=1`, `REASONING_EFFORT=max`, `0069` OFF)** *(Release `1.0.1` Default)* | Production coding agents, SWE-bench / long trajectories, IDE/CLI agents, and zero-overhead daily serving across RTX 5090, RTX PRO 6000, Colab G4, and Apple Silicon Metal | Transparent 1-stream pass-through + live-calibrated `210K` watermark-quantized stale-reasoning compaction (`DUNNO_COMPACT_MIN_YIELD_CHARS=24000`, nested `wm1 >= wm2 >= wm3`, preserving `msgs[0]` & first non-empty user prompt) + `min_p`/`top_p` BV guardrail (`MIN_P_BV_GUARD=1`, `BV_SAFE_TOP_K=64`) + uniform `T=1.0` (`0069` OFF) + exact `39/51` numerics defaults + `0 B` inference SSD writes (`--prompt-cache-disk` OFF). Achieved **`39/51 (76.47%)`** (`39/49 = 79.59%` solvable excluding `teleport-7744f72c` & `flipt-c188284f` uncached Go modules in `no-network` containers; `14/15 = 93.3%` Stratified-15; `51/51` parity; `0` infra fails; `96.14%` KV hit; disclosed `command_timeout=300s`) on SWE-bench Pro V2 `HARD-51`. |
| **Opt-in Consensus (`PROXY_MINIMAL_MODE=0` / `--consensus-mode`, `ALLOW_ARBITER=0`)** | Closed-book math/logic verification (`run_python`), or optional multi-sample Quorum-2 bash consensus | Enables 4-tier routing, Quorum-2 consensus with anti-loop escape (`DISABLE_STUCK_QUORUM=1`), and `run_python` verification (`69/72` on General-72, `10/12 = 54/56` Suite 12 on 6000, `21/24` Disjoint-Val24; M5 Max Metal `70/72` Inkling-2-Mini / `71/72` Qwen4 Base / `68/72` Cyber-Frost). On `mac-metal`, uses serial `N=2` (`CONSENSUS_MAX_PARALLEL=1`) and skips `logprobs=True` for `qwen4_moe`. |
| **Direct Engine (`docker-compose.direct.yml` or `<model>-direct`)** | Zero proxy hop (pure `dunno` engine only, `max` or `auto`) | Lowest single-call latency (`35/51` Direct `auto` HARD-51, `5/6 = 37/38` CORE6 in `16.4m` on 6000); no `210K` stale-reasoning compaction. |

---

## 2. Ordered Engine Patch Stack (`patches/`, 23 Patches)

See [`patches/PATCH_ORDER.txt`](patches/PATCH_ORDER.txt) for the exact sequential apply order on top of the upstream TensorFold (`dc2ca8a1`) + MiaAI-Lab (`0001`–`0050`) + local foundation (`0054`–`0061`) base tree (excluding omitted `0064`), and verify integrity with:

```bash
cd patches && sha256sum -c SHA256SUMS.txt   # macOS: shasum -a 256 -c SHA256SUMS.txt
```

Key capabilities in the ordered stack:
- **`0062` + `0072`:** Suffix-lookup + DFlash2 hybrid speculation (`+36.7–40.7%` codebase edit speed, bit-exact) + multi-threaded `pread` NVMe KV restore (`10.89×` vs 160K cold prefill; opt-in only, OFF by default for `0 B` SSD writes).
- **`0063`:** Content-addressed persistent NVMe KV cache across restarts (opt-in via `DUNNO_INKLING2_KV_DISK_DIR`; OFF by default).
- **`0067`–`0077`:** Verified SM120 decode & prefill kernels (`SLIDING_V2=1`, `CONV_V2=1`, `QKV_V2=1`, `COMBINE_V2=1`, `QMMF_HALF_BELOW=600`, dynamic `PROMPT_ROWS`, self-healing CUDA graph cache `0075` with `WIDE_GRAPH_CAP=48` eliminating `GraphNotPermitted`). Patch `0069` (`DUNNO_INKLING2_ANSWER_TEMP`) is intentionally **UNSET / OFF by default** for uniform `T=1.0`.
- **`0070` + `0078`:** Soft thinking landing (`thinking_budget = max_tokens - reserve`) without clamping early-ending answers.
- **`0079`:** Native `reasoning_effort="auto"` (KV-prefix-safe `max` chat template + in-stream draft-confidence & backtracking-cue tier promotion + per-request `adaptive_min_budget`).
- **`0080`:** Fixes Zig 0.14/0.17 typed slice coercion (`&[_]u32{...}`) in `zig/src/core/lanes/stream.zig` so the full Zig test suite passes cleanly (`2,875 / 2,875`).
- **`0081`:** Clean `0055`/`0079` `auto` KV prefix preservation (`first_forced_at` / `shouldKeepDecoded` reply-keep gate skipping post-decode snapshots on forced warn/wrap/loop/length turns), general tool-call wrap, unconditional `think_start`, and internal chosen-token NLL (with BV `in_cand` guard).
- **`0082`:** DUNNO Engine branding (`dunno` binary, engine `/health` `"engine": "dunno"` / `"brand": "DUNNO Engine"` / `"based_on": "tensorfold"`, proxy `/health` `"brand": "DUNNO"`, `"dunno"` SSE telemetry key, and first-class `DUNNO_*` environment variable bridge with `TF_*` / `TENSORFOLD_*` fallback).
- **`0083`:** Exact sliding-ring BF16 KV opt-in (`DUNNO_INKLING2_RING_KV_BF16=1`, `+86.34 MB`/slot) and checkpoint-declared `fouroversix_mae` opt-in (`DUNNO_INKLING2_PREFILL_TC_FOUROVERSIX=1`, `-5.24%` Gaussian MAE).
- **`0084`:** Answer-phase loop guard, `think_arm` panic fix, and opt-in `DUNNO_PGMD=1` (`3/3` bit-exact at default `DUNNO_PGMD=0`; `+1` pass & `5.3×` fewer minority draws at `DUNNO_PGMD=1`).
- **`0085`:** Dual-fit same-turn pre-reply KV anchor pinning (`findSameTurnAnchor` in `zig/src/core/lane_cache_queue.zig` `keepDecoded`, preserving all upstream `prompt_cache_policy.zig` invariants; eliminates `-48.4%` / `9.8M` tok HARD-51 KV misses alongside proxy min-yield compaction) and `dunno_env.zig` prefix wildcard cleanup. *(On Apple Silicon Metal, `patches/metal/0003-dunno-v101-metal-speed-kv-safety.patch` ships matching `findSameTurnAnchor` in `zig/src/core/lane_host_reply_keep.zig` `keepReply` plus Zero-RoPE Delete-Only KV Splice — `100%` 0-hole bit-exact, median `89.45×` faster compaction TTFT, `5.2×` lower KL — Metal-only in `v1.0.1`.)*

---

## 3. Profile A — 1× RTX 5090 (32 GB VRAM, SM120, 170 SMs)

- **Weights:** `Inkling-2-Mini-Derisked` + matched `Inkling-2-Mini-DFlash2` draft head (single-weight ONLY)
- **Server CLI flag:** `--reasoning-effort max` (alongside your model/draft paths, `--port 8899`, and `--parallel 4`; `--prompt-cache-disk` OFF for `0 B` SSD writes)

### Direct `dunno` Engine `.env` (RTX 5090 32 GB)

```bash
# --- Memory & Shared Paged KV (32 GB VRAM + Host RAM Spill) ---
# Exact verified 39/51 numerics defaults: e4m3 KV, exact BF16 attention weights, exact expert activations.
# Opt-in higher-precision KV: RING_KV_BF16=1 (+86 MB/slot for 40 sliding rings, patch 0083) or FULL_KV_BF16=1 (+4.16 GB/slot).
# Lossy opt-in speed flags (ATTN_FP8, ATTN_FP8_TC, PREFILL_TC) default to 0 — see Section 6B before opting in.
DUNNO_MEMORY_RESERVE_GIB=0.5
DUNNO_INKLING2_EMBED_HOST=1
DUNNO_INKLING2_KV_HOST_GIB=38
DUNNO_INKLING2_PAGE_POOL=0
DUNNO_INKLING2_PROMPT_RING=1
DUNNO_INKLING2_SHARED_KV=1
DUNNO_INKLING2_SLOT_PAGES=0
DUNNO_INKLING2_HOST_ASYNC_DMA=1
DUNNO_INKLING2_HOST_HOT_SLOT=1
DUNNO_INKLING2_FULL_KV_BF16=0
DUNNO_INKLING2_RING_KV_BF16=0
DUNNO_INKLING2_ATTN_FP8=0
DUNNO_INKLING2_ATTN_FP8_TC=0
DUNNO_INKLING2_PREFILL_TC=0
DUNNO_INKLING2_PREFILL_TC_FOUROVERSIX=0
DUNNO_REASONING_FIELD=both
DUNNO_INKLING2_THINK_WARN_MAX=32768

# --- SM120 Calibrated Speculative Cost Curve (RTX 5090 Measured Exact) ---
# IMPORTANT: Leave DUNNO_INKLING2_DRAFT_CONFIDENCE UNSET (setting it disables vcap).
DUNNO_INKLING2_COST_PROFILE=sm120
DUNNO_INKLING2_SHARED_COSTS=1
DUNNO_INKLING2_HOLD_COSTS=1
DUNNO_INKLING2_SHARED_COSTS_SPEC="1:6.85,2:7.54,3:8.23,4:8.98,5:9.42,6:10.27,7:10.75,8:11.22,10:12.40,12:13.09,16:15.40,20:16.82,24:18.20,28:19.53,32:21.10,36:22.60,48:26.80,64:32.40"
DUNNO_INKLING2_HOLD_COSTS_SPEC="1:0.70,2:0.74,3:0.86,4:0.90,5:1.16,8:1.33"

# --- Verified SM120 Kernel & Occupancy Flags (RTX 5090 Winners) ---
DUNNO_INKLING2_SLIDING_V2=1
DUNNO_INKLING2_CONV_V2=1
DUNNO_INKLING2_QKV_V2=1
DUNNO_INKLING2_COMBINE_V2=1
DUNNO_INKLING2_PDL=0
DUNNO_NVFP4_SPLIT_DOWN=1
DUNNO_INKLING2_DFLASH_CHUNKS=32
DUNNO_QMMF_HALF_BELOW=600
DUNNO_INKLING2_PROMPT_ROWS=4096
DUNNO_INKLING2_WIDE_GRAPH_CAP=48

# --- Explicitly Disabled / Rejected Kernels ---
DUNNO_INKLING2_LOOP_V2=0
DUNNO_INKLING2_MOE_V2=0
DUNNO_INKLING2_MOE_GLUE_V2=0
DUNNO_INKLING2_EXPERTS_SM120=0
DUNNO_INKLING2_LOOP_LIN_V2=0
DUNNO_INKLING2_LOOP_DOWN_V2=0

# --- Hybrid Suffix-Lookup Speculation (0062 + 0072) ---
DUNNO_INKLING2_SUFFIX_SPEC=1
DUNNO_INKLING2_SUFFIX_MAX_DRAFT=11

# --- Native Adaptive Effort + Soft Think Landing (0079 + 0081 + 0070 + 0078; 0069 ANSWER_TEMP intentionally UNSET / uniform T=1.0) ---
# Pass `--reasoning-effort max` on the dunno CLI for DUNNO Minimal max (or `auto` for elastic effort).
DUNNO_INKLING2_ADAPTIVE_TEMPLATE_EFFORT=max
DUNNO_INKLING2_ADAPTIVE_CONF_THR=0.75
DUNNO_INKLING2_ADAPTIVE_CUE_THR=1
DUNNO_INKLING2_AUTO_THINK_LANDING=1
DUNNO_INKLING2_AUTO_ANSWER_RESERVE=4096
# Keep DUNNO_INKLING2_ANSWER_TEMP UNSET (uniform T=1.0).

# --- Optional: Persistent NVMe KV Cache Across Restarts (0063 + 0072b; OFF by default -> 0 B SSD writes) ---
# Enables ~4.9 GB/s cold restore (10.89x faster than 160K cold prefill):
# DUNNO_INKLING2_KV_DISK_DIR=/var/cache/dunno-kv
# DUNNO_INKLING2_KV_DISK_GIB=64
DUNNO_INKLING2_NVME_IO_THREADS=8
```

### Default `proxy/dunno_proxy.py` (DUNNO Minimal `max`, `210K`) Launch (RTX 5090)

```bash
export DUNNO_API_KEY="<SET_YOUR_API_KEY>"
export PROXY_MINIMAL_MODE=1
export CONTEXT_COMPACT=1
export CONTEXT_COMPACT_TOKEN_LIMIT=210000
export DUNNO_COMPACT_MIN_YIELD_CHARS=24000
export MIN_P_BV_GUARD=1
export BV_SAFE_TOP_K=64
export CONTEXT_WINDOW=262144
export PRESUBMIT_SPEC_CRITIQUE=0
export BG_DETACH_PENALTY=0
export DISABLE_STUCK_QUORUM=1
export ALLOW_ARBITER=0
export LOOP_GUARD=1

python3 proxy/dunno_proxy.py \
  --profile 5090 \
  --bind 127.0.0.1 \
  --port 8897 \
  --backend http://127.0.0.1:8899 \
  --engine-has-0079 1
```

---

## 4. Profile B — 1× RTX PRO 6000 (96 GB VRAM, SM120, 188 SMs)

- **Weights:** `Inkling-2-Mini-Derisked` + matched `Inkling-2-Mini-DFlash2` draft head (single-weight ONLY — identical weights & behavior to RTX 5090, with full-VRAM KV pool and 188-SM occupancy tuning)
- **Server CLI flag:** `--reasoning-effort max` (alongside your model/draft paths, `--port 8889`, and `--parallel 8`; `--prompt-cache-disk` OFF for `0 B` SSD writes)

### Direct `dunno` Engine `.env` (RTX PRO 6000 96 GB)

```bash
# --- Memory & Full-VRAM Shared Paged KV (96 GB VRAM) ---
# Exact verified 39/51 numerics defaults: e4m3 KV, exact BF16 attention weights, exact expert activations.
# Opt-in higher-precision KV: RING_KV_BF16=1 (40 sliding rings BF16, patch 0083) or FULL_KV_BF16=1 (8 global caches BF16).
# Lossy opt-in speed flags (ATTN_FP8, ATTN_FP8_TC, PREFILL_TC) default to 0 — see Section 6B before opting in.
DUNNO_MEMORY_RESERVE_GIB=4
DUNNO_INKLING2_SHARED_KV=1
DUNNO_INKLING2_KV_HOST_GIB=0
DUNNO_INKLING2_FULL_KV_BF16=0
DUNNO_INKLING2_RING_KV_BF16=0
DUNNO_INKLING2_ATTN_FP8=0
DUNNO_INKLING2_ATTN_FP8_TC=0
DUNNO_INKLING2_PREFILL_TC=0
DUNNO_INKLING2_PREFILL_TC_FOUROVERSIX=0
DUNNO_REASONING_FIELD=both
DUNNO_INKLING2_THINK_WARN_MAX=32768

# --- SM120 Calibrated Speculative Cost Curve (RTX PRO 6000 Measured Exact) ---
# IMPORTANT: Leave DUNNO_INKLING2_DRAFT_CONFIDENCE UNSET (setting it disables vcap).
DUNNO_INKLING2_COST_PROFILE=sm120
DUNNO_INKLING2_SHARED_COSTS_SPEC="1:10.2,2:10.98,3:11.94,4:12.40,5:13.04,6:13.68,7:14.10,8:14.68,10:15.73,12:16.75,14:17.31,16:20.21,20:21.74,24:23.03,28:24.49,32:25.72,36:27.93,40:29.45,48:33.0,64:40.0"
DUNNO_INKLING2_HOLD_COSTS_SPEC="1:0.83,2:0.85,3:0.94,4:0.96,5:1.22,8:1.23"

# --- Verified SM120 Kernel & Occupancy Flags (RTX PRO 6000 Winners) ---
DUNNO_INKLING2_SLIDING_V2=1
DUNNO_INKLING2_CONV_V2=1
DUNNO_INKLING2_QKV_V2=1
DUNNO_INKLING2_COMBINE_V2=1
DUNNO_INKLING2_PDL=1
DUNNO_INKLING2_DFLASH_CHUNKS=32
DUNNO_QMMF_HALF_BELOW=600
DUNNO_INKLING2_PROMPT_ROWS=8192
DUNNO_INKLING2_WIDE_GRAPH_CAP=48

# --- Explicitly Disabled / Rejected Kernels ---
DUNNO_INKLING2_LOOP_V2=0
DUNNO_INKLING2_MOE_V2=0
DUNNO_INKLING2_MOE_GLUE_V2=0
DUNNO_INKLING2_EXPERTS_SM120=0
DUNNO_INKLING2_LOOP_LIN_V2=0
DUNNO_INKLING2_LOOP_DOWN_V2=0

# --- Hybrid Suffix-Lookup Speculation (0062 + 0072) ---
DUNNO_INKLING2_SUFFIX_SPEC=1
DUNNO_INKLING2_SUFFIX_MAX_DRAFT=15

# --- Native Adaptive Effort + Soft Think Landing (0079 + 0081 + 0070 + 0078; 0069 ANSWER_TEMP intentionally UNSET / uniform T=1.0) ---
# Pass `--reasoning-effort max` on the dunno CLI for DUNNO Minimal max (or `auto` for elastic effort).
DUNNO_INKLING2_ADAPTIVE_TEMPLATE_EFFORT=max
DUNNO_INKLING2_ADAPTIVE_CONF_THR=0.75
DUNNO_INKLING2_ADAPTIVE_CUE_THR=1
DUNNO_INKLING2_AUTO_THINK_LANDING=1
DUNNO_INKLING2_AUTO_ANSWER_RESERVE=4096
# Keep DUNNO_INKLING2_ANSWER_TEMP UNSET (uniform T=1.0).

# --- Optional: Persistent NVMe KV Cache Across Restarts (0063 + 0072b; OFF by default -> 0 B SSD writes) ---
# Uncomment if local NVMe persistence is desired:
# DUNNO_INKLING2_KV_DISK_DIR=/var/cache/dunno-kv
# DUNNO_INKLING2_KV_DISK_GIB=64
DUNNO_INKLING2_NVME_IO_THREADS=8
```

### Default `proxy/dunno_proxy.py` (DUNNO Minimal `max`, `210K`) Launch (RTX PRO 6000 — Single-Weight)

```bash
export DUNNO_API_KEY="<SET_YOUR_API_KEY>"
export PROXY_MINIMAL_MODE=1
export CONTEXT_COMPACT=1
export CONTEXT_COMPACT_TOKEN_LIMIT=210000
export DUNNO_COMPACT_MIN_YIELD_CHARS=24000
export MIN_P_BV_GUARD=1
export BV_SAFE_TOP_K=64
export CONTEXT_WINDOW=262144
export PRESUBMIT_SPEC_CRITIQUE=0
export BG_DETACH_PENALTY=0
export DISABLE_STUCK_QUORUM=1
export ALLOW_ARBITER=0
export NONTOOL_FAST_RTOK_6000=4096
export LOOP_GUARD=1

python3 proxy/dunno_proxy.py \
  --profile 6000 \
  --bind 127.0.0.1 \
  --port 8888 \
  --backend http://127.0.0.1:8889 \
  --engine-has-0079 1
```

---

## 4C. Profile C — Apple Silicon Metal (128 GiB Apple Silicon, Native macOS, `0 B` SSD Writes)

See [`mac-metal/README.md`](mac-metal/README.md) and [`mac-metal/profiles/`](mac-metal/profiles/) (`inkling2-mini-derisked.env`, `cyber-frost-35b.env`, `qwen4-35b-a3b-base.env`). Launch cleanly with:

```bash
MODEL_ROOT=/path/to/models ./mac-metal/serve_metal.sh start inkling2-mini-derisked --dunno-bin /path/to/dunno
```

- `inkling2-mini-derisked.env`: `REASONING_EFFORT="max"`, `ENGINE_HAS_0079="1"`, `PROXY_MINIMAL_MODE="1"`, `CONTEXT_COMPACT_TOKEN_LIMIT="210000"`, `DUNNO_INKLING2_ANSWER_TEMP` unset, `--prompt-cache-gib 8`, `--prompt-cache-disk` OFF (`0 B` SSD writes).
- `cyber-frost-35b.env` & `qwen4-35b-a3b-base.env`: `WEIGHTS_GIB="30"` (actual `25–27 GiB` footprint), `REASONING_EFFORT="xhigh"`, `PROXY_MINIMAL_MODE="1"`, `qwen4_moe` skips implicit `logprobs=True` (zero HTTP 400 retries).

> **Note:** Leave `SECONDARY_BACKEND` / `--secondary-backend` unset so `dunno_proxy.py` runs in single-weight `Inkling-2-Mini-Derisked` mode (`dual_checkpoint_enabled=false`). Use `"model": "Inkling-2-Mini-Derisked-direct"` on any request to bypass proxy consensus and stream straight from the `dunno` engine.

---

## 5. RTX 5090 vs. RTX PRO 6000 Key Parameter Differences

| Parameter | RTX 5090 (32 GB, 170 SMs) | RTX PRO 6000 (96 GB, 188 SMs) | Reason |
|---|---|---|---|
| `DUNNO_INKLING2_KV_HOST_GIB` / `EMBED_HOST` | `38` / `1` | `0` / unset | 5090 spills cold KV & embeddings to host RAM; 6000 holds full KV in 96 GB VRAM |
| `DUNNO_INKLING2_PDL` | `0` | `1` | `PDL=1` wins `+2.5–3.4%` on 6000 (`SPLIT_DOWN=0`); interacts negatively with `SPLIT_DOWN=1` on 5090 |
| `DUNNO_NVFP4_SPLIT_DOWN` | `1` | unset (`0`) | 5090 (`170 SMs`) benefits from split-down |
| `DUNNO_INKLING2_PROMPT_ROWS` | `4096` | `8192` | `8192` yields `+9.3%` 128K prefill on 96 GB 6000 without VRAM pressure |
| `DUNNO_INKLING2_SUFFIX_MAX_DRAFT` | `11` | `15` | Optimal suffix-lookup depth calibrated per GPU |
| `--parallel` | `4` | `8` | Matches VRAM KV slot headroom |

---

## 6. Flags That MUST Remain Disabled / Unset

| Flag | Setting | Verified Reason |
|---|---|---|
| `DUNNO_INKLING2_DRAFT_CONFIDENCE` | **UNSET** | Setting it disables `vcap` and hurts speculative decode throughput on both GPUs. |
| `DUNNO_INKLING2_LOOP_V2` | `0` | `0066` regressed vs stock loop decode on SM120; defaulted OFF in `0076`. |
| `DUNNO_INKLING2_MOE_V2` | `0` | `0073` RegRing regressed `-15.1%` (5090) / `-16.3%` (6000); defaulted OFF in `0076`. |
| `DUNNO_INKLING2_MOE_GLUE_V2` | `0` | `0076` added `+1.6–3.6 ms/step`; defaulted OFF in `0077`. |
| `DUNNO_INKLING2_EXPERTS_SM120` | `0` | `0076` RingWS trailed stock by `-1.5..4.3%` on both GPUs. |
| `DUNNO_INKLING2_LOOP_LIN_V2` | `0` | `0077` regressed `-0.57%` on 6000 (`188 SMs`). |
| `DUNNO_INKLING2_LOOP_DOWN_V2` | `0` | `0077` regressed `-11.46%` on 6000 (`188 SMs`). |
| `ALLOW_ARBITER` | `0` | Uncached 3-way LLM arbiter added latency without net accuracy gain; splits resolve deterministically in `0.00s`. |
| `DUNNO_INKLING2_ANSWER_TEMP` | **UNSET** | `0069` two-phase greedy answer temp is OFF by default in DUNNO Minimal (`max`) so thinking and answer share uniform `T=1.0`. |
| `DUNNO_INKLING2_KV_DISK_DIR` / `--prompt-cache-disk` | **UNSET / OFF** | Keeps inference SSD writes at `0 B` by default (opt-in only if cold-restart NVMe persistence is explicitly needed). |
| `DUNNO_INKLING2_OP_PROFILE` / `*_TRACE` / `*_CHECK` | **UNSET** | Diagnostic / parity-check hooks only; keep unset in production. |

---

## 6B. Numerics Provenance & Opt-In Precision / Lossy Speed Profiles

All shipped CUDA defaults (`rtx5090/`, `rtx6000/`, `colab/dunno_colab_g4.sh`) are strictly aligned to the **exact verified `39/51` SWE-bench Pro V2 numerics** (`--kv-cache fp8`, `DUNNO_INKLING2_FULL_KV_BF16=0`, `DUNNO_INKLING2_RING_KV_BF16=0`, `DUNNO_INKLING2_ATTN_FP8=0`, `DUNNO_INKLING2_ATTN_FP8_TC=0`, `DUNNO_INKLING2_PREFILL_TC=0`), which preserve **exact BF16 attention weights** and **exact expert activations** with e4m3 KV across all 48 visits.

| Profile | Key Flags | KV Precision | Attention Weights | Expert Activations | Cost / Gate |
|---|---|---|---|---|---|
| **Verified `39/51` Exact Default (`A`)** | `FULL_KV_BF16=0`, `RING_KV_BF16=0`, `ATTN_FP8=0`, `ATTN_FP8_TC=0`, `PREFILL_TC=0` | e4m3 on all 48 visits | **Exact BF16** | **Exact BF16** | Shipped default across 5090, 6000 & Colab G4 |
| **Opt-in BF16 Sliding Rings (`0083`)** | `DUNNO_INKLING2_RING_KV_BF16=1` | 40 sliding rings **BF16**, 8 global e4m3 | **Exact BF16** | **Exact BF16** | **`+86 MB`/slot** (`PROMPT_RING=1`); removes 40/48 KV quant sites at ~2% of `FULL_KV_BF16` cost |
| **Opt-in BF16 Global KV (`B`)** | `DUNNO_INKLING2_FULL_KV_BF16=1` (optional `+ RING_KV_BF16=1`) | 8 global **BF16** (+ optional 40 rings BF16) | **Exact BF16** | **Exact BF16** | `+4.16 GB`/slot at 262K (`FULL_KV_BF16=1`) |
| **Opt-in Lossy Speed Profile (`C`)** | `DUNNO_INKLING2_ATTN_FP8=1`, `DUNNO_INKLING2_ATTN_FP8_TC=1`, `DUNNO_INKLING2_PREFILL_TC=1` | e4m3 / BF16 | **Lossy** per-tensor FP8 copies (BF16 originals freed) | **Lossy** W4A4 prefill (`amax/6` default; set `DUNNO_INKLING2_PREFILL_TC_FOUROVERSIX=1` with `0083` for checkpoint-declared `fouroversix_mae`) | **NEVER a silent default** — gate against `R` / `A` with `benchmarks/verify_numerics_kl.py` first |

> **Lossy Opt-In Policy:** Engine source explicitly labels `ATTN_FP8` `"lossy, opt-in"` (`mini_model.zig`), and `PREFILL_TC=1` quantizes prompt expert activations to W4A4 (naive `amax/6` unless `DUNNO_INKLING2_PREFILL_TC_FOUROVERSIX=1` is enabled with patch `0083`). Never enable these silently in default profiles; verify with `python3 benchmarks/verify_numerics_kl.py` (pass criterion vs all-BF16 reference `R`: median first-token KL `< 1e-3` nats and `≥ 10/12` 16-token greedy prefix match).

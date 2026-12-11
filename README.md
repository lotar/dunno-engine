# inkling-2-mini-rtx

**Turn a single NVIDIA RTX 5090 (32 GB), RTX PRO 6000 Blackwell (96 GB), Google Colab G4, or Apple Silicon Mac (Metal 4) into a fast, crash-free local coding powerhouse running Inkling-2-Mini at full 262K context — with `0 B` inference SSD writes by default.**

`inkling-2-mini-rtx` (**Release [`1.0.0`](./VERSION)** — see [`VERSIONING.md`](./VERSIONING.md)) is a complete open-source inference recipe built around our verified winning default **`4-fixed Minimal max`** (**TensorFold `v6p.1-r2`** CUDA/Metal engine patches `0054`–`0081` excluding rejected `0064` + **`unified_proxy_v6.py` `v6.4.1` Minimal 210K** (`PROXY_MINIMAL_MODE=1`, `CONTEXT_COMPACT_TOKEN_LIMIT=210000`, `PRESUBMIT_SPEC_CRITIQUE=0`, `BG_DETACH_PENALTY=0`, `DISABLE_STUCK_QUORUM=1`) + **`0069` OFF** (uniform `T=1.0`) + **`REASONING_EFFORT=max`** + **`--prompt-cache-disk` OFF**) for **single-weight `Inkling-2-Mini-Derisked`** (`17.6B` total / `5.4B` active NVFP4 looped MoE, 262,144-token context, DFlash2 + Suffix-Lookup hybrid speculative decoding) plus multi-model Metal support (`Qwen4-35B-A3B` / `Cyber-Frost-35B`).

> **Built On / Credits:** Standing on the shoulders of open-source giants —
> **[Ash](https://github.com/ashhart)** ([@ashxhart](https://x.com/ashxhart)) — original creator & author of [**TensorFold**](https://github.com/ashhart/TensorFold) ·
> **[Mia (`MiaAI-Lab`)](https://github.com/MiaAI-Lab)** ([@MiaAI_lab](https://x.com/MiaAI_lab)) — original author of the [**Inkling-2-Mini RTX TensorFold recipe**](https://github.com/MiaAI-Lab/Inkling-2-Mini-RTX-PRO-6000-TensorFold) (`v1`–`v3.5`, patches `0001`–`0050`) and the [`local-coding-eval`](https://github.com/MiaAI-Lab/local-coding-eval) benchmark ·
> **[Blackfrost-AI](https://github.com/Blackfrost-AI/Blackfrost-Benchmarks)** ([@Blackfrost_SI](https://x.com/Blackfrost_SI)) — `Inkling-2-Mini-Derisked` weights and independent SWE-bench replication ·
> **[Thinking Machines Lab](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** (`Inkling-2-Mini` base model) & **[Inco AI](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)** (`Inkling-2-Mini-DFlash2` drafter).

![1x RTX 5090 (32 GB) Beats Claude Sonnet 5.5 on SWE-bench Pro V2 HARD-51](docs/assets/rtx5090-hard51-vs-sonnet55.png)

### Headline Verified Results (Release `1.0.0` — `4-fixed Minimal max`: `v6p.1-r2` + `unified_proxy_v6.4.1`)

**Single-weight `Inkling-2-Mini-Derisked` ONLY** across **1× RTX 5090 (32 GB)**, **1× RTX PRO 6000 (96 GB) / Colab G4**, and **Apple Silicon M5 Max Metal** — full tables, telemetry, disclosures, reproduction commands, and rejected optimizations are documented in **[`BENCHMARKS.md`](BENCHMARKS.md)**, **[`RECOMMENDED_ENV.md`](RECOMMENDED_ENV.md)**, and **[`VERSIONING.md`](VERSIONING.md)**:

- **NEW SWE-bench Pro V2 `HARD-51` Record (`4-fixed Minimal max`, Fresh-Sandbox `PatchReplayAgent`):**
  - **`39 / 51 (76.47%)`** (**`39 / 49 = 79.59%`** solvable\*; **`14 / 15 = 93.3%`** on Stratified-15; **`51 / 51`** shared=fresh parity; **`0`** infra fails; **`96.14%`** KV cache hit).
  - *Mandatory disclosure:* Run with `command_timeout=300s` (Disclosed Track-2 default; pass `COMMAND_TIMEOUT=60` in `swebench/run_inkling_swebench.sh` for strict Track-1 stock parity) and `210K` watermark-quantized stale-reasoning compaction vs. Scale V2 **Claude Sonnet 5.5 `xhigh` (`36/51 = 70.59%`, stock `60s` timeout)**. \*The 2 excluded upstream-unsolvable tasks in `39/49` are `teleport-7744f72c` and `flipt-c188284f` (uncached Go modules in stock `no-network` containers).
- **Apple Silicon M5 Max Metal 3-Way Gate M1 (Serial Consensus Mode `PROXY_MINIMAL_MODE=0`, `0 B` SSD writes):**
  - **`Inkling-2-Mini-Derisked`** (`v6p` Metal `019f12efd` + `--drafter` DFlash2 + `v6.4` `auto`, `PROXY_MINIMAL_MODE=0`): **`70 / 72 (97.22%)`** General-72 (`46/48` + **`24 / 24 = 100%`** unseen-24); Mia `CORE6` `4/6` (`31/38 = 81.6%` total; **`4/5 = 31/32 = 96.9%`** agentic-5, `0/6` single-shot `ss_be_cron_parser`).
  - **`Qwen4-35B-A3B-NVFP4` (Base)** (`v6p` Metal `019f12efd` + native `--mtp-drafts 1` + `v6.4.1` `xhigh`, `PROXY_MINIMAL_MODE=0`): **`71 / 72 (98.61%)`** General-72 (`48/48` + `23/24`); Mia `CORE6` `2/6` (`33/38 = 86.8%` total; `2/5 = 29/32 = 90.6%` agentic-5).
  - **`Cyber-Frost-35B-NVFP4`** (Metal `05a87be94` + `--drafter` **`DFlash2`** + `v6.4` `xhigh`, `PROXY_MINIMAL_MODE=0`): **`68 / 72 (94.44%)`** General-72 (`45/48` + `23/24`); Mia `CORE6` `2/6` (`29/38 = 76.3%` total; `2/5 = 29/32 = 90.6%` agentic-5).
  - *Release `1.0.0` Metal note:* The `1.0.0` (`v6p.1` `0dd1753d4`) Metal binary has passed live M5 Max smoke verification (`60.7 tok/s`, `99.28%` post-wrap KV hit, `0 B` SSD writes) and has not yet re-run full Gate M1.
- **Pure `v6p` / `v6p.1` SM120 Engine Speed & Stability (100% `temp=0.0` SHA-256 bit-exact):**
  - **`321.1 tok/s`** `n=1` decode on RTX 5090 (**`+39.0%`** vs `v6h`), **`450–466 tok/s`** `n=2` agg. (**`+47.6%`** vs stock TF `v3.5`), **`597.5 tok/s`** `n=4` agg. on RTX PRO 6000 (**`+23.6%`** vs `v6g`).
  - **`446 tok/s` mean / `630 tok/s` peak** on codebase edits with Hybrid Suffix-Lookup + DFlash2 (`+40.7%` on 5090; `394 / 554 tok/s` `+36.7%` on 6000).
  - **`10.89×` faster 160K cold KV restore** from persistent NVMe cache (`1.086s` TTFT / `4.9 GB/s` vs `11.82s` cold prefill, `100%` SHA-256 bit-exact).
  - **`99.97%` live `auto ↔ max` KV prefix invariance** (`0079`), **`0` `GraphNotPermitted`** crashes (`0075`), and **`2,875 / 2,875`** passing Zig unit tests (`0080`).
- **Third-Party Mia [`local-coding-eval`](https://github.com/MiaAI-Lab/local-coding-eval) (`CORE6` & Full `Suite 12`):**
  - **RTX PRO 6000 `v6p` Direct (`auto`, ZERO proxy):** **`5/6` (`37/38 = 97.4%`, `37/37` unambiguous — tying Claude Sonnet 5.5 `high`) in `16.4m`** (`5.44×` faster than Mia `v6h` `medium` `89.5m`, `11.89×` faster than `v6h` `xhigh` `195.4m`, `2.07×` faster than Mia stock `medium` `34.1m`).
  - **RTX PRO 6000 `v6p + unified_proxy_v6.2` (`auto`):** **`5/6` (`37/38 = 97.4%`) in `22.4m`** (`4.00×` faster than `v6h` `medium`); Full Suite 12 **`10/12` (`54/56 = 96.4%`) in `48.8m`** (`91.6%` KV hit).
  - **RTX 5090 `v6p` Direct (`auto`, ZERO proxy):** `CORE6` **`30/38 (78.9%)` in `12.1m`** (`7.39×` faster than `v6h` `medium`; `100%` `22/22` Agentic Backend in `8.5m`); Full Suite 12 **`8/12` (`47/56 = 83.9%`) in `21.4m`**.
  - **RTX 5090 `v6p + unified_proxy_v6.2` (`auto`):** `CORE6` **`4/6` (`36/38 = 94.7%`) in `17.2m`** (`5.21×` faster than `v6h` `medium`, `1.33` calls/req, `0/76` truncations, `0` arbiters).
- **General-72 (`eval_general_48` + unseen `eval_unseen_24`, RTX 5090 `auto`):** **`69/72 (95.8%)`** with `unified_proxy_v6` (including **`23/24 = 95.8%`** brand-new unseen); `56/72 (77.8%)` Direct in `13.9m`.
- **Zero-Leakage SWE-bench Pro V2 `Disjoint-Val24` (`0%` HARD-51 overlap, 11/11 repos, fresh-sandbox):** **`21/24 (87.5%)`** (`10/12` RTX 5090 + `11/12` RTX PRO 6000, `0` exceptions).
- **SWE-bench Pro V2 `HARD-51` (Fresh-Sandbox `PatchReplayAgent`):**
  - **Pure `v6p` Direct (`auto`, ZERO proxy, `1.008` calls/req):** **`35/51 (68.63%)`** (`20/26 = 76.92%` RTX 5090 at `272.3 tok/s` med decode / `209 ms` TTFT / `98.37%` KV hit + `15/25 = 60.00%` RTX PRO 6000; `51/51` shared=fresh parity, `0` exceptions, `0` `GraphNotPermitted`; **`854.3s` med trial wall = `-36.6%` faster vs `v6p` v1 & `-13.3%` faster vs `v6o`**) — beats Stock TF `v3.5` (`34/51`), within `1` task of Scale V2 **Claude Sonnet 5.5 `xhigh` (`36/51`)** with ZERO proxy overhead, **`+8`** ahead of Haiku 5.5 (`27/51`), and **`+2` (`19/24` vs `17/24`)** ahead of `v6.2` `pass@1` on the 24-task overlap.
  - **Prior verified baselines:** **`37/51 (72.55%)`** (`v6g`), **`36/51 (70.59%)`** (`v6o`, `+36–41%` live decode, `0` crashes), and **`36/51 (70.59%)`** (`v6p` v1).

---

## Quick Start — Pick Your GPU

### Prerequisites

- **GPU:** NVIDIA Blackwell (`sm_120`) — **RTX 5090 (32 GB)** (64 GB+ system RAM recommended for 38 GiB pinned host KV spill; reduce `KV_HOST_GIB` to `16`–`24` on 32 GB hosts) or **RTX PRO 6000 Blackwell (96 GB)** (all-VRAM, `KV_HOST_GIB=0`).
- **Software:** NVIDIA Driver + CUDA `12.8+`, Docker with [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), and Python `3.10+` (standard library only for proxies & tests).
- **Single-Weight Model & Speculative Drafter** (downloaded from Hugging Face, mounted read-only):

```bash
# Install Hugging Face CLI if needed: pip install -U "huggingface_hub[cli]"
mkdir -p ./models

# Recommended single-weight default for BOTH RTX 5090 (32 GB) and RTX PRO 6000 (96 GB):
hf download Blackfrost-AI/Inkling-2-Mini-Derisked --local-dir ./models/Inkling-2-Mini-Derisked

# Required: DFlash2 block-diffusion speculative drafter (Apache-2.0)
hf download incoai/Inkling-2-Mini-DFlash2         --local-dir ./models/Inkling-2-Mini-DFlash2
```

### Step 1 — Build the `TensorFold 1.0.0` (`v6p.1`) Container Image

Builds `tensorfold-inkling2:1.0.0` (derived from root [`VERSION`](./VERSION)) by compiling TensorFold with MiaAI-Lab's `v3.5` foundation (`0001`–`0050`), our `v6h` base (`0054`–`0061`), and all 19 ordered `v6p.1` patches (`patches/0062`–`0081`, excluding rejected `0064`; verified against [`patches/SHA256SUMS.txt`](patches/SHA256SUMS.txt)) plus portable `x86_64_v3` `libtfgrammar.so` / codecs and automated `0-zmm` & `GLIBC<=2.34` gates on portable builds:

```bash
# Native SM120 build on your RTX 5090 / RTX PRO 6000 host -> tensorfold-inkling2:1.0.0
./scripts/build_v6p1.sh

# Portable build (x86_64_v3, glibc<=2.34) + tarball export -> tensorfold-sm120-1.0.0.tar.gz
./scripts/build_v6p1.sh --cpu x86_64_v3 --export-tarball colab/cache/tensorfold-sm120-1.0.0.tar.gz
```

### Step 2A — Launch on RTX 5090 (32 GB) — Proxy Mode (Default)

Starts **`TensorFold v6p.1` (`max`, `0069` OFF)** internally behind **Unified Proxy `v6.4.1` (`PROXY_MINIMAL_MODE=1`, `210K` compaction)**, exposing a single production endpoint at `http://127.0.0.1:8897/v1`:

```bash
cd rtx5090
cp .env.example .env
# Edit .env: set MODEL_DIR, DRAFTER_DIR, and TENSORFOLD_API_KEY (e.g. `openssl rand -hex 24`)
docker compose up -d
docker compose logs -f
```

### Step 2B — Launch on RTX PRO 6000 (96 GB) — Proxy Mode (Default)

Starts **`TensorFold v6p.1` (`max`, `0069` OFF)** internally behind **Unified Proxy `v6.4.1` (`PROXY_MINIMAL_MODE=1`, `210K` compaction)**, exposing a single production endpoint at `http://127.0.0.1:8888/v1`:

```bash
cd rtx6000
cp .env.example .env
# Edit .env: set MODEL_DIR, DRAFTER_DIR, and TENSORFOLD_API_KEY (e.g. `openssl rand -hex 24`)
docker compose up -d
docker compose logs -f
```

### Step 2C — Launch on Apple Silicon Mac (Metal 4, Native macOS, `0 B` SSD Writes)

Starts **`tensorfold-native` (`v6p.1-r2` Metal)** on `:8890` + **Unified Proxy `v6.4.1`** on `:8891` (`PROXY_MINIMAL_MODE=1`, `210K` compaction, `--prompt-cache-disk` OFF):

```bash
./mac-metal/serve_metal.sh start inkling2-mini-derisked --tf-bin /path/to/tensorfold-native
./mac-metal/serve_metal.sh health
```

*(See [`mac-metal/README.md`](mac-metal/README.md) for `cyber-frost-35b` and `qwen4-35b-a3b-base` profiles and `HOST_RAM_RULES` preflight details.)*

### Optional — Direct Mode or Full Multi-Sample Consensus Mode (`PROXY_MINIMAL_MODE=0`)

- **Direct Mode (engine only, zero proxy):** `docker compose -f docker-compose.yml -f docker-compose.direct.yml up -d tensorfold` (or pass `"model": "Inkling-2-Mini-Derisked-direct"` per request).
- **Opt-in Consensus Mode:** set `PROXY_MINIMAL_MODE=0` in `.env` (or pass `--consensus-mode` to `unified_proxy_v6.py`) to enable full 4-tier Quorum-2 semantic bash consensus and `run_python` verification.

> **Configuration Details:** See [`RECOMMENDED_ENV.md`](RECOMMENDED_ENV.md) for bare-metal `.env` blocks, exact SM120 cost curves, RTX 5090 vs. RTX PRO 6000 vs. Apple Silicon Metal differences, and flags that must remain disabled/unset.

### Step 3 — Verify Everything

```bash
# 1. Verify SHA-256 checksums of all 19 v6p.1 patches
(cd patches && sha256sum -c SHA256SUMS.txt)

# 2. Offline Python unit tests (Unified Proxy v6.4.1: 128 tests, Metal preflight: 6 tests, SWE-bench runner & legacy proxies)
python3 -B -I proxy/test_unified_proxy_v6.py
python3 -B -I proxy/test_verify_proxy_v34.py
python3 -B -I proxy/test_proxies.py
python3 -B -I mac-metal/test_preflight_mac_mem.py
python3 -B -I swebench/test_run_inkling_swebench.py
python3 -B swebench/test_verify_regrade.py

# 3. Live 6-gate E2E verifier against your running Proxy Mode stack (5090: :8897, 6000: :8888, Metal: :8891)
TENSORFOLD_API_KEY="$TENSORFOLD_API_KEY" \
  BASE_URL="http://127.0.0.1:8897" \
  MODEL="Inkling-2-Mini-Derisked" \
  python3 colab/e2e_verify_v6g.py
```

### Step 4 — Connect Any OpenAI-Compatible Client

Point **Claude Code**, **Pi**, **Codex**, **mini-swe-agent**, **OpenHands**, or `curl` at your Proxy Mode endpoint (`http://127.0.0.1:8897/v1` on RTX 5090 or `http://127.0.0.1:8888/v1` on RTX PRO 6000) with model `Inkling-2-Mini-Derisked`:

```bash
curl -s http://127.0.0.1:8897/v1/chat/completions \
  -H "Authorization: Bearer $TENSORFOLD_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Inkling-2-Mini-Derisked",
    "reasoning_effort": "max",
    "messages": [{"role": "user", "content": "Write a concise Python LRU cache with TTL support."}],
    "temperature": 1.0,
    "top_p": 1.0,
    "max_tokens": 4096
  }' | jq -r '.choices[0].message.content'
```

---

## Architecture — What `v6p.1` + `unified_proxy_v6.4.1` Add

```text
OpenAI Clients (Claude Code / Pi / Codex / mini-swe-agent / OpenHands / curl)
   │
   ▼  Default Proxy Mode (:8897 on 5090 / :8888 on 6000 / :8891 on Apple Silicon Metal)
proxy/unified_proxy_v6.py (v6.4.1 — PROXY_MINIMAL_MODE=1 default, PROXY_MINIMAL_MODE=0 opt-in consensus)
   │  • Default 4-fixed Minimal max: 1-stream transparent pass-through + 210K watermark-quantized
   │    stale-reasoning compaction (preserving msgs[0] & msgs[first_user_idx]) + telemetry
   │  • Opt-in Consensus Mode (PROXY_MINIMAL_MODE=0): KV-prefix-safe 4-tier routing, anti-loop escape,
   │    Quorum-2 bash consensus, ALLOW_ARBITER=0, multi-model BackendCapabilities (inkling2 + qwen4_moe)
   │
   ▼  Internal Docker Network / Localhost (:8899 on 5090 / :8889 on 6000 / :8890 on Metal)
TensorFold v6p.1-r2 Engine (CUDA SM120 + Apple Silicon Metal 4)
      • Single-weight Inkling-2-Mini-Derisked + DFlash2 + Suffix-Lookup Hybrid Spec (0062+0072)
      • Clean 0055/0079 auto KV prefix hygiene + chosen-token NLL (0081) + Soft Landing (0070+0078)
      • Uniform T=1.0 (0069 ANSWER_TEMP OFF) + --prompt-cache-disk OFF default (0 B inference SSD writes)
      • SM120 SLIDING_V2 / CONV_V2 / QKV_V2 / COMBINE_V2 + Self-Healing Graph Cache (0075) + BF16 Full-Attn KV (0058)
```

See [`patches/PATCH_ORDER.txt`](patches/PATCH_ORDER.txt) for the full ordered patch table (`0062`–`0081`), [`BENCHMARKS.md`](BENCHMARKS.md) for all verified numbers and rejected experiments, and [`CHANGELOG.md`](CHANGELOG.md) for release history.

---

## Security & Threat Model

- **Localhost-only by default + constant-time auth:** Both Docker Compose stacks bind ports strictly to `127.0.0.1`, and both engine and proxies enforce constant-time Bearer token verification against `TENSORFOLD_API_KEY`.
- **`run_python` execution surface:** For non-tool requests (`<40K` chars), `unified_proxy_v6.py` can execute LLM-generated Python via `run_python` (`NONTOOL_PY_TOOL=1` by default, with `15s` timeout). Set `NONTOOL_PY_TOOL=0` to disable Python execution entirely.
- **Isolation guidance:** For untrusted prompts or shared networks, **always** run the proxy inside the provided Docker Compose containers ([`rtx5090/`](rtx5090/) or [`rtx6000/`](rtx6000/)) rather than bare-metal host Python, and **never** bind `0.0.0.0` without strong `TENSORFOLD_API_KEY` authentication plus container/network isolation.

---

## Repository Layout

```text
inkling-2-mini-rtx/
├── VERSION                      # Single-source SemVer (1.0.0) driving tags, Docker image, tarball & proxy /health
├── VERSIONING.md                # Permanent SemVer 2.0.0 policy, artifact derivation & release checklist
├── README.md                    # Overview & Quick Start (Release 1.0.0: 4-fixed Minimal max)
├── BENCHMARKS.md                # Full verified speed, Mia Suite 12, General-72, Disjoint-Val24, HARD-51 & Metal Gate M1 proofs
├── RECOMMENDED_ENV.md           # Copy-pasteable single-weight Derisked .env configs (5090, 6000 & Metal)
├── CHANGELOG.md                 # Release history (v6g -> v6h -> v6p -> 1.0.0)
├── rtx5090/
│   ├── docker-compose.yml       # Default 1x RTX 5090 (32 GB) Proxy Mode (:8897 only; engine internal)
│   ├── docker-compose.direct.yml # Optional Direct Mode override (:8899 engine only, no proxy)
│   └── .env.example             # Ready-to-copy single-weight Derisked env template
├── rtx6000/
│   ├── docker-compose.yml       # Default 1x RTX PRO 6000 (96 GB) Proxy Mode (:8888 only; engine internal)
│   ├── docker-compose.direct.yml # Optional Direct Mode override (:8889 engine only, no proxy)
│   └── .env.example             # Ready-to-copy single-weight Derisked env template
├── scripts/
│   ├── build_v6p1.sh            # Reproducible Release 1.0.0 (v6p.1) builder (0001..0050 + 0054..0081 + portable 0-zmm/GLIBC<=2.34 gates)
│   ├── build_v6p.sh             # Legacy TensorFold v6p image builder
│   └── build_v6h.sh             # Legacy TensorFold v6h image builder
├── patches/
│   ├── PATCH_ORDER.txt          # Exact sequential apply order for the 19 v6p.1 patches (0062..0081, excl. 0064)
│   ├── SHA256SUMS.txt           # SHA-256 verification manifest for all 19 v6p.1 patches + PATCH_ORDER.txt
│   ├── 0054..0061-*.patch       # v6h Shared-KV, Paged Host KV, BF16 Full-Attn, Async DMA, SM120 cost curves
│   └── 0062..0081-*.patch       # 19 v6p.1 patches (Suffix spec, NVMe KV, SM120 kernels, 0075 graph fix, 0079 auto, 0081 KV/NLL hygiene)
├── proxy/
│   ├── unified_proxy_v6.py      # Unified Proxy v6.4.1 (5090, 6000, colab & mac-metal; Minimal 210K default + opt-in consensus)
│   ├── test_unified_proxy_v6.py # 128 offline unit & E2E tests for unified_proxy_v6.py
│   ├── verify_proxy_v34.py      # Lightweight single-backend fallback proxy (v3.4 resilience)
│   ├── test_verify_proxy_v34.py # 16 offline unit & E2E tests for verify_proxy_v34.py
│   ├── consensus_v5_proxy.py    # Legacy v5.5 proxy (retained for reference)
│   ├── verify_proxy.py          # Legacy v3.3 proxy (retained for reference)
│   └── test_proxies.py          # 14 offline unit tests for legacy v5.5/v3.3 proxies
├── mac-metal/                   # Native Apple Silicon Metal 4 stack (serve_metal.sh, HOST_RAM_RULES preflight, 3 profiles)
├── benchmarks/
│   ├── bench_suite.py           # 7-test reproducible suite (KV, prefill, decode, DeepConf, needles, cliff)
│   └── test_overflow_265k.py    # >262K hard context-cliff compaction resilience test
├── colab/                       # Colab G4 (RTX PRO 6000) v6p.1 launch, A/B switcher & 6-gate E2E verifier
├── swebench/                    # Stock-parity mini-swe-agent runner (COMMAND_TIMEOUT=300 default / 60 stock), try/finally patch & re-grade tools
├── docs/assets/                 # Verified benchmark charts
├── LICENSE                      # Apache License 2.0
├── NOTICE                       # Upstream & third-party license notices
└── CREDITS.md                   # Full attribution roll
```

---

## Credits & License

This recipe builds directly on the foundational open-source work of:

- **Ash** ([GitHub `@ashhart`](https://github.com/ashhart) · [X `@ashxhart`](https://x.com/ashxhart)) — original creator & author of [**TensorFold**](https://github.com/ashhart/TensorFold) (`tensorfold-native`), the Zig/CUDA inference engine at the heart of this stack.
- **Mia (`MiaAI-Lab`)** ([GitHub `MiaAI-Lab`](https://github.com/MiaAI-Lab) · [X `@MiaAI_lab`](https://x.com/MiaAI_lab)) — original author of the [**Inkling-2-Mini RTX PRO 6000**](https://github.com/MiaAI-Lab/Inkling-2-Mini-RTX-PRO-6000-TensorFold) and [**DGX Spark**](https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold) TensorFold recipes (`v1`–`v3.5`, patches `0001`–`0050`) and [`local-coding-eval`](https://github.com/MiaAI-Lab/local-coding-eval).
- **Blackfrost-AI** ([GitHub `Blackfrost-AI`](https://github.com/Blackfrost-AI/Blackfrost-Benchmarks) · [X `@Blackfrost_SI`](https://x.com/Blackfrost_SI)) — [`Inkling-2-Mini-Derisked`](https://huggingface.co/Blackfrost-AI/Inkling-2-Mini-Derisked) weights and independent SWE-bench Pro V2 SGLang replication.
- **Thinking Machines Lab** ([`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)) — base Inkling-2-Mini looped MoE model, & **Inco AI** ([`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)) — Apache-2.0 DFlash2 block-diffusion speculative drafter.

All patches (`0054`–`0081`), OpenAI proxies, Docker Compose recipes, Metal scripts, benchmarks, and documentation in this repository are licensed under the **Apache License 2.0** ([`LICENSE`](LICENSE)).

Model weights and speculative drafters are **not** included in this repository and remain subject to their respective upstream licenses (Thinking Machines Lab Apache-2.0 + Model Acceptable Use Policy, Blackfrost-AI derivative terms, and Inco AI Apache-2.0). See [`NOTICE`](NOTICE) and [`CREDITS.md`](CREDITS.md) for complete third-party notices and acknowledgments.

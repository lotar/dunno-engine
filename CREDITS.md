# Credits & Upstream Attribution

**DUNNO** (**Deep Unified Neural Network Optimizer**) is proudly built upon and forks **[TensorFold](https://github.com/ashhart/TensorFold)** by **Ash Hart** and the TensorFold contributors, alongside **[Mia (`MiaAI-Lab`)](https://github.com/MiaAI-Lab)**'s Blackwell (`sm_120`) patch foundation and a remarkable open-source ecosystem of kernel engineers, model creators, benchmark maintainers, and researchers.

**License boundary** (identical to [`NOTICE`](NOTICE) and [`LICENSE-MITNC`](LICENSE-MITNC)):
- **Apache License 2.0** ([`LICENSE`](LICENSE)): upstream TensorFold (Apache-2.0; pre-`0.6.0` code retains MIT) and MiaAI-Lab (`0001`–`0050`) keep their original licenses; DUNNO's contributions committed before December 19, 2026 (CUDA `0054`–`0085` excluding omitted `0064`, Metal `0001`–`0004`, OpenAI-compatible DUNNO Proxy `proxy/dunno_proxy.py`, Docker/Compose & Metal launch stacks, Colab controller, benchmark suites, and documentation) and external community PRs (unless a contributor explicitly marks otherwise under Apache-2.0 §5) are Apache-2.0.
- **MIT (third-party components, never relicensed):** `jesdga95/basalt`-derived `zig/src/families/inkling2/mini_hotvocab32.zig`, `knapcio`, `tonyd2wild`, `blaesus` / `pico`, `mini-swe-agent` (`swebench/mini_local.yaml`), and Scale AI (`swebench/host_mini_swe_try_finally.patch`) keep their MIT copyright and permission notices (reproduced verbatim in [`NOTICE`](NOTICE) §8).
- **[`MITNC-1.0`](LICENSE-MITNC):** new original contributions authored by Mladen Lotar from December 19, 2026 onward (the `v1.1.0` original modules in CUDA `0086`–`0087` and Metal `0005`–`0006`, the `v1.2.0` original `--kv-compress` / `--horizon-kv` modules in unified-tree `patches/metal/0007`–`0011`, new `v1.1.0` / `v1.2.0` docs/benchmarks, and files marked `SPDX-License-Identifier: LicenseRef-MITNC-1.0`), plus external community contributions explicitly designated `MITNC-1.0` by their author under Apache-2.0 §5 (currently PR [#12](https://github.com/lotar/dunno-engine/pull/12)'s `test_151_canonicalize_tools_key_order_when_list_order_matches` in `proxy/test_dunno_proxy.py`, Copyright (c) 2026 `@KGoldenboy`, while surrounding proxy code stays Apache-2.0), explicitly excluding quoted upstream diff context, inherited portions of mixed/refactored upstream helpers (e.g. `dflash_glue.cuh`), Apache-2.0 external community PRs, and all third-party MIT components above.

See [`NOTICE`](NOTICE) for complete third-party legal notices.

---

## 1. Foundational Upstream Projects & Authors

- **[TensorFold](https://github.com/ashhart/TensorFold)** — created by **Ash Hart** ([GitHub `@ashhart`](https://github.com/ashhart) · [X `@ashxhart`](https://x.com/ashxhart)) and the TensorFold contributors (Apache-2.0; pre-`0.6.0` retains MIT). The Zig/CUDA/Metal inference engine, lane scheduler, drafter interface, and model family architecture at the core of DUNNO:
  - **CUDA SM120 Fork Base:** **[Jürgen Schmied (`@jschmied`)](https://github.com/jschmied)** — `jschmied/TensorFold` PR [#4441](https://github.com/ashhart/TensorFold/pull/4441) ("C4" Inkling-2-Mini CUDA engine, pinned commit `dc2ca8a1785df6ee5c8489ee7cd18e29cf7b4568`, TensorFold `1.3.2`), plus Mini attention shapes (#4364), NVFP4/MXFP8 core experts (#4365), lead-branch serving fixes (#4640), the QMMF & native FP8 lineage (TensorFold #126 / #242), and pipelined shared rounds (#7531).
  - **Upstream Engineering Lineage Used by DUNNO:** **Ash Hart (`@ashhart`)** — wide projection (#6547) and Qwen4 DFlash2 draft-tap gather (#7545); **[`@pmeenan`](https://github.com/pmeenan)** — MLX expert packing & direct checkpoint reads (#82); **[`@kckylechen1`](https://github.com/kckylechen1)** — Qwen4 32-lane SIMD `q4_route` router (#6663, adapted in Metal `0004`); **[`@spavlenko`](https://github.com/spavlenko)** — split residency sets (#5831); **[`@ZReich`](https://github.com/ZReich)** — TensorFold #6089 / #6533; **[`@jmpijll`](https://github.com/jmpijll)** — TensorFold #6223 / #6224.
  - **Apple Silicon Metal Fork Base:** `ashhart/TensorFold` commit `40c4595f9ee24e8da9daaad814eddf4c75c4ae85` (upgraded in `v1.0.2` from `ee3be612b94dc719e30a7c5faacfc18cd97d3955`), built with core Metal & Qwen4/Inkling contributors including **BlivionIaG** ([`BlivionIaG`](https://github.com/BlivionIaG)), **Seth For Privacy** ([`sethforprivacy`](https://github.com/sethforprivacy)), **Kevin Gilbertson** ([`gilby`](https://github.com/gilby)), **Anders Jensen-Waud** ([`ajensenwaud`](https://github.com/ajensenwaud)), **akol1** ([`akol1`](https://github.com/akol1)), **BobClawblaw**, **Aakaash Jaju (`aakaash9`)**, **Joshua Warren (`joshuaswarren`)**, **Grant Overton**, **Nipale-ai**, and the wider TensorFold contributor roll (`docs/credits.md` preserved inside built containers).
- **[Mia (`MiaAI-Lab` / Mia's AI Lab)](https://github.com/MiaAI-Lab)** ([X `@MiaAI_lab`](https://x.com/MiaAI_lab)) — original creator of the **[Inkling-2-Mini RTX PRO 6000](https://github.com/MiaAI-Lab/Inkling-2-Mini-RTX-PRO-6000-TensorFold)** (pinned ref `43aa991`, patches `0001`–`0050`, Apache-2.0) and **[DGX Spark](https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold)** recipes (`v1`–`v3.5`), plus the third-party **[`local-coding-eval`](https://github.com/MiaAI-Lab/local-coding-eval)** benchmark suite (`CORE6` & `Suite 12`).
- **[Thinking Machines Lab](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** — creators of the base **Inkling-2-Mini** looped MoE architecture & checkpoint (`17.6B` total / `5.4B` active, 262K context, ModelOpt NVFP4/MXFP8 + bundled DSpark MTP).
- **[Blackfrost AI / Blackfrost Research](https://github.com/Blackfrost-AI/Blackfrost-Benchmarks)** ([X `@Blackfrost_SI`](https://x.com/Blackfrost_SI)) — `Inkling-2-Mini-Derisked`, `Zero-Cool-Mini`, `Cyber-Frost-35B` (`BF16`/`FP8`/`NVFP4`/`DFlash2`), and independent SWE-bench Pro V2 SGLang replication & SHA-256 trace verification.
- **[Inco AI](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)** & **[z-lab](https://github.com/z-lab/dflash)** — **DFlash** (`z-lab/dflash`, MIT) and **DFlash 2** (`incoai/Inkling-2-Mini-DFlash2`, Apache-2.0) block-diffusion speculative decoding; DUNNO's CUDA drafter math follows `z-lab/dflash` as **SGLang** serves it and the **GLM-5.3-Flash** CUDA DFlash2 lineage (`dflash.cu`), with **NVIDIA ModelOpt** NVFP4/MXFP8 quantization conventions.
- **[Qwen Team (Alibaba Cloud)](https://huggingface.co/Qwen/Qwen4-35B-A3B)** & **[RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)** — `Qwen4-35B-A3B` (`qwen4_moe`, Apache-2.0) and official ModelOpt `v0.48.0` `Qwen4-35B-A3B-NVFP4` quantization (Apache-2.0).

---

## 2. Upstream Patch, Kernel & Ecosystem Contributors

Carried through TensorFold and MiaAI-Lab's `0001`–`0050` patch series:

- **Anders Jensen-Waud ([`ajensenwaud`](https://github.com/ajensenwaud)):** Inkling-2 reasoning/text/tool-call parser (PR #4124, patch `0004`), CUDA attention/core kernels (#4125, #4126), and DSpark drafter kernels (#4128).
- **professorpalmer ([`kintsugi-method`](https://github.com/professorpalmer/kintsugi-method/)):** Stray tool-call rescue when requests supply no tools (patch `0050`).
- **SvangenStudios:** Grammar leak fix (PR #28, adapted in patch `0017`).
- **tonyd2wild / Tech2wild ([`Inkling-2-Mini-NVFP4-DGX-Spark`](https://github.com/tonyd2wild/Inkling-2-Mini-NVFP4-DGX-Spark), MIT, Copyright (c) 2026 Tech2wild):** NVFP4 draft-head quantization (`fp4Of`) and landing-table calibration (adapted in patch `0018`; inline attribution restored across the `v1.1.0` `0087` refactor in `mini_dflash_types.zig`, `mini_dflash.zig`, `mini_dflash_load.zig`, and `mini_boot_pack.zig`).
- **plotarmordev ([`plotarmordev`](https://github.com/plotarmordev)):** Fused prompt loop `gate_prep`, direct consumer-plane attention stores, and 8,192-row prompt chunks (patches `0028`–`0029`).
- **Zbigniew Majewski / knapcio ([`Inkling-2-Mini-1x-DGX-Spark`](https://github.com/knapcio/Inkling-2-Mini-1x-DGX-Spark), MIT, Copyright (c) 2026 Zbigniew Majewski):** 64K hot-vocabulary bitmap (`mini_hotvocab.zig`, `inkling2-mini-hot-r2.json`, FR-Spec) and single-GPU speed levers (patches `0031`–`0042`).
- **Andy Shu ([`@blaesus`](https://github.com/blaesus)):** [`dsgb10`](https://github.com/blaesus/dsgb10) / [`pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4) (**MIT**, Copyright (c) 2026 Andy Shu) lossless 12-bit `bf16x` tiled LM head weight coding (patch `0042`), extended in `v1.1.0` to the BF16X trunk attention projections (`bf16x_trunk.cu` / `mini_bf16x_trunk.zig`, patch `0087`; `LICENSES/pico-MIT.txt` preserved).
- **Basalt — Jesús Gulfo ([`@jesdga95`](https://github.com/jesdga95)) & [`@xyehya`](https://github.com/xyehya) ([`jesdga95/basalt`](https://github.com/jesdga95/basalt), MIT, Copyright (c) 2026 Jesús Gulfo):**
  - **Incorporated data:** the default-ON 32,768-token DFlash2 hot-vocabulary bitmap `zig/src/families/inkling2/mini_hotvocab32.zig` (patch `0087`, `SPDX-License-Identifier: MIT`) is derived from `data/draft-vocab/inkling2-dflash2.txt` (commit `9aa0452bce`, benchmarked at `2fefceb`; draft vocabulary contributed by `@xyehya`), shipped with `LICENSES/basalt-MIT.txt` and explicitly excluded from `MITNC-1.0` (`TF_INKLING2_DFLASH2_HOTVOCAB_32K=0` restores the 64K `knapcio` bitmap).
  - **Inspiration & comparison:** Blackwell `sm_120` prefill/chunking inspiration and the `v1.1.0` RTX 5090 benchmark comparator (`2fefceb` BF16 & Q8_0; see §6). No Basalt engine code is copied.
- **MiaAI-Lab Recipe PRs:** **[`@ZReich`](https://github.com/ZReich)** (MiaAI-Lab RTX PRO 6000 PRs #1–#2) and **[`@jmpijll`](https://github.com/jmpijll)** (MiaAI-Lab DGX Spark PR #2).
- **Broader Upstream Code Inspirations Preserved in TensorFold (`THIRD_PARTY_NOTICES.md`):**
  - **Apple MLX / `mlx-lm`** (MIT), **`mlx-vlm`** (Prince Canuma & Neywa-Labs, MIT), **Hugging Face `transformers` & `tokenizers`** (Apache-2.0), **vLLM** (Apache-2.0), **SGLang** (Apache-2.0), **ExLlamaV3** (MIT), **Kindling AI `exlr8`** (MIT/Apache-2.0), **`ggml` / `llama.cpp`** (MIT), **b12x RoCEnante** (Luke Alonso, Apache-2.0), **Cortheon** (Ash Hart, MIT), **TensorFold Web** (Stephane Rogeau `@Stephane-Eden`, Apache-2.0), **PyTorch** (BSD-3-Clause), **Pillow** (MIT-CMU), **`avx_mathfun.h`** (zlib), and **`mlx-omarchy`** (Joshua Warren, MIT).

---

## 2B. DUNNO Community Contributors ([`lotar/dunno-engine`](https://github.com/lotar/dunno-engine))

- **Terrell A Lancaster ([`@Blackfrost-AI`](https://github.com/Blackfrost-AI)):** PR [#1](https://github.com/lotar/dunno-engine/pull/1) (complete pilot regrades & Spot recovery) and PR [#2](https://github.com/lotar/dunno-engine/pull/2) (clean-checkout SWE-bench launcher), alongside the Blackfrost models and independent SGLang replication (§1, §6).
- **James Arslan ([`@jamesarslan`](https://github.com/jamesarslan)):** PR [#7](https://github.com/lotar/dunno-engine/pull/7) (GNU patch 2.8 compatibility), PR [#9](https://github.com/lotar/dunno-engine/pull/9) (CUDA `0068` / MiaAI `0029` compatibility), Issues [#6](https://github.com/lotar/dunno-engine/issues/6) / [#8](https://github.com/lotar/dunno-engine/issues/8), plus [`pi20-bench`](https://github.com/jamesarslan/pi20-bench) (**MIT**, §6).
- **Mladen Lotar ([`@lotar`](https://github.com/lotar)):** PR [#3](https://github.com/lotar/dunno-engine/pull/3) (`v6p` engine, adaptive effort & unified proxy) and DUNNO Engine maintainer.
- **Gumbii Digital ([`@GumbiiDigital`](https://github.com/GumbiiDigital)):** PR [#4](https://github.com/lotar/dunno-engine/pull/4) RTX 5090 32 GB Windows WDDM boot-tightness feedback that drove the `v1.0.2` `B_ring` / `C_ring` WDDM-safe defaults.
- **[`@KGoldenboy`](https://github.com/KGoldenboy):** PR [#12](https://github.com/lotar/dunno-engine/pull/12) (`fix(proxy): canonicalize tools key order when list order matches`, fixing KV prefix invariance when `tools` is already name-sorted; new test contribution designated **`MITNC-1.0`**, Copyright (c) 2026 `@KGoldenboy`, see [`NOTICE`](NOTICE) §B).

---

## 3. Compiled Build, Runtime & Container Dependencies

| Component | Version / Pin | License | Role |
|---|---|---|---|
| **[Zig](https://ziglang.org)** | `0.17.0` (SHA-256 verified) | **MIT** | Build-stage compiler for engine, CUDA fatbins, and grammar bridge |
| **[xgrammar](https://github.com/mlc-ai/xgrammar)** | `v0.2.8` (`97787376faee`) | **Apache-2.0** | Compiled from source into `libtfgrammar.so` for constrained decoding |
| **[dlpack](https://github.com/dmlc/dlpack)** | Bundled via `xgrammar` | **Apache-2.0** | Tensor interface headers compiled into `libtfgrammar.so` |
| **[picojson](https://github.com/kazuho/picojson)** | Bundled via `xgrammar` | **BSD-2-Clause** | JSON parser headers compiled into `libtfgrammar.so` |
| **[libjpeg-turbo](https://github.com/libjpeg-turbo/libjpeg-turbo)** | `3.1.4.1` (`libturbojpeg.so.0*`) | **IJG / BSD-3-Clause / zlib** | Native vision JPEG decoding inside CUDA container & tarball |
| **[libwebp](https://storage.googleapis.com/downloads.webmproject.org/releases/webp/)** | `1.6.0` (`libwebpdecoder.so.3*`) | **BSD-3-Clause** | Native vision WebP decoding inside CUDA container & tarball |
| **NVIDIA CUDA Base Images** | `nvidia/cuda:13.3.1-{devel,runtime}-ubuntu24.04` | **NVIDIA SLA** | CUDA build and runtime container base |
| **Python Official Image** | `python:3.12-slim` | **PSF License** | Zero-dependency stdlib container base for `dunno_proxy.py` |

---

## 4. What DUNNO Adds (`patches/0054`–`0087`, Metal `0001`–`0011` & DUNNO Proxy)

- **CUDA SM120 Foundation & Optimization Stack (`patches/0054`–`0061` + 23 ordered patches `0062`, `0063`, `0065`–`0085`; omitted `0064`):**
  - Shared-KV pool (`0054`), two-stage soft thinking landing (`0055`, `0070`, `0078`), `32K` warn cap + zero-cost DFlash2 logprobs (`0056`), 2,048-token paged global KV with host RAM spill & decode-end snapshotting (`0057`), mixed BF16 full-attention KV (`0058`), async pinned DMA + hot-slot VRAM residency (`0059`), 256-entry LRU wide CUDA-graph cache + SM120 split-K scaling (`0060`), and calibrated SM120 speculative cost curves (`0061`).
  - Hybrid Suffix-Lookup + DFlash2 speculation (`0062`, `0072`), opt-in persistent NVMe KV cache with 8-thread `pread` (`0063`, `0072`), verified SM120 fused decode/prefill kernels (`0065`–`0077`: `SLIDING_V2`, `CONV_V2`, `QKV_V2`, `COMBINE_V2`, dynamic `PROMPT_ROWS`), self-healing CUDA graph cache (`0075`), native `reasoning_effort="auto"` (`0079`), Zig slice unit-test fix (`0080`), clean `0055`/`0079` KV prefix preservation + general tool-call wrap + internal chosen-token NLL (`0081`), `DUNNO` rebrand + `DUNNO_*` environment bridge (`0082`), BF16 sliding-ring KV + `fouroversix_mae` opt-ins (`0083`), answer-phase loop guard + `think_arm` fix + opt-in `DUNNO_PGMD` (`0084`), and dual-fit same-turn KV anchor pinning + `dunno_env.zig` cleanup (`0085`).
- **CUDA SM120 `v1.1.0` (`patches/0086`–`0087`):**
  - **`0086`:** shared host-prefix VMM, opt-in [Watch Your Norms](https://arxiv.org/abs/2612.13386) MoE top-k override & Eq. 4 rescale (`DUNNO_MOE_TOP_K` / `DUNNO_MOE_EQ4_RESCALE`, default OFF), boot VRAM packer, and Gumbel clamp.
  - **`0087`:** `opt-c41` RTX 5090 two-tier SM120 optimization stack — **Tier 1** BF16 exact default (`29/29` vs upstream TensorFold `48f873a12` and fork baseline `93eb47e`, `24/29` vs Basalt BF16) and opt-in **Tier 2** FP8 Attn/TC2 (`28/28` vs Basalt Q8_0) — with BF16X trunk, evict-first NVFP4/MXFP8 MoE, FP8 `w16` GEMM, PDL/DFlash2 TC ring attention, GPU parallel BootPack, and the 32K Basalt hot-vocab default ON (see [`BENCHMARKS.md`](BENCHMARKS.md) §0).
- **Apple Silicon Metal Unified Stack (`mac-metal/`, `patches/metal/0001`–`0011`):**
  - Metal `qwen4_moe` NVFP4/Block-FP8 + `inkling2` adaptive effort, suffix+DFlash2 speculation, persistent NVMe KV support (OFF by default), clean KV prefix hygiene, MTP KV-resume, GPU verify draws + keyed-Gumbel DFlash2, Zero-RoPE delete-only KV splice, `c >= 2` batch concurrency, 32-lane SIMD `q4_route` dispatch (`#6663`), chip-aware Qwen4 projection default (`Ultra=wide`, `Max/Pro/Base=scalar`), native launcher (`mac-metal/serve_metal.sh`), macOS Memory Preflight (`mac-metal/preflight_mac_mem.py`), and declarative model profiles.
  - **`v1.1.0` stability fixes:** `0005` `[T127]` static comptime prompt-cache snapshot vtable (fixes the dangling stack vtable lifetime) and `0006` `[T128]` hold & wake engine / single drain count / audio locator rebind on reload (eliminates the `--vision + --idle-unload` UAF).
  - **`v1.2.0` opt-in `O(1)` KV (default OFF):** `0007` `[T130]` `--kv-compress` budget-splice / noise-shed with `kv_evict_guard`; `0008`–`0010` `[T132]`/`[T133]`/`[T136]` `--horizon-kv` RAM-only BF16, then `int8` + FP16-scale cold archive and Phase 2B Metal cold-decode kernel; `0011` the CUDA backend of both flags on the same unified `40c4595f9` tree (not part of the `scripts/build_cuda.sh` image).
- **DUNNO Proxy (`proxy/dunno_proxy.py` + 139 offline tests):**
  - 100% Python 3 stdlib multi-model & multi-platform proxy (`5090`, `6000`, `colab`, `mac-metal`) featuring DUNNO Minimal (`210K` watermark-quantized stale-reasoning compaction, `0 B` SSD writes) as default and opt-in 4-tier Quorum-2 consensus with anti-loop escape & `run_python` verification.
- **Turnkey Packaging & Verification:**
  - Single-command RTX 5090 / RTX PRO 6000 Docker Compose stacks, reproducible `scripts/build_cuda.sh` with automated `0-zmm` & `GLIBC<=2.34` portability gates, Google Colab G4 controller (`colab/dunno-colab`), and SWE-bench Pro V2 runner & fresh-sandbox re-grade verifiers (`swebench/`).

---

## 5. Models & Speculative Drafters (Downloaded Separately; Never Bundled)

| Model / Drafter | Hugging Face Repository | Author / Org | License / Terms |
|---|---|---|---|
| **Inkling-2-Mini** | [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | Thinking Machines Lab | Apache-2.0 + [Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/) |
| **Inkling-2-Mini-Derisked** | [`Blackfrost-AI/Inkling-2-Mini-Derisked`](https://huggingface.co/Blackfrost-AI/Inkling-2-Mini-Derisked) | Blackfrost AI | Per upstream Thinking Machines release terms |
| **Zero-Cool-Mini** | [`Blackfrost-Research/Zero-Cool-Mini`](https://huggingface.co/Blackfrost-Research/Zero-Cool-Mini) | Blackfrost Research | Per upstream Thinking Machines release terms |
| **Inkling-2-Mini-DFlash2** | [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) | Inco AI | Apache-2.0 (follows `z-lab/dflash`, MIT) |
| **Qwen4-35B-A3B** | [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) | Qwen Team (Alibaba Cloud) | Apache-2.0 |
| **Qwen4-35B-A3B-NVFP4** | [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | RadixArk | Apache-2.0 |
| **Cyber-Frost-35B (`NVFP4`/`FP8`/`BF16`)** | [`Blackfrost-AI/Cyber-Frost-35B-NVFP4`](https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B-NVFP4) | Blackfrost AI | Apache-2.0 |
| **Cyber-Frost-35B-DFlash2** | [`Blackfrost-AI/Cyber-Frost-35B-DFlash2`](https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B-DFlash2) | Blackfrost AI | Upstream HF model card terms |

---

## 6. Evaluation Harnesses & Benchmarks

- **[Scale AI `SWE-bench_Pro-os`](https://github.com/scaleapi/SWE-bench_Pro-os)** (**MIT**, Copyright © 2026 Scale AI, Inc.): Primary software engineering benchmark (`HARD-51`, `Disjoint-Val24`, `PatchReplayAgent` fresh-sandbox verifier). Our `swebench/host_mini_swe_try_finally.patch` patches its `v2/tooling/host_mini_swe.py`.
- **[Laude Institute `Harbor`](https://github.com/laude-institute/harbor)** (**Apache-2.0**): Sandboxed evaluation orchestrator.
- **[Princeton / SWE-agent `mini-swe-agent`](https://github.com/SWE-agent/mini-swe-agent)** (**MIT**, Kilian Lieret & Carlos E. Jimenez): Stock-parity agent loop.
- **[MiaAI-Lab `local-coding-eval`](https://github.com/MiaAI-Lab/local-coding-eval):** Third-party `CORE6` and `Suite 12` coding benchmark (run unmodified, never vendored).
- **[James Arslan `pi20-bench`](https://github.com/jamesarslan/pi20-bench)** (**MIT**): Multi-language agentic coding benchmark & feedback (`b831441`) that motivated the 8-config Blackwell KL matrix, the 300-run 5-seed `pi20-bench` head-to-head audit, and `v1.0.2`'s KL-proven `B_ring` exact default + `C_ring` `FAST_FP8` preset split.
- **[Blackfrost-Benchmarks](https://github.com/Blackfrost-AI/Blackfrost-Benchmarks):** Independent SGLang replication & SHA-256 trace verification.
- **[Basalt `jesdga95/basalt`](https://github.com/jesdga95/basalt)** (`2fefceb`, **MIT**, Jesús Gulfo): `v1.1.0` RTX 5090 inference speed & parity comparator (BF16 & Q8_0, measured with unmodified `ink_bench.py`).

---

## 7. Research Papers & Algorithmic Inspirations

### Implemented in Production DUNNO Engine & Proxy
1. **DFlash:** Jian Chen, Yesheng Liang, Zhijian Liu, *"DFlash: Block Diffusion for Flash Speculative Decoding"*, **ICML 2026** ([`arXiv:2602.06036`](https://arxiv.org/abs/2602.06036), [`z-lab/dflash`](https://github.com/z-lab/dflash), MIT).
2. **DFlash 2:** Inco AI, *"DFlash 2: Keep Drafting Parallel"*, August 2026 ([`inco.ai/blog/dflash2`](https://inco.ai/blog/dflash2/), Apache-2.0).
3. **Block Verification:** Sun et al., *"Block Verification Accelerates Speculative Decoding"*, **ICLR 2025** ([`arXiv:2403.10444`](https://arxiv.org/abs/2403.10444); patches `0033`, `0041`, `0081`).
4. **FR-Spec:** Zhao et al. (2025), frequency-ranked speculative vocabulary drafting ([ACL 2025 `2025.acl-long.198`](https://aclanthology.org/2025.acl-long.198/); patch `0032` via `knapcio`).
5. **Prompt / Suffix-Lookup Speculative Decoding:** Hybrid n-gram suffix lookup with neural DFlash2 fallback (patches `0062`, `0072`), after Prompt Lookup Decoding ([`apoorvumang/prompt-lookup-decoding`](https://github.com/apoorvumang/prompt-lookup-decoding)).
6. **Looped Transformers & Block Attention Residuals:** Thinking Machines Lab's `inkling2_loop` architecture.
7. **Confidence-Weighted Consensus / DeepConf:** Logprob-weighted confidence scoring and early-stopping Quorum-2 consensus ([`arXiv:2508.15260`](https://arxiv.org/abs/2508.15260); opt-in mode in `proxy/dunno_proxy.py`).
8. **MoE Offloading & Subgraph Residency (via upstream TensorFold):** Re-implements published techniques from **EdgeMoE**, **MoE-Infinity**, **Fiddler**, and **Fate**.
9. **FlashAttention-2 & Online Softmax:** Tri Dao, *"FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning"* ([`arXiv:2307.08691`](https://arxiv.org/abs/2307.08691)); Maxim Milakov & Natalia Gimelshein, *"Online normalizer calculation for softmax"* ([`arXiv:1805.02867`](https://arxiv.org/abs/1805.02867)) — algorithmic background for the `0087` DFlash2 TC ring attention and attention merges.
10. **NVIDIA PDL (Programmatic Dependent Launch):** [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/feature-survey.html) and the TensorFold QMMF lineage (patches `0067`, `0087`).
11. **Keyed-Gumbel Verification Sampling:** TensorFold's keyed sampler + SplitMix64 and the Gumbel-max trick background ([`arXiv:2110.01515`](https://arxiv.org/abs/2110.01515); Metal `0003`, CUDA `0086` Gumbel clamp).
12. **Zero-RoPE Delete-Only KV Splice:** DUNNO architecture-specific delete-only KV compaction on Inkling-2-Mini's Zero-RoPE global visits (Metal `0003`; no standalone originating paper).

### Implemented as Opt-In Engine Algorithms (Default OFF; Clean-Room)
13. **Four Over Six:** Jack Cook, Junxian Guo, Guangxuan Xiao, Yujun Lin, Song Han et al., *"Four Over Six: More Accurate NVFP4 Quantization with Adaptive Block Scaling"* ([`arXiv:2512.02010`](https://arxiv.org/abs/2512.02010); [`mit-han-lab/fouroversix`](https://github.com/mit-han-lab/fouroversix), MIT — clean-room opt-in `0083`, default OFF).
14. **Watch Your Norms:** Benedikt Ebing & Goran Glavaš, *"Watch Your Norms: On Test-Time Expert Reduction in Multilingual MoEs"*, **EMNLP 2026** ([`arXiv:2612.13386`](https://arxiv.org/abs/2612.13386)), Eq. 4 (clean-room opt-in `0086` `mini_moe_override.zig`, default OFF).
15. **Provenance-Gated Majority Decoding (PGMD):** DUNNO-specific opt-in sampling policy (`0084` / Metal `0003`, `DUNNO_PGMD=1`, default OFF; no external PGMD paper).
15b. **HorizonKV / `O(1)` KV (`--kv-compress` / `--horizon-kv`, `v1.2.0`, default OFF):** DUNNO's own delete-only Zero-RoPE budget splice plus RAM-only `int8` cold archive (`patches/metal/0007`–`0011`). **Architectural inspiration:** [`Symbolia-Assurance/hybrid-cls-v2`](https://github.com/Symbolia-Assurance/hybrid-cls-v2) (Copyright (c) 2026 Symbolia, `MITNC-1.0`), whose constant-size KV claims DUNNO evaluated independently on M5 Max before building its own design. No `hybrid-cls-v2` code is copied or incorporated.

### Experimental Research Inspirations (Not Active in Default Production Serving)
16. **Weight-Space Programming (WSP):** Justin Bennington, Nikki Kaelar, Spencer Lee, Mitchell Edwards, Kojin Glick, Cilvia Danks, *"Gradient-Free Weight Editing Reduces Overthinking in Qwen3.8-27B"*, **Concept Country**, Working Paper v1, November 2026 ([`conceptcountry/weight-space-programming`](https://github.com/conceptcountry/weight-space-programming), Apache-2.0).
17. **Representation & MoE Steering Literature:** Arditi et al. (2024, directional ablation), Lee et al. (ICLR 2025, *CAST: Conditional Activation Steering*), *SEAL* (`arXiv:2504.07986`), Fayyaz et al. (ICLR 2026, *SteerMoE* & RICE), and CodeT execution-guided verification.

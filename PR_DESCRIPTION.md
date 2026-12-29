# Add Mindfall MongrelKV (`MKKV` v1/v2 + `MHSP`/`CHSP` v1/v2) Support to DUNNO Engine

## Summary

Adds opt-in, fail-closed **MongrelKV** (`MKKV` v1/v2 sparse global-only + `MHSP`/`CHSP` v1/v2 hybrid state) security validation, prefix-cache isolation, proxy mutation isolation, and two-phase staging / RoPE / empty-SWA / rollback helpers to **DUNNO Engine** (`proxy/dunno_proxy.py`, `proxy/dunno_mongrelkv.py`, deployment recipes, and `mac-metal/serve_metal.sh`), consuming the canonical **`mongrelkv`** Python package directly with **zero duplicated wire codec code**.

### Architectural Scope (Honest Disclosure)

DUNNO Engine is a serving-proxy, deployment-recipe, and ordered TensorFold patch-stack repository (CUDA SM120 patches `0054`–`0085` on pinned `jschmied/TensorFold @ dc2ca8a1` + Apple Silicon Metal patches `0001`–`0004` on pinned `ashhart/TensorFold @ 40c4595f9`). Existing pinned upstream patch stacks and `patches/SHA256SUMS.txt` / `patches/metal/SHA256SUMS.txt` are preserved untouched:

- **Implemented & live-verified in this repo (`dunno-engine`):**
  - Full `spec/SECURITY.md` pre-stream HTTP 400 security gate in `proxy/dunno_mongrelkv.py` + `proxy/dunno_proxy.py` (strict duplicate-key JSON parsing, confined POSIX `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC` + `fstat S_ISREG` page/sidecar loading via canonical `mongrelkv.load_mongrelkv_page`, owner-only `0600`/`0400` HMAC key files, mandatory `.raw` `content_hash` + combined `checksum` binding, `system_prompt_sha256` binding, `vo_basis_sha256` + strict boolean `is_oscar_rv_folded` provenance with no request downgrade, closed request/manifest schemas, thinking/reasoning/effort/budget/multimodal rejection, architecture-to-format gating failing closed on `Inkling-2-Mini`, MTP/drafter rollback safety).
  - Isolated single-stream passthrough (`handle_mongrel_kv_request`) bypassing DUNNO's context compaction, Quorum-2 multi-sample consensus, `run_python` system-prompt injection, Tier-3 presubmit critique, small-cap `thinking_budget` injection, effort escalation, loop-guard rewriting, and secondary-checkpoint failover, while attaching normative `spec/SECURITY.md §5` `mongrelkv:<64-hex>` `cache_salt` and TOCTOU-pinned `expected_sha256`/`expected_crc32` digests to the forwarded primary engine request.
  - Normative `spec/SECURITY.md §5` `standard:` escaping of caller-supplied `mongrelkv:` `cache_salt` on standard non-MongrelKV requests (with zero external dependencies and O(1) overhead when MongrelKV is disabled).
  - Two-phase hydration staging (`stage_mkkv_for_gemma4`, `stage_mhsp_for_qwen4`, `stage_chsp_for_nemotron`), FP64 RoPE rebasing via canonical `mongrelkv.rebase_partial_rope_keys`, empty-SWA attention skip-span reference (`SwaSkipSpan`, `swa_attention_ref_f64`), unconditional `/v1/completions` `system_prompt_sha256` rejection helper (`validate_completions_mongrel_kv_request`), and `SpeculativeRollbackGuard`.
  - Opt-in, disabled-by-default deployment wiring in `rtx5090/docker-compose.yml`, `rtx6000/docker-compose.yml`, `rtx5090/.env.example`, `rtx6000/.env.example`, `mac-metal/serve_metal.sh`, and `mac-metal/profiles/{qwen4-35b-a3b-base,cyber-frost-35b}.env`.
- **Upstream engine binary hydration:** Native GPU/KV cache hydration inside the compiled `dunno` / TensorFold engine binary is provided by the companion TensorFold MongrelKV integration (`feat/mongrelkv-v2-sparse-kv` in TensorFold, which wires `--enable-mongrel-kv-dir`, `MKKV`/`MHSP`/`CHSP`, CUDA `SWA_SKIP`, and Nemotron-H CUDA `CHSP` directly into TensorFold). `mac-metal/serve_metal.sh` forwards engine CLI flags only when `DUNNO_ENGINE_MONGREL_KV=1` is explicitly opted in so stock `dunno` binaries remain unaffected.

## Files Added / Changed

- `proxy/dunno_mongrelkv.py` *(new)* — Canonical `mongrelkv` consumer implementing `MongrelKVPolicy`, fail-closed architecture resolution, thinking/reasoning/multimodal/developer-role guards, confined multi-dir loading, §5 salt derivation & escaping, two-phase `MKKV`/`MHSP`/`CHSP` staging, empty-SWA reference, and `SpeculativeRollbackGuard`.
- `proxy/dunno_proxy.py` — Opt-in CLI flags (`--enable-mongrel-kv-dir`, `--mongrel-kv-allow-inline`, `--mongrel-kv-arch`, `--mongrel-kv-hmac-key-file`, `--mongrel-kv-base-fingerprint`, `--mongrel-kv-is-oscar-rv-folded`, `--mongrel-kv-system-prompt-sha256`, `--mongrel-kv-{model,tokenizer,adapter}-fingerprint`, `--mongrel-kv-mtp-active`, `--mongrel-kv-drafter-active`, `--mongrel-kv-enforce-validity-window`) + `DUNNO_MONGREL_KV_*` env vars, pre-stream HTTP 400 validation before SSE header timer start, `handle_mongrel_kv_request` isolated path, `allow_upstream_mutations=False` guard in `upstream_stream_collect`, standard `cache_salt` escaping, non-sensitive `/health` summary, and `/metrics` counters.
- `proxy/test_mongrelkv.py` *(new)* — End-to-end conformance, security, hydration/RoPE, empty-SWA, rollback, and live HTTP/SSE proxy test suite.
- `rtx5090/docker-compose.yml`, `rtx6000/docker-compose.yml`, `rtx5090/.env.example`, `rtx6000/.env.example`, `mac-metal/serve_metal.sh`, `mac-metal/profiles/{qwen4-35b-a3b-base,cyber-frost-35b}.env` — Mount `proxy/dunno_mongrelkv.py` and expose disabled-by-default `DUNNO_MONGREL_KV_*` knobs.

## Verification

All tests run on Linux x86_64:

- `python3 -m py_compile proxy/dunno_proxy.py proxy/dunno_mongrelkv.py proxy/test_mongrelkv.py` — PASS
- `bash -n mac-metal/serve_metal.sh` — PASS
- `python3 -B proxy/test_mongrelkv.py -v` — **11/11 PASS** (zero-dependency disabled fast path under `python3 -B -I`, startup fail-closed policy checks, all 11 positive + 33 negative + 8 negative-security + 3 RoPE + HMAC golden + bound bundle + `cache_salt_golden` + `q8_0` numeric-parity conformance vectors, real `mkfifo` FIFO / symlink / traversal / duplicate-key / 5 MiB `.raw` sidecar / live HTTP & SSE proxy isolation across `Inkling-2-Mini`, `Gemma 4`, `Qwen 4` with MTP rollback safety, and `Nemotron-H`, empty-SWA NaN-poison proof, `/v1/completions` `system_prompt_sha256` unconditional rejection, `SpeculativeRollbackGuard`).
- `python3 -B -I proxy/test_dunno_proxy.py` — **139/139 PASS** (zero regressions, stdlib-only isolated mode)
- `python3 -B -I mac-metal/test_preflight_mac_mem.py` — **6/6 PASS**
- `python3 -B -I swebench/test_run_swebench.py` — **9/9 PASS**
- `python3 -B swebench/test_verify_regrade.py` — **7/7 PASS**
- `python3 -B -I benchmarks/test_verify_numerics_kl.py` + `benchmarks/verify_numerics_kl.py self-test` — **10/10 + self-test PASS**
- `(cd patches && sha256sum -c SHA256SUMS.txt)` & `(cd patches/metal && sha256sum -c SHA256SUMS.txt)` — **ALL PASS**
- `git diff --check` & hygiene scan — clean (zero hardcoded paths, zero duplicated wire codec, zero remote pushes).

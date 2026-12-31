#!/usr/bin/env python3
"""Comprehensive MongrelKV conformance, security, hydration/RoPE, empty-SWA,
MTP/speculative rollback, and live HTTP/SSE proxy test suite for DUNNO Engine.

Consumes the canonical `mongrelkv` Python package and official conformance
fixtures (auto-discovered via `MONGRELKV_CONFORMANCE_DIR` or sibling
`../mongrelkv/conformance`, with zero hardcoded workspace paths).
"""

from __future__ import annotations

import base64
import hashlib
import http.client
import http.server
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
from typing import Any, Dict, List, Optional, Tuple

PROXY_DIR = Path(__file__).resolve().parent
REPO_ROOT = PROXY_DIR.parent
if str(PROXY_DIR) not in sys.path:
    sys.path.insert(0, str(PROXY_DIR))

import dunno_mongrelkv as dmk
import dunno_proxy as dp


def _find_conformance_dir() -> Path:
    env_c = (os.environ.get("MONGRELKV_CONFORMANCE_DIR") or "").strip()
    if env_c and (Path(env_c) / "vectors.json").is_file():
        return Path(env_c).resolve()
    cand = REPO_ROOT.parent / "mongrelkv" / "conformance"
    if (cand / "vectors.json").is_file():
        return cand.resolve()
    raise unittest.SkipTest("Canonical mongrelkv conformance fixtures not found (set MONGRELKV_CONFORMANCE_DIR)")


def _require_canonical_mongrelkv() -> Any:
    try:
        return dmk.import_canonical_mongrelkv()
    except dmk.DunnoMongrelKVError as exc:
        raise unittest.SkipTest(str(exc)) from exc


def _make_canonical_manifest(
    *,
    content_hash: str = "",
    checksum: str = "",
    representation_kind: str = "mongrel_kv",
    dtype: str = "mixed_v2",
    quantization: str = "mixed_v2",
    system_prompt_sha256: Optional[str] = None,
    enable_thinking: bool = False,
) -> Dict[str, Any]:
    m: Dict[str, Any] = {
        "memory_id": 42,
        "revision_id": 1,
        "parent_id": None,
        "lineage_id": 42,
        "principal_scope": [1, 1],
        "policy_generation": 1,
        "transaction_generation": 1,
        "valid_from_ts": 0,
        "valid_to_ts": 0,
        "content_hash": content_hash,
        "source_byte_ranges": [],
        "tokenizer_fingerprint": "",
        "token_ids": [],
        "byte_token_map": [],
        "embedder_fingerprint": "",
        "representation_kind": representation_kind,
        "model_fingerprint": "",
        "adapter_fingerprint": None,
        "layer_set": [],
        "shape": [],
        "dtype": dtype,
        "quantization": quantization,
        "position_contract": "prefix_0",
        "payload_reference": "",
        "checksum": checksum,
        "enable_thinking": enable_thinking,
    }
    if system_prompt_sha256 is not None:
        m["system_prompt_sha256"] = system_prompt_sha256
    return m


def _make_hmac_key_file(tmp_dir: Path, key_bytes: bytes, *, mode: int = 0o600, name: str = "hmac.key") -> Path:
    p = tmp_dir / name
    p.write_bytes(key_bytes)
    os.chmod(p, mode)
    return p


class MockUpstreamServer:
    """Minimal deterministic mock OpenAI upstream capturing every request body & headers."""

    def __init__(
        self,
        *,
        served_model: str = "Inkling-2-Mini-Derisked",
        status_code: int = 200,
        reply_text: str = "hydrated-ok",
        stream_reply: bool = True,
    ) -> None:
        self.served_model = served_model
        self.status_code = status_code
        self.reply_text = reply_text
        self.stream_reply = stream_reply
        self.requests: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                pass

            def _send_json(self, code: int, obj: Any) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)
                self.close_connection = True

            def do_GET(self) -> None:
                if self.path.rstrip("/") == "/health":
                    return self._send_json(200, {"status": "ok"})
                if self.path.rstrip("/") == "/v1/models":
                    return self._send_json(
                        200,
                        {"object": "list", "data": [{"id": parent.served_model, "object": "model"}]},
                    )
                self._send_json(404, {"error": {"message": "not found"}})

            def do_POST(self) -> None:
                clen = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(clen) if clen > 0 else b"{}"
                body = json.loads(raw)
                with parent._lock:
                    parent.requests.append({"path": self.path, "body": body})
                if parent.status_code != 200:
                    return self._send_json(
                        parent.status_code,
                        {"error": {"message": f"upstream error {parent.status_code}"}},
                    )
                if parent.stream_reply and body.get("stream"):
                    chunks = [
                        {
                            "id": "chatcmpl-mock",
                            "object": "chat.completion.chunk",
                            "created": 1700000000,
                            "model": parent.served_model,
                            "choices": [{"index": 0, "delta": {"role": "assistant", "content": parent.reply_text}, "finish_reason": None}],
                        },
                        {
                            "id": "chatcmpl-mock",
                            "object": "chat.completion.chunk",
                            "created": 1700000000,
                            "model": parent.served_model,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 16, "completion_tokens": 4, "total_tokens": 20},
                        },
                    ]
                    payload = b"".join(
                        b"data: " + json.dumps(c).encode("utf-8") + b"\n\n" for c in chunks
                    ) + b"data: [DONE]\n\n"
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(payload)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(payload)
                    self.close_connection = True
                    return
                self._send_json(
                    200,
                    {
                        "id": "chatcmpl-mock",
                        "object": "chat.completion",
                        "created": 1700000000,
                        "model": parent.served_model,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": parent.reply_text},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 16, "completion_tokens": 4, "total_tokens": 20},
                    },
                )

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2.0)


class LiveProxyHarness:
    """Starts a live `dunno_proxy` server on an ephemeral localhost port."""

    def __init__(self, cfg: dp.DunnoProxyConfig) -> None:
        cfg.bind = "127.0.0.1"
        cfg.port = 0
        cfg.verbose = False
        self.server, self.state = dp.create_server(cfg)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def post_raw(
        self, path: str, raw_bytes: bytes, extra_headers: Optional[Dict[str, str]] = None
    ) -> Tuple[int, str, bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10.0)
        try:
            hdrs = {"Content-Type": "application/json", "Content-Length": str(len(raw_bytes))}
            if extra_headers:
                hdrs.update(extra_headers)
            conn.request(
                "POST",
                path,
                body=raw_bytes,
                headers=hdrs,
            )
            resp = conn.getresponse()
            ctype = resp.getheader("Content-Type") or ""
            body = resp.read()
            return resp.status, ctype, body
        finally:
            conn.close()

    def post_json(
        self, path: str, obj: Any, headers: Optional[Dict[str, str]] = None
    ) -> Tuple[int, str, Any]:
        raw = json.dumps(obj).encode("utf-8")
        st, ctype, body = self.post_raw(path, raw, extra_headers=headers)
        if "application/json" in ctype:
            return st, ctype, json.loads(body)
        return st, ctype, body.decode("utf-8", "replace")

    def get_json(self, path: str) -> Tuple[int, Any]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10.0)
        try:
            conn.request("GET", path)
            resp = conn.getresponse()
            body = resp.read()
            return resp.status, json.loads(body)
        finally:
            conn.close()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2.0)


class TestZeroOverheadAndStartupPolicy(unittest.TestCase):
    def test_disabled_zero_dependency_fast_path(self) -> None:
        """When MongrelKV is disabled, standard proxy works even without canonical `mongrelkv` importable."""
        code = (
            "import sys, types; "
            "sys.path.insert(0, %r); "
            "import dunno_proxy as dp; "
            "cfg = dp.DunnoProxyConfig(bind='127.0.0.1', port=0, verbose=False); "
            "st = dp.RuntimeState(cfg); "
            "assert st.mongrel_kv_policy is None; "
            "assert 'mongrelkv' not in sys.modules; "
            "assert 'numpy' not in sys.modules; "
            "print('OK')"
        ) % (str(PROXY_DIR),)
        proc = subprocess.run(
            [sys.executable, "-B", "-I", "-c", code],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(proc.stdout.strip(), "OK")

    def test_startup_policy_disabled_and_contradictory_checks_offline(self) -> None:
        """Startup policy checks that require zero external `mongrelkv` dependency run on clean checkouts."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pages_dir = root / "pages"
            pages_dir.mkdir()

            # Policy flags while disabled -> fail closed
            with self.assertRaises(dmk.DunnoMongrelKVError):
                dmk.MongrelKVPolicy.build(hmac_key_file=str(root / "k"))
            with self.assertRaises(dmk.DunnoMongrelKVError):
                dmk.MongrelKVPolicy.build(arch="gemma4")
            with self.assertRaises(dmk.DunnoMongrelKVError):
                dmk.MongrelKVPolicy.build(system_prompt_sha256="a" * 64)

            # Contradictory model_profile + mongrel_kv_arch -> fail closed at startup (before importing mongrelkv)
            with self.assertRaises(dmk.DunnoMongrelKVError):
                dmk.MongrelKVPolicy.build(
                    allowed_dirs=[str(pages_dir)], arch="qwen4", model_profile="inkling2"
                )
            with self.assertRaises(dmk.DunnoMongrelKVError):
                dmk.MongrelKVPolicy.build(
                    allowed_dirs=[str(pages_dir)], arch="gemma4", model_profile="qwen4_moe"
                )

    def test_startup_policy_fail_closed_checks(self) -> None:
        _require_canonical_mongrelkv()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pages_dir = root / "pages"
            pages_dir.mkdir()
            sym_dir = root / "sym_pages"
            os.symlink(pages_dir, sym_dir)

            # Symlinked allowlist dir -> fail closed
            with self.assertRaises(dmk.DunnoMongrelKVError):
                dmk.MongrelKVPolicy.build(allowed_dirs=[str(sym_dir)], arch="gemma4")

            # Missing allowlist dir -> fail closed
            with self.assertRaises(dmk.DunnoMongrelKVError):
                dmk.MongrelKVPolicy.build(allowed_dirs=[str(root / "missing")], arch="gemma4")

            # World/group-readable HMAC key (0644) -> fail closed; 0600 -> accepted!
            bad_perm_key = _make_hmac_key_file(root, b"secret-key", mode=0o644, name="bad.key")
            with self.assertRaises(dmk.DunnoMongrelKVError):
                dmk.MongrelKVPolicy.build(
                    allowed_dirs=[str(pages_dir)], arch="gemma4", hmac_key_file=str(bad_perm_key)
                )
            empty_key = _make_hmac_key_file(root, b"\n", mode=0o600, name="empty.key")
            with self.assertRaises(dmk.DunnoMongrelKVError):
                dmk.MongrelKVPolicy.build(
                    allowed_dirs=[str(pages_dir)], arch="gemma4", hmac_key_file=str(empty_key)
                )
            good_key = _make_hmac_key_file(root, b"secret-key\n", mode=0o600, name="good.key")
            pol = dmk.MongrelKVPolicy.build(
                allowed_dirs=[str(pages_dir)], arch="gemma4", hmac_key_file=str(good_key)
            )
            self.assertTrue(pol.enabled)
            self.assertTrue(pol.hmac_required)
            # Redaction check: secret must NEVER appear in repr or public_summary!
            self.assertNotIn("secret-key", repr(pol))
            self.assertNotIn("secret-key", json.dumps(pol.public_summary()))

            # Symlinked HMAC key -> fail closed
            sym_key = root / "sym.key"
            os.symlink(good_key, sym_key)
            with self.assertRaises(dmk.DunnoMongrelKVError):
                dmk.MongrelKVPolicy.build(
                    allowed_dirs=[str(pages_dir)], arch="gemma4", hmac_key_file=str(sym_key)
                )

            # Strict boolean check on base_fingerprint.json
            bad_bfp = root / "bad_bfp.json"
            bad_bfp.write_text(
                json.dumps({
                    "schema": "mindfall.base_vo_fingerprint.v2",
                    "vo_basis_sha256": "a" * 64,
                    "is_oscar_rv_folded": "false",
                }),
                encoding="utf-8",
            )
            with self.assertRaises(dmk.DunnoMongrelKVError):
                dmk.MongrelKVPolicy.build(
                    allowed_dirs=[str(pages_dir)], arch="gemma4", base_fingerprint=str(bad_bfp)
                )

            # Invalid hex system_prompt_sha256 -> fail closed
            with self.assertRaises(dmk.DunnoMongrelKVError):
                dmk.MongrelKVPolicy.build(
                    allowed_dirs=[str(pages_dir)], arch="gemma4", system_prompt_sha256="not-hex"
                )

    def test_serve_metal_draft_mode_none_disables_qwen4_mtp_only(self) -> None:
        """DRAFT_MODE=none MUST pass `--mtp-drafts 0` for qwen4_moe (and omit it for inkling2)."""
        serve_sh = REPO_ROOT / "mac-metal" / "serve_metal.sh"
        if not serve_sh.is_file():
            raise unittest.SkipTest("mac-metal/serve_metal.sh not present in isolated proxy checkout")
        for mp, expect_mtp0 in (("qwen4_moe", True), ("inkling2", False)):
            with self.subTest(model_profile=mp):
                cmd = (
                    "set -euo pipefail; "
                    f"source <(sed '/^CMD=\"/,$d' {serve_sh!s}); "
                    "MODEL_DIR=/tmp SERVED_NAME=test BIND=127.0.0.1 ENGINE_PORT=8890 "
                    "CONTEXT=131072 PARALLEL=2 MAX_TOKENS=65536 "
                    f"MODEL_PROFILE={mp} DRAFT_MODE=none; "
                    "build_engine_cmd /bin/true; "
                    'printf "%s\\n" "${ENGINE_CMD[@]}"'
                )
                proc = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, check=True)
                args = proc.stdout.splitlines()
                if expect_mtp0:
                    idx = args.index("--mtp-drafts")
                    self.assertEqual(args[idx + 1], "0")
                else:
                    self.assertNotIn("--mtp-drafts", args)

    def test_posix_open_teardown_never_masks_exception_or_leaks_dir_fd(self) -> None:
        """If os.close(leaf_fd) raises OSError during cleanup, dir_fd is still closed and primary error propagates."""
        with tempfile.TemporaryDirectory() as td:
            key_path = _make_hmac_key_file(Path(td), b"secret", mode=0o644, name="bad.key")
            real_close = os.close
            closed_fds: List[int] = []
            first_finally_close = [True]

            def flaky_close(fd: int) -> None:
                closed_fds.append(fd)
                if first_finally_close[0] and len(closed_fds) >= len(Path(key_path).parts) - 1:
                    first_finally_close[0] = False
                    real_close(fd)
                    raise OSError(5, "simulated close failure")
                real_close(fd)

            orig_close = dmk.os.close
            dmk.os.close = flaky_close  # type: ignore[assignment]
            try:
                with self.assertRaises(dmk.DunnoMongrelKVError) as ctx:
                    dmk.load_hmac_key_file(str(key_path))
                self.assertIn("too permissive", str(ctx.exception))
            finally:
                dmk.os.close = orig_close  # type: ignore[assignment]
            # Must have closed BOTH leaf_fd AND dir_fd (at least 2 closes after reaching leaf)
            self.assertGreaterEqual(len(closed_fds), len(Path(key_path).parts))

    def test_streaming_tick_thread_stopped_on_exception(self) -> None:
        """Streaming handler MUST set stop_tick in finally even if request execution raises."""
        up = MockUpstreamServer(served_model="Inkling-2-Mini-Derisked")
        px = LiveProxyHarness(
            dp.DunnoProxyConfig(
                profile="5090",
                backend=up.url,
                proxy_minimal_mode=True,
                sse_early_headers_sec=0.05,
            )
        )
        orig_run = dp.run_chat_resilient
        orig_event_cls = dp.threading.Event
        created_events: List[threading.Event] = []

        def tracked_event() -> threading.Event:
            ev = orig_event_cls()
            created_events.append(ev)
            return ev

        def boom(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("simulated handler crash")

        try:
            px.server.handle_error = lambda *a, **k: None  # type: ignore[method-assign]
            dp.threading.Event = tracked_event  # type: ignore[assignment]
            dp.run_chat_resilient = boom  # type: ignore[assignment]
            try:
                px.post_json(
                    "/v1/chat/completions",
                    {
                        "model": "Inkling-2-Mini-Derisked",
                        "stream": True,
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                )
            except Exception:
                pass
            self.assertTrue(created_events)
            self.assertTrue(created_events[-1].is_set())
        finally:
            dp.run_chat_resilient = orig_run  # type: ignore[assignment]
            dp.threading.Event = orig_event_cls  # type: ignore[assignment]
            px.close()
            up.close()

    def test_page_cache_auto_handle_never_overwrites_or_aliases_explicit(self) -> None:
        """Auto-generated handles must never overwrite or alias explicitly registered handles in the same tenant."""
        cache = dmk.MongrelKVPageCache(max_entries=16, max_total_bytes=1024 * 1024)
        blob_a = b"page-blob-A"
        blob_b = b"page-blob-B"
        base_b = f"mk_{hashlib.sha256(blob_b).hexdigest()[:24]}"
        base_a = f"mk_{hashlib.sha256(blob_a).hexdigest()[:24]}"

        # 1. Explicit registration under base_b with blob_A, then auto-store of blob_B -> must NOT overwrite!
        cache.put("t1", base_b, blob_a)
        h_auto_b = cache.put_auto("t1", base_b, blob_b)
        self.assertEqual(h_auto_b, f"{base_b}_1")
        self.assertEqual(cache.get("t1", base_b), blob_a)
        self.assertEqual(cache.get("t1", h_auto_b), blob_b)
        # Repeated auto-store of identical blob_B deduplicates to the existing auto handle
        self.assertEqual(cache.put_auto("t1", base_b, blob_b), h_auto_b)

        # 2. Explicit registration under base_a with blob_A, then auto-store of identical blob_A -> must NOT alias!
        cache.put("t1", base_a, blob_a)
        h_auto_a = cache.put_auto("t1", base_a, blob_a)
        self.assertEqual(h_auto_a, f"{base_a}_1")
        self.assertTrue(cache.delete("t1", h_auto_a))
        self.assertEqual(cache.get("t1", base_a), blob_a)

        # 3. Anonymous tenant ("") is strictly isolated from literal tenant "default"!
        cache.put("default", "h-shared", blob_a)
        with self.assertRaises(dmk.DunnoMongrelKVError):
            cache.get("", "h-shared")
        self.assertFalse(cache.delete("", "h-shared"))
        self.assertEqual(cache.get("default", "h-shared"), blob_a)


class TestOfficialConformanceSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cdir = _find_conformance_dir()
        cls.vectors = json.loads((cls.cdir / "vectors.json").read_text(encoding="utf-8"))
        cls.mk = _require_canonical_mongrelkv()

    def test_all_11_positive_fixtures_and_exact_dequant_sha256(self) -> None:
        import numpy as np

        positives = self.vectors["positive"]
        self.assertEqual(len(positives), 11)
        for v in positives:
            with self.subTest(fixture=v["id"]):
                lp = self.mk.load_mongrelkv_page(
                    v["path"],
                    allowed_dir=self.cdir,
                    expected_crc32=v["crc32"],
                    expected_sha256=v["sha256"],
                )
                self.assertEqual(lp.nbytes, v["byte_len"])
                fmt = v["format"]
                if fmt == "MKKV":
                    if v["scope"] == "fa_5_11_17_23":
                        staged = dmk.stage_mkkv_for_gemma4([lp], pos_offset=0)
                        self.assertIsNotNone(staged.swa_skip_span)
                        self.assertEqual(staged.swa_skip_span, dmk.SwaSkipSpan(0, v["n_tokens"]))
                        h = hashlib.sha256()
                        for lid in v["layer_ids"]:
                            h.update(np.ascontiguousarray(staged.layers[lid].k_f32, dtype="<f4").tobytes())
                            h.update(np.ascontiguousarray(staged.layers[lid].v_f32, dtype="<f4").tobytes())
                        self.assertEqual(h.hexdigest(), v["dequant_f32_le_sha256"])
                    else:
                        # fa_plus_22 (includes local layer 22): verify all layers' k/v FP32 SHA-256
                        h = hashlib.sha256()
                        for lv in lp.page.layers:
                            h.update(np.ascontiguousarray(lv.k, dtype="<f4").tobytes())
                            h.update(np.ascontiguousarray(lv.v, dtype="<f4").tobytes())
                        self.assertEqual(h.hexdigest(), v["dequant_f32_le_sha256"])
                elif fmt == "MHSP":
                    staged = dmk.stage_mhsp_for_qwen4(lp)
                    self.assertEqual(staged.n_pos, v["n_pos"])
                    self.assertEqual(staged.n_layers, v["n_layers"])
                    h_kv = hashlib.sha256()
                    for lid in sorted(staged.qsa_kv.keys()):
                        h_kv.update(np.ascontiguousarray(staged.qsa_kv[lid][0], dtype="<f4").tobytes())
                        h_kv.update(np.ascontiguousarray(staged.qsa_kv[lid][1], dtype="<f4").tobytes())
                    h_st = hashlib.sha256()
                    for lid in sorted(staged.gdn_states.keys()):
                        h_st.update(np.ascontiguousarray(staged.gdn_states[lid][1], dtype="<f4").tobytes())
                    self.assertEqual(h_kv.hexdigest(), v["decoded_kv_f32_le_sha256"])
                    self.assertEqual(h_st.hexdigest(), v["decoded_state_f32_le_sha256"])
                    self.assertEqual(
                        hashlib.sha256(np.ascontiguousarray(staged.ple_conv_f32, dtype="<f4").tobytes()).hexdigest(),
                        v["ple_conv_f32_le_sha256"],
                    )
                elif fmt == "CHSP":
                    staged = dmk.stage_chsp_for_nemotron(lp)
                    self.assertEqual(staged.n_pos, v["n_pos"])
                    self.assertEqual(staged.n_mamba, v["n_mamba"])
                    self.assertEqual(staged.n_attn, v["n_attn"])
                    h_kv = hashlib.sha256()
                    for k_arr, v_arr in staged.attn_kv:
                        h_kv.update(np.ascontiguousarray(k_arr, dtype="<f4").tobytes())
                        h_kv.update(np.ascontiguousarray(v_arr, dtype="<f4").tobytes())
                    h_ssm = hashlib.sha256()
                    for _, ssm_arr in staged.mamba_states:
                        h_ssm.update(np.ascontiguousarray(ssm_arr, dtype="<f4").tobytes())
                    self.assertEqual(h_kv.hexdigest(), v["decoded_kv_f32_le_sha256"])
                    self.assertEqual(h_ssm.hexdigest(), v["decoded_ssm_f32_le_sha256"])
                    self.assertEqual(
                        hashlib.sha256(np.ascontiguousarray(staged.last_hidden_f32, dtype="<f4").tobytes()).hexdigest(),
                        v["last_hidden_f32_le_sha256"],
                    )

    def test_all_33_negative_binary_fixtures_rejected(self) -> None:
        negatives = self.vectors["negative"]
        self.assertEqual(len(negatives), 33)
        for v in negatives:
            with self.subTest(fixture=v["id"]):
                blob = (self.cdir / v["path"]).read_bytes()
                self.assertEqual(len(blob), v["byte_len"])
                with self.assertRaises(self.mk.MongrelKVError):
                    self.mk.parse_mongrelkv_page(blob)

    def test_all_3_rope_conformance_vectors_and_unrotated_dims(self) -> None:
        import numpy as np

        rope_vecs = self.vectors["rope"]
        self.assertEqual(len(rope_vecs), 3)
        for v in rope_vecs:
            with self.subTest(fixture=v["id"]):
                in_raw = (self.cdir / v["input_f32_path"]).read_bytes()
                exp_raw = (self.cdir / v["expected_f32_path"]).read_bytes()
                self.assertEqual(hashlib.sha256(in_raw).hexdigest(), v["input_sha256"])
                self.assertEqual(hashlib.sha256(exp_raw).hexdigest(), v["expected_sha256"])
                arr_in = np.frombuffer(in_raw, dtype="<f4").reshape(v["n_vectors"], v["head_dim"]).copy()
                arr_exp = np.frombuffer(exp_raw, dtype="<f4").reshape(v["n_vectors"], v["head_dim"]).copy()
                arr_out = self.mk.rebase_partial_rope_keys(
                    arr_in,
                    delta_pos=v["delta_pos"],
                    rope_dim=v["rope_dim"],
                    rope_base=v["rope_base"],
                    rope_type=v["style"],
                    freq_scale=v["freq_scale"],
                )
                max_err = float(np.max(np.abs(arr_out - arr_exp)))
                self.assertLessEqual(max_err, v["max_abs_tol"])
                # Exact bit-identity on unrotated dimensions!
                for lo, hi in v["unrotated_exact_ranges"]:
                    self.assertTrue(
                        np.array_equal(arr_out[:, lo:hi].view(np.uint32), arr_in[:, lo:hi].view(np.uint32))
                    )

    def test_security_golden_hmac_bound_bundle_and_cache_salt(self) -> None:
        sec = self.vectors["security"]
        # Compact & pretty golden HMAC
        hg = sec["hmac_golden"]
        for mp in (hg["manifest_path"], hg["pretty_manifest_path"]):
            m_obj = self.mk.parse_strict_json_object((self.cdir / mp).read_bytes(), mp)
            got = self.mk.verify_manifest_hmac(m_obj, hg["hmac_key_utf8"])
            self.assertEqual(got, hg["expected_hmac_hex"])

        # Bound bundle via MongrelKVPolicy + prepare_mongrel_kv_chat_request
        bb = sec["bound_bundle"]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            key_file = _make_hmac_key_file(root, bb["hmac_key_utf8"].encode("utf-8"))
            bfp_src = self.cdir / bb["base_fingerprint_path"]
            pol = dmk.MongrelKVPolicy.build(
                allowed_dirs=[str(self.cdir)],
                arch="gemma4",
                hmac_key_file=str(key_file),
                base_fingerprint=str(bfp_src),
                system_prompt_sha256=bb["expected_system_prompt_sha256"],
            )
            self.assertEqual(pol.expected_vo_basis if hasattr(pol, "expected_vo_basis") else pol.expected_base_fingerprint, bb["expected_vo_basis_sha256"])
            self.assertIs(pol.expected_is_oscar_rv_folded, bb["expected_is_oscar_rv_folded"])

            sys_prompt = "You are a concise, faithful assistant answering from memory."
            self.assertEqual(self.mk.compute_system_prompt_sha256(sys_prompt), bb["expected_system_prompt_sha256"])

            req_body = {
                "model": "Gemma-4",
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": "Recall."},
                ],
                "enable_thinking": False,
                "mongrel_kv": {"page_path": bb["page_path"], "pos_offset": 16},
            }
            prep = dmk.prepare_mongrel_kv_chat_request(
                json.dumps(req_body).encode("utf-8"),
                policy=pol,
                effective_model_profile="generic",
                backend_model="Gemma-4",
                backend_name="Gemma-4",
                supported_efforts=("none", "high"),
                base_model="Gemma-4",
                model_suffix=None,
            )
            self.assertEqual(prep.format_name, "MKKV")
            self.assertEqual(prep.page_sha256s, (bb["expected_page_sha256"],))
            self.assertEqual(prep.page_crc32s, (bb["expected_crc32"],))
            self.assertTrue(prep.cache_salt.startswith("mongrelkv:"))
            self.assertEqual(len(prep.cache_salt), len("mongrelkv:") + 64)

            # Negative security vectors: wrong system prompt, wrong base_fingerprint downgrade attempt, unbound HMAC, duplicate/unknown manifest
            bad_sys_req = dict(req_body)
            bad_sys_req["messages"] = [{"role": "system", "content": "tampered"}, {"role": "user", "content": "hi"}]
            with self.assertRaises(dmk.DunnoMongrelKVError):
                dmk.prepare_mongrel_kv_chat_request(
                    json.dumps(bad_sys_req).encode("utf-8"),
                    policy=pol,
                    effective_model_profile="generic",
                    backend_model="Gemma-4",
                    backend_name="Gemma-4",
                    supported_efforts=("none",),
                    base_model="Gemma-4",
                    model_suffix=None,
                )

            # Attempt request-level base_fingerprint downgrade -> MUST FAIL CLOSED!
            downgrade_req = dict(req_body)
            downgrade_req["mongrel_kv"] = {
                "page_path": bb["page_path"],
                "base_fingerprint": "f" * 64,
            }
            with self.assertRaises(dmk.DunnoMongrelKVError):
                dmk.prepare_mongrel_kv_chat_request(
                    json.dumps(downgrade_req).encode("utf-8"),
                    policy=pol,
                    effective_model_profile="generic",
                    backend_model="Gemma-4",
                    backend_name="Gemma-4",
                    supported_efforts=("none",),
                    base_model="Gemma-4",
                    model_suffix=None,
                )

        # Official negative_security fixtures
        for ns in self.vectors["negative_security"]:
            with self.subTest(neg_sec=ns["id"]):
                nid = ns["id"]
                if nid == "corrupt_crc32":
                    with self.assertRaises(self.mk.MongrelKVError):
                        self.mk.load_mongrelkv_page(
                            ns["page_path"], allowed_dir=self.cdir, expected_crc32=ns["expected_crc32"]
                        )
                elif nid == "wrong_hmac_key":
                    m_obj = self.mk.parse_strict_json_object((self.cdir / ns["manifest_path"]).read_bytes(), nid)
                    with self.assertRaises(self.mk.MongrelKVError):
                        self.mk.verify_manifest_hmac(m_obj, ns["wrong_hmac_key_utf8"])
                elif nid == "system_prompt_sha256_mismatch":
                    with self.assertRaises(self.mk.MongrelKVError):
                        self.mk.load_mongrelkv_page(
                            ns["page_path"],
                            allowed_dir=self.cdir,
                            expected_system_prompt_sha256=ns["wrong_system_prompt_sha256"],
                        )
                elif nid == "base_fingerprint_mismatch":
                    with self.assertRaises(self.mk.MongrelKVError):
                        self.mk.load_mongrelkv_page(
                            ns["page_path"],
                            allowed_dir=self.cdir,
                            expected_base_fingerprint=ns["wrong_vo_basis_sha256"],
                        )
                elif nid == "manifest_less_provenance_bypass":
                    with tempfile.TemporaryDirectory() as td:
                        shutil.copy2(self.cdir / ns["page_path"], Path(td) / "bare.mkkv")
                        with self.assertRaises(self.mk.MongrelKVError):
                            self.mk.load_mongrelkv_page(
                                "bare.mkkv",
                                allowed_dir=td,
                                expected_system_prompt_sha256=ns["expected_system_prompt_sha256"],
                                expected_base_fingerprint=ns["expected_vo_basis_sha256"],
                            )
                elif nid == "unbound_hmac_manifest":
                    with self.assertRaises(self.mk.MongrelKVError):
                        self.mk.load_mongrelkv_page(
                            ns["page_path"],
                            allowed_dir=self.cdir,
                            manifest_path=ns["manifest_path"],
                            hmac_key=ns["hmac_key_utf8"],
                        )
                elif nid == "unknown_field_manifest":
                    m_obj = self.mk.parse_strict_json_object((self.cdir / ns["manifest_path"]).read_bytes(), nid)
                    with self.assertRaises(self.mk.MongrelKVError):
                        self.mk.verify_manifest_hmac(m_obj, ns["hmac_key_utf8"])
                elif nid == "duplicate_key_manifest":
                    with self.assertRaises(self.mk.MongrelKVError):
                        self.mk.parse_strict_json_object((self.cdir / ns["manifest_path"]).read_bytes(), nid)

        # Normative §5 cache_salt_golden vector
        csg = sec["cache_salt_golden"]
        got_salt = self.mk.compute_prefix_cache_isolation_salt(
            csg["tenant_id"],
            csg["page_sha256s"],
            system_prompt_sha256=csg["system_prompt_sha256"],
            base_fingerprint=csg["base_fingerprint"],
            pos_offset=csg["pos_offset"],
        )
        self.assertEqual(got_salt, csg["expected_salt"])

        # Numeric parity Q8_0 direct division boundary
        import numpy as np
        np_vec = self.vectors["numeric_parity"]["q8_0_direct_division_boundary"]
        arr = np.array(np_vec["input_f32_32"], dtype=np.float32).reshape(1, 1, 32)
        enc = self.mk.encode_hybrid_kv_tensor(arr, self.mk.Qwen4KvType.Q8_0)
        self.assertEqual(enc.hex(), np_vec["expected_q8_0_hex"])


class TestHydrationEmptySwaAndRollback(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cdir = _find_conformance_dir()
        cls.mk = _require_canonical_mongrelkv()

    def test_gemma4_coverage_v_only_and_rope_rebase(self) -> None:
        import numpy as np

        lp = self.mk.load_mongrelkv_page("positive/mkkv_v2_mixed_l23q8_restq4.mkkv", allowed_dir=self.cdir)
        staged0 = dmk.stage_mkkv_for_gemma4([lp], pos_offset=0)
        staged16 = dmk.stage_mkkv_for_gemma4([lp], pos_offset=16, rope_dim=128, rope_base=1_000_000.0)
        self.assertEqual(staged16.swa_skip_span, dmk.SwaSkipSpan(16, 20))
        # V is unchanged; K rotated dims change and unrotated dims stay identical!
        self.assertTrue(np.array_equal(staged0.layers[5].v_f32, staged16.layers[5].v_f32))
        self.assertFalse(np.array_equal(staged0.layers[5].k_f32[..., :64], staged16.layers[5].k_f32[..., :64]))
        self.assertTrue(np.array_equal(staged0.layers[5].k_f32[..., 64:256], staged16.layers[5].k_f32[..., 64:256]))

        # Incomplete global coverage -> fail closed
        with self.assertRaises(dmk.DunnoMongrelKVError):
            dmk.stage_mkkv_for_gemma4([lp], total_layers=30, global_layer_ids=(5, 11, 17, 23, 29))

        # Bolt canonical `fa_plus_22` (global + layer 22) succeeds at pos_offset=0 with 19 unpopulated SWA layers,
        # fails closed at non-zero pos_offset, and non-fa_plus_22 partial local SWA still fails closed!
        lp_p22 = self.mk.load_mongrelkv_page("positive/mkkv_v1_fa_plus_22_int4.mkkv", allowed_dir=self.cdir)
        staged_p22 = dmk.stage_mkkv_for_gemma4([lp_p22], total_layers=24, global_layer_ids=(5, 11, 17, 23))
        self.assertTrue(staged_p22.has_swa_layers)
        self.assertIn(22, staged_p22.layers)
        self.assertEqual(len(staged_p22.unpopulated_swa_layers), 19)
        self.assertNotIn(22, staged_p22.unpopulated_swa_layers)
        self.assertIsNotNone(staged_p22.swa_skip_span)
        with self.assertRaises(dmk.DunnoMongrelKVError):
            dmk.stage_mkkv_for_gemma4([lp_p22], pos_offset=4, total_layers=24, global_layer_ids=(5, 11, 17, 23))
        import dataclasses as _dc
        bad_partial_page = _dc.replace(lp_p22.page, scope="full_0_23")
        with self.assertRaises(dmk.DunnoMongrelKVError):
            dmk.stage_mkkv_for_gemma4([bad_partial_page], total_layers=24, global_layer_ids=(5, 11, 17, 23))

        # k_eq_v / v_only -> fail closed
        with self.assertRaises(dmk.DunnoMongrelKVError):
            dmk.stage_mkkv_for_gemma4([lp], k_eq_v=True)
        with self.assertRaises(dmk.DunnoMongrelKVError):
            dmk.stage_mkkv_for_gemma4([lp], v_only=True)

        # [P1-2] captured_token_origin (P_orig): delta_pos = pos_offset - P_orig!
        # When pos_offset == P_orig == 16, delta_pos MUST be 0 (exact zero rotation).
        # When pos_offset == 20 and P_orig == 16, delta_pos == +4 (matches pos_offset=4 from origin 0).
        lp_orig16 = self.mk.LoadedMongrelKVPage(
            page=lp.page,
            sha256=lp.sha256,
            crc32=lp.crc32,
            nbytes=lp.nbytes,
            manifest={"captured_token_origin": 16},
            source_path=lp.source_path,
        )
        staged_zero_delta = dmk.stage_mkkv_for_gemma4([lp_orig16], pos_offset=16, rope_dim=128, rope_base=1_000_000.0)
        self.assertTrue(np.array_equal(staged_zero_delta.layers[5].k_f32, staged0.layers[5].k_f32))
        staged_plus4_from_0 = dmk.stage_mkkv_for_gemma4([lp], pos_offset=4, rope_dim=128, rope_base=1_000_000.0)
        staged_plus4_from_16 = dmk.stage_mkkv_for_gemma4([lp_orig16], pos_offset=20, rope_dim=128, rope_base=1_000_000.0)
        self.assertTrue(np.array_equal(staged_plus4_from_16.layers[5].k_f32, staged_plus4_from_0.layers[5].k_f32))

        # [P1-1] Local-SWA MKKV page with pos_offset > 0 or multi-page stacking MUST fail closed!
        full_layers = {}
        for lid in range(24):
            hd = 512 if lid in (5, 11, 17, 23) else 256
            full_layers[lid] = (
                np.zeros((2, 2, hd), dtype=np.float32),
                np.zeros((2, 2, hd), dtype=np.float32),
            )
        full_blob = self.mk.encode_mkkv_v1(
            scope="full_0_23",
            quant=self.mk.KvQuantKind.BF16,
            n_tokens=2,
            layers_kv=full_layers,
            n_kv_heads=2,
        )
        full_page = self.mk.parse_mkkv(full_blob)
        lp_full = self.mk.LoadedMongrelKVPage(
            page=full_page,
            sha256=self.mk.compute_sha256_hex(full_blob),
            crc32=self.mk.compute_crc32(full_blob),
            nbytes=len(full_blob),
            manifest=None,
            source_path=None,
        )
        # Valid at pos_offset=0 single page
        staged_full0 = dmk.stage_mkkv_for_gemma4([lp_full], pos_offset=0)
        self.assertIsNone(staged_full0.swa_skip_span)
        # pos_offset > 0 on full-SWA page -> fail closed!
        with self.assertRaises(dmk.DunnoMongrelKVError):
            dmk.stage_mkkv_for_gemma4([lp_full], pos_offset=8)
        # Multi-page stacking on full-SWA page -> fail closed!
        with self.assertRaises(dmk.DunnoMongrelKVError):
            dmk.stage_mkkv_for_gemma4([lp_full, lp_full], pos_offset=0)

    def test_empty_swa_nan_poison_zero_contamination(self) -> None:
        """Poisoning skipped SWA positions [6, 18) with NaN MUST produce exact finite output."""
        import numpy as np

        rng = np.random.default_rng(42)
        T, D = 24, 32
        q = rng.standard_normal(D).astype(np.float64)
        k_clean = rng.standard_normal((T, D)).astype(np.float64)
        v_clean = rng.standard_normal((T, D)).astype(np.float64)
        skip = dmk.SwaSkipSpan(start=6, end=18)

        k_poison = k_clean.copy()
        v_poison = v_clean.copy()
        k_poison[6:18, :] = np.nan
        v_poison[6:18, :] = np.nan

        out_clean = dmk.swa_attention_ref_f64(q, k_clean, v_clean, query_pos=23, window=24, skip_span=skip)
        out_poison = dmk.swa_attention_ref_f64(q, k_poison, v_poison, query_pos=23, window=24, skip_span=skip)
        self.assertTrue(np.all(np.isfinite(out_poison)))
        self.assertTrue(np.array_equal(out_clean, out_poison))

    def test_completions_unconditionally_rejects_system_prompt_sha256_even_empty(self) -> None:
        empty_sha = self.mk.compute_system_prompt_sha256("")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = self.cdir / "positive" / "mkkv_v1_bf16.mkkv"
            shutil.copy2(src, root / "p.mkkv")
            manifest = _make_canonical_manifest(
                dtype="bf16",
                quantization="bf16",
                system_prompt_sha256=empty_sha,
            )
            (root / "p.manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            lp = self.mk.load_mongrelkv_page("p.mkkv", allowed_dir=root)
            with self.assertRaises(dmk.DunnoMongrelKVError):
                dmk.validate_completions_mongrel_kv_request(loaded_pages=[lp])

    def test_speculative_rollback_guard(self) -> None:
        guard = dmk.SpeculativeRollbackGuard(
            hydrated_start_pos=8, hydrated_end_pos=24, is_hybrid_recurrent=False
        )
        # Rolling back post-hydration draft tokens succeeds cleanly
        self.assertEqual(guard.validate_rollback(24), 24)
        self.assertEqual(guard.validate_rollback(30), 30)
        # Rolling back into hydrated span fails closed!
        with self.assertRaises(dmk.DunnoMongrelKVError):
            guard.validate_rollback(23)
        with self.assertRaises(dmk.DunnoMongrelKVError):
            guard.validate_rollback(0)


class TestLiveProxyAdversarialAndEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cdir = _find_conformance_dir()
        cls.mk = _require_canonical_mongrelkv()

    def test_live_http_adversarial_security_and_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pages = root / "pages"
            pages.mkdir()
            outside = root / "outside"
            outside.mkdir()

            # Stage valid MKKV, MHSP, CHSP pages
            shutil.copy2(self.cdir / "positive" / "mkkv_v2_mixed_l23q8_restq4.mkkv", pages / "g4.mkkv")
            shutil.copy2(self.cdir / "positive" / "mhsp_v2_int8_g32.mhsp", pages / "q4.mhsp")
            shutil.copy2(self.cdir / "positive" / "chsp_v2_int8_g32.chsp", pages / "nem.chsp")
            shutil.copy2(self.cdir / "positive" / "mkkv_v1_bf16.mkkv", outside / "secret.mkkv")

            # Create adversarial filesystem traps: FIFO, symlink leaf, symlink parent dir
            os.mkfifo(pages / "trap.fifo")
            os.symlink(outside / "secret.mkkv", pages / "sym_leaf.mkkv")
            os.symlink(outside, pages / "sym_dir")

            # Create a 5 MiB .raw sidecar (> 4 MiB manifest cap, < 256 MiB page cap) with valid HMAC!
            raw_5mib = b"R" * (5 * 1024 * 1024)
            (pages / "bigraw.mkkv").write_bytes((pages / "g4.mkkv").read_bytes())
            (pages / "bigraw.raw").write_bytes(raw_5mib)
            hmac_key = b"dunno-live-test-hmac-key"
            key_file = _make_hmac_key_file(root, hmac_key)
            big_manifest = _make_canonical_manifest(
                content_hash=self.mk.compute_sha256_hex(raw_5mib),
                checksum=self.mk.compute_combined_page_checksum(raw_5mib, (pages / "bigraw.mkkv").read_bytes()),
                dtype="mixed_v2",
                quantization="mixed_v2",
                system_prompt_sha256=self.mk.compute_system_prompt_sha256("System A"),
                enable_thinking=False,
            )
            big_manifest["manifest_hmac_hex"] = self.mk.sign_manifest_hmac(big_manifest, hmac_key)
            (pages / "bigraw.manifest.json").write_text(json.dumps(big_manifest), encoding="utf-8")

            # 1. Default disabled proxy rejects mongrel_kv pre-stream HTTP 400 AND escapes standard cache_salt!
            up_ink = MockUpstreamServer(served_model="Inkling-2-Mini-Derisked")
            px_dis = LiveProxyHarness(
                dp.DunnoProxyConfig(
                    profile="5090",
                    backend=up_ink.url,
                    proxy_minimal_mode=True,
                    sse_early_headers_sec=0.05,
                )
            )
            try:
                st, ctype, j = px_dis.post_json(
                    "/v1/chat/completions",
                    {
                        "model": "Inkling-2-Mini-Derisked",
                        "stream": True,
                        "messages": [{"role": "user", "content": "hi"}],
                        "mongrel_kv": {"page_path": "g4.mkkv"},
                    },
                )
                self.assertEqual(st, 400)
                self.assertIn("application/json", ctype)
                self.assertEqual(len(up_ink.requests), 0)

                # Standard request with spoofed `mongrelkv:` cache_salt MUST be escaped to `standard:mongrelkv:`!
                st2, _, _ = px_dis.post_json(
                    "/v1/chat/completions",
                    {
                        "model": "Inkling-2-Mini-Derisked",
                        "messages": [{"role": "user", "content": "hello"}],
                        "cache_salt": "mongrelkv:deadbeef",
                    },
                )
                self.assertEqual(st2, 200)
                self.assertEqual(up_ink.requests[-1]["body"]["cache_salt"], "standard:mongrelkv:deadbeef")
                _, metrics = px_dis.get_json("/metrics")
                self.assertEqual(metrics["mongrel_kv_cache_salt_escaped"], 1)
                self.assertEqual(metrics["mongrel_kv_rejected"], 1)
            finally:
                px_dis.close()
                up_ink.close()

            # 2. Inkling-2 backend with allowlist enabled MUST still reject (even if client spoofs model="Qwen4-35B-A3B"!)
            up_ink2 = MockUpstreamServer(served_model="Inkling-2-Mini-Derisked")
            px_ink = LiveProxyHarness(
                dp.DunnoProxyConfig(
                    profile="5090",
                    backend=up_ink2.url,
                    mongrel_kv_dirs=(str(pages),),
                    mongrel_kv_arch="auto",
                )
            )
            try:
                st, _, _ = px_ink.post_json(
                    "/v1/chat/completions",
                    {
                        "model": "Qwen4-35B-A3B",  # spoofed client model!
                        "messages": [{"role": "user", "content": "hi"}],
                        "mongrel_kv": {"page_path": "q4.mhsp"},
                    },
                )
                self.assertEqual(st, 400)
                self.assertEqual(len(up_ink2.requests), 0)
            finally:
                px_ink.close()
                up_ink2.close()

            # 3. Gemma 4 live proxy in CONSENSUS MODE (`proxy_minimal_mode=False`) + dual secondary backend:
            #    verifies ZERO compaction, ZERO Quorum-2, ZERO py_tool injection, ZERO secondary failover,
            #    5 MiB .raw HMAC pass, FIFO/symlink/traversal/thinking/media/duplicate-key HTTP 400 pre-stream!
            up_g4 = MockUpstreamServer(served_model="Gemma-4-E4B")
            up_sec = MockUpstreamServer(served_model="Secondary-Other-Weights")
            px_g4 = LiveProxyHarness(
                dp.DunnoProxyConfig(
                    profile="6000",
                    backend=up_g4.url,
                    secondary_backend=up_sec.url,
                    proxy_minimal_mode=False,  # consensus mode active for standard turns!
                    nontool_py_tool=True,
                    context_compact=True,
                    context_compact_trigger_tokens=10,  # would aggressively compact standard turns!
                    small_cap_think_guard=True,
                    sse_early_headers_sec=0.05,
                    mongrel_kv_dirs=(str(pages),),
                    mongrel_kv_arch="gemma4",
                    mongrel_kv_hmac_key_file=str(key_file),
                )
            )
            try:
                # /health must NEVER leak HMAC secret
                st_h, h = px_g4.get_json("/health")
                self.assertEqual(st_h, 200)
                self.assertTrue(h["mongrel_kv"]["enabled"])
                self.assertTrue(h["mongrel_kv"]["hmac_required"])
                self.assertNotIn("dunno-live-test-hmac-key", json.dumps(h))

                # Valid 5 MiB .raw HMAC-bound MKKV turn (non-streaming AND streaming!)
                big_user_msg = "Z" * 8000  # larger than compact trigger=10 tokens -> proves compaction is bypassed!
                valid_req = {
                    "model": "Gemma-4-E4B",
                    "max_tokens": 256,  # <1024 -> would trigger small_cap_think_guard on standard turns!
                    "messages": [
                        {"role": "system", "content": "System A"},
                        {"role": "user", "content": big_user_msg},
                    ],
                    "mongrel_kv": {"page_path": "bigraw.mkkv", "pos_offset": 8, "tenant_id": "t1"},
                }
                st, ctype, resp_j = px_g4.post_json("/v1/chat/completions", valid_req)
                self.assertEqual(st, 200, resp_j)
                self.assertEqual(len(up_g4.requests), 1)  # single stream, ZERO Quorum-2!
                self.assertEqual(len(up_sec.requests), 0)
                sent = up_g4.requests[-1]["body"]
                self.assertIs(sent["enable_thinking"], False)
                self.assertNotIn("thinking_budget", sent)  # small_cap_think_guard bypassed!
                self.assertEqual(sent["messages"][0]["content"], "System A")  # _inject_py_system bypassed!
                self.assertEqual(sent["messages"][1]["content"], big_user_msg)  # compaction bypassed!
                self.assertTrue(sent["cache_salt"].startswith("mongrelkv:"))
                self.assertEqual(sent["mongrel_kv"]["expected_sha256"], self.mk.compute_sha256_hex((pages / "bigraw.mkkv").read_bytes()))
                self.assertEqual(resp_j["dunno_meta"]["route"], "mongrel_kv_isolated")
                self.assertFalse(resp_j["dunno_meta"]["compacted"])
                self.assertFalse(resp_j["dunno_meta"]["consensus"])
                self.assertEqual(resp_j["dunno_meta"]["mongrel_kv"]["swa_skip_span"], {"start": 8, "end": 12})

                # Valid SSE streaming turn
                st_s, ctype_s, body_s = px_g4.post_json("/v1/chat/completions", dict(valid_req, stream=True))
                self.assertEqual(st_s, 200)
                self.assertIn("text/event-stream", ctype_s)
                self.assertIn("hydrated-ok", body_s)
                self.assertIn("[DONE]", body_s)

                # Primary 500 error MUST NOT failover to secondary_backend!
                up_g4.status_code = 500
                st_500, _, _ = px_g4.post_json("/v1/chat/completions", valid_req)
                self.assertEqual(st_500, 500)
                self.assertEqual(len(up_sec.requests), 0)
                up_g4.status_code = 200

                # Adversarial HTTP 400 pre-stream tests (ALL with stream=True!)
                before_calls = len(up_g4.requests)
                attacks: List[Tuple[str, Any]] = [
                    ("fifo_nonblocking", dict(valid_req, stream=True, mongrel_kv={"page_path": "trap.fifo"})),
                    ("symlink_leaf", dict(valid_req, stream=True, mongrel_kv={"page_path": "sym_leaf.mkkv"})),
                    ("symlink_parent", dict(valid_req, stream=True, mongrel_kv={"page_path": "sym_dir/secret.mkkv"})),
                    ("dotdot_traversal", dict(valid_req, stream=True, mongrel_kv={"page_path": "../outside/secret.mkkv"})),
                    ("absolute_path", dict(valid_req, stream=True, mongrel_kv={"page_path": str(pages / "bigraw.mkkv")})),
                    ("tilde_path", dict(valid_req, stream=True, mongrel_kv={"page_path": "~/bigraw.mkkv"})),
                    ("backslash_path", dict(valid_req, stream=True, mongrel_kv={"page_path": "sub\\bigraw.mkkv"})),
                    ("inline_disabled", dict(valid_req, stream=True, mongrel_kv={"page_b64": base64.b64encode((pages / "g4.mkkv").read_bytes()).decode("ascii")})),
                    ("cross_arch_mhsp", dict(valid_req, stream=True, mongrel_kv={"page_path": "q4.mhsp"})),
                    ("cross_arch_chsp", dict(valid_req, stream=True, mongrel_kv={"page_path": "nem.chsp"})),
                    ("enable_thinking_true", dict(valid_req, stream=True, enable_thinking=True)),
                    ("enable_thinking_str", dict(valid_req, stream=True, enable_thinking="false")),
                    ("thinking_empty_dict", dict(valid_req, stream=True, thinking={})),
                    ("thinking_disabled_pos_budget", dict(valid_req, stream=True, thinking={"type": "disabled", "budget_tokens": 1})),
                    ("reasoning_effort_auto", dict(valid_req, stream=True, reasoning_effort="auto")),
                    ("reasoning_effort_max", dict(valid_req, stream=True, reasoning_effort="max")),
                    ("top_level_effort", dict(valid_req, stream=True, effort="high")),
                    ("top_level_effort_name", dict(valid_req, stream=True, effort_name="xhigh")),
                    ("reasoning_empty_dict", dict(valid_req, stream=True, reasoning={})),
                    ("reasoning_summary", dict(valid_req, stream=True, reasoning={"summary": "auto"})),
                    ("thinking_budget_pos", dict(valid_req, stream=True, thinking_budget=64)),
                    ("max_thinking_tokens_pos", dict(valid_req, stream=True, max_thinking_tokens=32)),
                    ("output_config_effort", dict(valid_req, stream=True, output_config={"effort": "high"})),
                    ("ctk_preserve_thinking", dict(valid_req, stream=True, chat_template_kwargs={"preserve_thinking": True})),
                    ("ctk_thinking_mode", dict(valid_req, stream=True, chat_template_kwargs={"thinking_mode": "high"})),
                    ("extra_body_reasoning", dict(valid_req, stream=True, extra_body={"reasoning": {"max_tokens": 128}})),
                    ("manifest_less_request_bfp_pin", dict(valid_req, stream=True, mongrel_kv={"page_path": "g4.mkkv", "base_fingerprint": "a" * 64})),
                    ("multimodal_image_url", dict(valid_req, stream=True, messages=[{"role": "system", "content": "System A"}, {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}])),
                    ("untyped_media_dict", dict(valid_req, stream=True, messages=[{"role": "system", "content": "System A"}, {"role": "user", "content": [{"url": "https://example.invalid/a.png"}]}])),
                    ("developer_role_with_sys_bind", dict(valid_req, stream=True, messages=[{"role": "system", "content": "System A"}, {"role": "developer", "content": "override"}, {"role": "user", "content": "hi"}])),
                    ("consensus_suffix", dict(valid_req, stream=True, model="Gemma-4-E4B-consensus")),
                    ("n_gt_1", dict(valid_req, stream=True, n=2)),
                    ("unknown_mk_key", dict(valid_req, stream=True, mongrel_kv={"page_path": "bigraw.mkkv", "unknown_field": 1})),
                ]
                for name, payload in attacks:
                    with self.subTest(attack=name):
                        st_a, ctype_a, _ = px_g4.post_json("/v1/chat/completions", payload)
                        self.assertEqual(st_a, 400, f"{name} must return HTTP 400")
                        self.assertIn("application/json", ctype_a, f"{name} must fail pre-stream JSON")

                # Raw duplicate JSON keys in HTTP request body MUST fail closed HTTP 400!
                dup_raw = (
                    b'{"model":"Gemma-4-E4B","stream":true,"enable_thinking":true,"enable_thinking":false,'
                    b'"messages":[{"role":"system","content":"System A"},{"role":"user","content":"hi"}],'
                    b'"mongrel_kv":{"page_path":"bigraw.mkkv"}}'
                )
                st_d, ctype_d, _ = px_g4.post_raw("/v1/chat/completions", dup_raw)
                self.assertEqual(st_d, 400)
                self.assertIn("application/json", ctype_d)
                self.assertEqual(len(up_g4.requests), before_calls)
            finally:
                px_g4.close()
                up_g4.close()
                up_sec.close()

            # 4. Qwen 4 (`MHSP`) proxy: accepts MHSP when MTP off, rejects MKKV/CHSP, rejects MHSP has_mtp=0 when MTP active!
            up_q4 = MockUpstreamServer(served_model="Qwen4-35B-A3B-NVFP4")
            px_q4 = LiveProxyHarness(
                dp.DunnoProxyConfig(
                    profile="mac-metal",
                    model_profile="qwen4_moe",
                    backend=up_q4.url,
                    mongrel_kv_dirs=(str(pages),),
                    mongrel_kv_arch="auto",
                    mongrel_kv_mtp_active=False,
                )
            )
            px_q4_mtp = LiveProxyHarness(
                dp.DunnoProxyConfig(
                    profile="mac-metal",
                    model_profile="qwen4_moe",
                    backend=up_q4.url,
                    mongrel_kv_dirs=(str(pages),),
                    mongrel_kv_arch="auto",
                    mongrel_kv_mtp_active=True,
                )
            )
            try:
                q4_req = {
                    "model": "Qwen4-35B-A3B-NVFP4",
                    "messages": [{"role": "user", "content": "hi"}],
                    "mongrel_kv": {"page_path": "q4.mhsp"},
                }
                st_ok, _, j_ok = px_q4.post_json("/v1/chat/completions", q4_req)
                self.assertEqual(st_ok, 200, j_ok)
                self.assertEqual(j_ok["dunno_meta"]["mongrel_kv"]["format"], "MHSP")
                self.assertEqual(j_ok["dunno_meta"]["mongrel_kv"]["arch"], "qwen4")

                # Non-zero pos_offset on hybrid MHSP -> HTTP 400
                st_po, _, _ = px_q4.post_json(
                    "/v1/chat/completions",
                    dict(q4_req, mongrel_kv={"page_path": "q4.mhsp", "pos_offset": 4}),
                )
                self.assertEqual(st_po, 400)

                # Cross-arch MKKV on qwen4 -> HTTP 400
                st_xm, _, _ = px_q4.post_json(
                    "/v1/chat/completions",
                    dict(q4_req, mongrel_kv={"page_path": "g4.mkkv"}),
                )
                self.assertEqual(st_xm, 400)

                # MTP active with has_mtp=0 MHSP -> fail closed HTTP 400!
                st_mtp, _, _ = px_q4_mtp.post_json("/v1/chat/completions", q4_req)
                self.assertEqual(st_mtp, 400)
            finally:
                px_q4.close()
                px_q4_mtp.close()
                up_q4.close()

            # 5. Nemotron-H (`CHSP`) proxy: accepts CHSP v2, rejects MKKV/MHSP, supports opt-in inline base64!
            up_nem = MockUpstreamServer(served_model="Nemotron-H-30B")
            px_nem = LiveProxyHarness(
                dp.DunnoProxyConfig(
                    profile="5090",
                    backend=up_nem.url,
                    mongrel_kv_allow_inline=True,
                    mongrel_kv_arch="nemotron",
                )
            )
            try:
                chsp_b64 = base64.b64encode((pages / "nem.chsp").read_bytes()).decode("ascii")
                st_n, _, j_n = px_nem.post_json(
                    "/v1/chat/completions",
                    {
                        "model": "Nemotron-H-30B",
                        "messages": [{"role": "user", "content": "hi"}],
                        "mongrel_kv": {"page_b64": chsp_b64},
                    },
                )
                self.assertEqual(st_n, 200, j_n)
                self.assertEqual(j_n["dunno_meta"]["mongrel_kv"]["format"], "CHSP")
                self.assertEqual(j_n["dunno_meta"]["mongrel_kv"]["arch"], "nemotron")

                # Disk page_path rejected when no allowlist dir configured (inline-only mode)
                st_nd, _, _ = px_nem.post_json(
                    "/v1/chat/completions",
                    {
                        "model": "Nemotron-H-30B",
                        "messages": [{"role": "user", "content": "hi"}],
                        "mongrel_kv": {"page_path": "nem.chsp"},
                    },
                )
                self.assertEqual(st_nd, 400)
            finally:
                px_nem.close()
                up_nem.close()

            # 6. [P0-1] & [P1-1] Live HTTP regressions:
            #    (a) Unsigned client-supplied inline manifest MUST fail closed HTTP 400 (cannot forge provenance!).
            #    (b) Local-SWA MKKV page (fa_plus_22) with pos_offset > 0 or multi-page stacking MUST fail closed HTTP 400!
            shutil.copy2(self.cdir / "positive" / "mkkv_v1_fa_plus_22_int4.mkkv", pages / "swa_l22.mkkv")
            up_g4_inl = MockUpstreamServer(served_model="Gemma-4-E4B")
            px_g4_inl = LiveProxyHarness(
                dp.DunnoProxyConfig(
                    profile="5090",
                    backend=up_g4_inl.url,
                    mongrel_kv_dirs=(str(pages),),
                    mongrel_kv_allow_inline=True,
                    mongrel_kv_arch="gemma4",
                    mongrel_kv_base_fingerprint="a" * 64,
                    mongrel_kv_is_oscar_rv_folded=True,
                    mongrel_kv_system_prompt_sha256=self.mk.compute_system_prompt_sha256("Pinned Sys"),
                )
            )
            try:
                g4_bytes = (pages / "g4.mkkv").read_bytes()
                forged_raw = b"forged raw text"
                forged_manifest = _make_canonical_manifest(
                    content_hash=self.mk.compute_sha256_hex(forged_raw),
                    checksum=self.mk.compute_combined_page_checksum(forged_raw, g4_bytes),
                    system_prompt_sha256=self.mk.compute_system_prompt_sha256("Pinned Sys"),
                )
                forged_manifest["base_fingerprint"] = {
                    "schema": "mindfall.base_vo_fingerprint.v2",
                    "vo_basis_sha256": "a" * 64,
                    "is_oscar_rv_folded": True,
                }
                st_forge, _, _ = px_g4_inl.post_json(
                    "/v1/chat/completions",
                    {
                        "model": "Gemma-4-E4B",
                        "messages": [
                            {"role": "system", "content": "Pinned Sys"},
                            {"role": "user", "content": "hi"},
                        ],
                        "mongrel_kv": {
                            "page_b64": base64.b64encode(g4_bytes).decode("ascii"),
                            "raw_b64": base64.b64encode(forged_raw).decode("ascii"),
                            "manifest": forged_manifest,
                        },
                    },
                )
                self.assertEqual(st_forge, 400)
                self.assertEqual(len(up_g4_inl.requests), 0)
            finally:
                px_g4_inl.close()
                up_g4_inl.close()

            up_g4_swa = MockUpstreamServer(served_model="Gemma-4-E4B")
            px_g4_swa = LiveProxyHarness(
                dp.DunnoProxyConfig(
                    profile="5090",
                    backend=up_g4_swa.url,
                    mongrel_kv_dirs=(str(pages),),
                    mongrel_kv_arch="gemma4",
                )
            )
            try:
                # Local-SWA MKKV with pos_offset > 0 -> HTTP 400!
                st_swa_po, _, _ = px_g4_swa.post_json(
                    "/v1/chat/completions",
                    {
                        "model": "Gemma-4-E4B",
                        "messages": [{"role": "user", "content": "hi"}],
                        "mongrel_kv": {"page_path": "swa_l22.mkkv", "pos_offset": 8},
                    },
                )
                self.assertEqual(st_swa_po, 400)
                # Multi-page stacking with local-SWA MKKV -> HTTP 400!
                st_swa_mp, _, _ = px_g4_swa.post_json(
                    "/v1/chat/completions",
                    {
                        "model": "Gemma-4-E4B",
                        "messages": [{"role": "user", "content": "hi"}],
                        "mongrel_kv": {"page_paths": ["swa_l22.mkkv", "swa_l22.mkkv"], "pos_offset": 0},
                    },
                )
                self.assertEqual(st_swa_mp, 400)
                self.assertEqual(len(up_g4_swa.requests), 0)
            finally:
                px_g4_swa.close()
                up_g4_swa.close()

    def test_props_page_cache_put_delete_and_hybrid_staging_enhancements(self) -> None:
        # 1. Staging fa_plus_22 at delta_pos == 0 succeeds, and non-ascending MHSP + QSA indexer + CHSP checks work!
        fa_p22 = self.mk.load_mongrelkv_page(
            "mkkv_v1_fa_plus_22_int4.mkkv", allowed_dir=self.cdir / "positive"
        )
        staged_p22 = dmk.stage_mkkv_for_gemma4([fa_p22], pos_offset=0)
        self.assertTrue(staged_p22.has_swa_layers)
        self.assertIn(22, staged_p22.layers)

        mhsp_lp = self.mk.load_mongrelkv_page(
            "mhsp_v2_int8_g32.mhsp", allowed_dir=self.cdir / "positive"
        )
        # Reversed non-ascending layer_id ordering MUST succeed (canonical MHSP-v2.md)!
        import dataclasses as _dc
        rev_mhsp = _dc.replace(mhsp_lp.page, layers=tuple(reversed(mhsp_lp.page.layers)))
        staged_q4 = dmk.stage_mhsp_for_qwen4(rev_mhsp)
        self.assertEqual(len(staged_q4.qsa_kv), mhsp_lp.page.header.n_qsa)
        self.assertEqual(len(staged_q4.gdn_states), mhsp_lp.page.header.n_gdn)
        self.assertEqual(len(staged_q4.qsa_indexers), mhsp_lp.page.header.n_qsa)

        # Non-zero captured_token_origin MUST fail closed on both MHSP and CHSP!
        class _BadOrigin:
            page = mhsp_lp.page
            captured_token_origin = 4

        with self.assertRaises(dmk.DunnoMongrelKVError):
            dmk.stage_mhsp_for_qwen4(_BadOrigin())

        chsp_lp = self.mk.load_mongrelkv_page(
            "chsp_v2_int8_g32.chsp", allowed_dir=self.cdir / "positive"
        )
        staged_c3 = dmk.stage_chsp_for_nemotron(chsp_lp)
        self.assertEqual(staged_c3.n_mamba, chsp_lp.page.header.n_mamba)
        self.assertEqual(staged_c3.n_attn, chsp_lp.page.header.n_attn)
        with self.assertRaises(dmk.DunnoMongrelKVError):
            dmk.stage_chsp_for_nemotron(chsp_lp, expected_rope_dim=chsp_lp.page.header.rope_dim + 1)

        # Pure-NoPE Cascade 3 / Nemotron-H MUST reject legacy non-zero rope_dim (e.g., 84) fail-closed!
        import dataclasses
        bad_chsp_hdr = dataclasses.replace(chsp_lp.page.header, rope_dim=84)
        bad_chsp_page = dataclasses.replace(chsp_lp.page, header=bad_chsp_hdr)
        with self.assertRaises(dmk.DunnoMongrelKVError):
            dmk.stage_chsp_for_nemotron(bad_chsp_page)
        nem_policy = dmk.MongrelKVPolicy.build(allow_inline=True, arch="nemotron")
        with self.assertRaises(dmk.DunnoMongrelKVError):
            dmk._validate_arch_format_match(self.mk, bad_chsp_page, "nemotron", nem_policy)

        # 2. Live HTTP /props + POST /v1/mongrelkv/pages (opt-in allow_inline gate, binary & JSON, tenant binding, DELETE)!
        with tempfile.TemporaryDirectory() as td:
            pages = Path(td)
            g4_bytes = (self.cdir / "positive" / "mkkv_v2_mixed_l23q8_restq4.mkkv").read_bytes()
            up_g4 = MockUpstreamServer(served_model="Gemma-4-E4B")

            # 2a. Disk-dir-only mode (mongrel_kv_allow_inline=False) MUST reject /v1/mongrelkv/pages uploads
            #     and truthfully advertise supports_mongrel_kv_page_cache=False!
            px_disk_only = LiveProxyHarness(
                dp.DunnoProxyConfig(
                    profile="5090",
                    backend=up_g4.url,
                    mongrel_kv_dirs=(str(pages),),
                    mongrel_kv_allow_inline=False,
                    mongrel_kv_arch="gemma4",
                )
            )
            try:
                st_p0, props0 = px_disk_only.get_json("/props")
                self.assertEqual(st_p0, 200)
                self.assertTrue(props0["supports_mongrel_kv"])
                self.assertFalse(props0["supports_mongrel_kv_page_cache"])
                self.assertFalse(props0["supports_mongrel_kv_binary_put"])

                st_deny, _, _ = px_disk_only.post_json(
                    "/v1/mongrelkv/pages",
                    {
                        "page_handle": "h-bypass",
                        "mongrel_kv_v2_b64": base64.b64encode(g4_bytes).decode("ascii"),
                    },
                )
                self.assertEqual(st_deny, 400)
            finally:
                px_disk_only.close()

            # 2b. With mongrel_kv_allow_inline=True, /v1/mongrelkv/pages + tenant binding work end-to-end
            px = LiveProxyHarness(
                dp.DunnoProxyConfig(
                    profile="5090",
                    backend=up_g4.url,
                    mongrel_kv_dirs=(str(pages),),
                    mongrel_kv_allow_inline=True,
                    mongrel_kv_arch="gemma4",
                )
            )
            try:
                st_props, props = px.get_json("/props")
                self.assertEqual(st_props, 200)
                self.assertTrue(props["supports_mongrel_kv"])
                self.assertTrue(props["supports_mongrel_kv_v2"])
                self.assertTrue(props["supports_mongrel_kv_page_cache"])
                self.assertTrue(props["supports_mongrel_kv_binary_put"])
                self.assertTrue(props["supports_mongrel_kv_kv_min_pos"])
                self.assertEqual(props["mongrel_kv_format"], "mkkv")

                # Binary PUT under tenant-a
                import urllib.error
                import urllib.request
                req_bin = urllib.request.Request(
                    f"http://127.0.0.1:{px.port}" + "/v1/mongrelkv/pages",
                    data=g4_bytes,
                    method="POST",
                    headers={
                        "Content-Type": "application/octet-stream",
                        "X-Tenant-Id": "tenant-a",
                        "X-MongrelKV-Handle": "h-bin",
                    },
                )
                with urllib.request.urlopen(req_bin, timeout=10) as resp:
                    self.assertEqual(resp.status, 200)
                    put_j = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(put_j["stored"])
                self.assertEqual(put_j["page_handle"], "h-bin")
                self.assertEqual(put_j["format"], "mkkv")

                # Hydrate via page_handle as tenant-a -> 200; as tenant-b -> 400!
                st_ok, _, _ = px.post_json(
                    "/v1/chat/completions",
                    {
                        "model": "Gemma-4-E4B",
                        "messages": [{"role": "user", "content": "hi"}],
                        "mongrel_kv": {"page_handle": "h-bin", "tenant_id": "tenant-a"},
                    },
                )
                self.assertEqual(st_ok, 200)

                st_cross, _, _ = px.post_json(
                    "/v1/chat/completions",
                    {
                        "model": "Gemma-4-E4B",
                        "messages": [{"role": "user", "content": "hi"}],
                        "mongrel_kv": {"page_handle": "h-bin", "tenant_id": "tenant-b"},
                    },
                )
                self.assertEqual(st_cross, 400)

                # Conflicting X-Tenant-Id header vs mongrel_kv.tenant_id MUST fail closed HTTP 400!
                st_hdr_conflict, _, _ = px.post_json(
                    "/v1/chat/completions",
                    {
                        "model": "Gemma-4-E4B",
                        "messages": [{"role": "user", "content": "hi"}],
                        "mongrel_kv": {"page_handle": "h-bin", "tenant_id": "tenant-a"},
                    },
                    headers={"X-Tenant-Id": "tenant-b"},
                )
                self.assertEqual(st_hdr_conflict, 400)

                # JSON PUT with conflicting X-Tenant-Id header vs JSON tenant_id MUST fail closed HTTP 400!
                st_put_conflict, _, _ = px.post_json(
                    "/v1/mongrelkv/pages",
                    {
                        "page_handle": "h-conflict",
                        "tenant_id": "tenant-b",
                        "mongrel_kv_v2_b64": base64.b64encode(g4_bytes).decode("ascii"),
                    },
                    headers={"X-Tenant-Id": "tenant-a"},
                )
                self.assertEqual(st_put_conflict, 400)

                # JSON PUT under tenant-b
                st_jput, _, jput = px.post_json(
                    "/v1/mongrelkv/pages",
                    {
                        "page_handle": "h-json",
                        "tenant_id": "tenant-b",
                        "mongrel_kv_v2_b64": base64.b64encode(g4_bytes).decode("ascii"),
                    },
                )
                self.assertEqual(st_jput, 200)
                self.assertEqual(jput["page_handle"], "h-json")

                # Cross-tenant DELETE -> 404; owning-tenant DELETE -> 200!
                req_del_bad = urllib.request.Request(
                    f"http://127.0.0.1:{px.port}" + "/v1/mongrelkv/pages/h-bin",
                    method="DELETE",
                    headers={"X-Tenant-Id": "tenant-b"},
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx_err:
                    urllib.request.urlopen(req_del_bad, timeout=10)
                try:
                    self.assertEqual(ctx_err.exception.code, 404)
                finally:
                    ctx_err.exception.close()

                req_del_ok = urllib.request.Request(
                    f"http://127.0.0.1:{px.port}" + "/v1/mongrelkv/pages/h-bin",
                    method="DELETE",
                    headers={"X-Tenant-Id": "tenant-a"},
                )
                with urllib.request.urlopen(req_del_ok, timeout=10) as resp_del:
                    self.assertEqual(resp_del.status, 200)
                    del_j = json.loads(resp_del.read().decode("utf-8"))
                self.assertTrue(del_j["deleted"])

                # 2c. Literal tenant "default" is strictly isolated from anonymous (omitted X-Tenant-Id)
                st_def_put, _, _ = px.post_json(
                    "/v1/mongrelkv/pages",
                    {
                        "page_handle": "h-default-only",
                        "mongrel_kv_v2_b64": base64.b64encode(g4_bytes).decode("ascii"),
                    },
                    headers={"X-Tenant-Id": "default"},
                )
                self.assertEqual(st_def_put, 200)
                # Omitting X-Tenant-Id and tenant_id MUST NOT read or delete tenant "default"'s page!
                st_anon_get, _, _ = px.post_json(
                    "/v1/chat/completions",
                    {
                        "model": "Gemma-4-E4B",
                        "messages": [{"role": "user", "content": "hi"}],
                        "mongrel_kv": {"page_handle": "h-default-only"},
                    },
                )
                self.assertEqual(st_anon_get, 400)
                req_anon_del = urllib.request.Request(
                    f"http://127.0.0.1:{px.port}/v1/mongrelkv/pages/h-default-only",
                    method="DELETE",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx_anon_del:
                    urllib.request.urlopen(req_anon_del, timeout=10)
                try:
                    self.assertEqual(ctx_anon_del.exception.code, 404)
                finally:
                    ctx_anon_del.exception.close()

                # 2d. Auto-generated handle on POST /v1/mongrelkv/pages must NEVER overwrite explicit handle
                g4_alt_bytes = (self.cdir / "positive" / "mkkv_v1_bf16.mkkv").read_bytes()
                target_auto_name = f"mk_{hashlib.sha256(g4_bytes).hexdigest()[:24]}"
                st_exp, _, r_exp = px.post_json(
                    "/v1/mongrelkv/pages",
                    {
                        "page_handle": target_auto_name,
                        "tenant_id": "t-coll",
                        "mongrel_kv_v2_b64": base64.b64encode(g4_alt_bytes).decode("ascii"),
                    },
                )
                self.assertEqual(st_exp, 200)
                self.assertEqual(r_exp["page_handle"], target_auto_name)
                st_auto, _, r_auto = px.post_json(
                    "/v1/mongrelkv/pages",
                    {
                        "tenant_id": "t-coll",
                        "mongrel_kv_v2_b64": base64.b64encode(g4_bytes).decode("ascii"),
                    },
                )
                self.assertEqual(st_auto, 200)
                self.assertEqual(r_auto["page_handle"], f"{target_auto_name}_1")
                self.assertEqual(px.state.mongrel_kv_page_cache.get("t-coll", target_auto_name), g4_alt_bytes)
                self.assertEqual(px.state.mongrel_kv_page_cache.get("t-coll", r_auto["page_handle"]), g4_bytes)

                # 2e. Conflicting duplicate X-Tenant-Id HTTP headers MUST fail closed HTTP 400 on ALL 3 endpoints!
                def _raw_dup_tenant_req(method: str, path: str, body_bytes: bytes, ctype: str = "application/json") -> int:
                    conn = http.client.HTTPConnection("127.0.0.1", px.port, timeout=10.0)
                    try:
                        conn.putrequest(method, path)
                        conn.putheader("Content-Type", ctype)
                        conn.putheader("Content-Length", str(len(body_bytes)))
                        conn.putheader("X-Tenant-Id", "tenant-a")
                        conn.putheader("X-Tenant-Id", "tenant-b")
                        conn.endheaders(body_bytes)
                        resp = conn.getresponse()
                        resp.read()
                        return resp.status
                    finally:
                        conn.close()

                self.assertEqual(
                    _raw_dup_tenant_req("POST", "/v1/mongrelkv/pages", g4_bytes, ctype="application/octet-stream"),
                    400,
                )
                self.assertEqual(
                    _raw_dup_tenant_req("DELETE", "/v1/mongrelkv/pages/h-json", b""),
                    400,
                )
                chat_raw = json.dumps({
                    "model": "Gemma-4-E4B",
                    "messages": [{"role": "user", "content": "hi"}],
                    "mongrel_kv": {"page_handle": "h-json"},
                }).encode("utf-8")
                self.assertEqual(
                    _raw_dup_tenant_req("POST", "/v1/chat/completions", chat_raw),
                    400,
                )
            finally:
                px.close()
                up_g4.close()

            # 3. Prior standard request with spoofed Qwen4 model MUST NOT poison MongrelKV arch gating on Inkling-2!
            shutil.copy2(self.cdir / "positive" / "mhsp_v2_int8_g32.mhsp", pages / "q4_poison.mhsp")
            up_ink_poison = MockUpstreamServer(served_model="Inkling-2-Mini-Derisked")
            px_ink_poison = LiveProxyHarness(
                dp.DunnoProxyConfig(
                    profile="5090",
                    backend=up_ink_poison.url,
                    backend_name="my-local-gpu",
                    mongrel_kv_dirs=(str(pages),),
                    mongrel_kv_arch="auto",
                )
            )
            try:
                st_std, _, _ = px_ink_poison.post_json(
                    "/v1/chat/completions",
                    {
                        "model": "Qwen4-35B-A3B",
                        "messages": [{"role": "user", "content": "standard turn"}],
                    },
                )
                self.assertEqual(st_std, 200)
                calls_before_mk = len(up_ink_poison.requests)
                st_mk_poison, _, _ = px_ink_poison.post_json(
                    "/v1/chat/completions",
                    {
                        "model": "my-local-gpu",
                        "messages": [{"role": "user", "content": "hi"}],
                        "mongrel_kv": {"page_path": "q4_poison.mhsp"},
                    },
                )
                self.assertEqual(st_mk_poison, 400)
                self.assertEqual(len(up_ink_poison.requests), calls_before_mk)
            finally:
                px_ink_poison.close()
                up_ink_poison.close()


class TestFastValidationAndCacheReuse(unittest.TestCase):
    """Verify fast zero-materialization validation parity and zero-reparse/rehash page_handle cache hits."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cdir = _find_conformance_dir()
        cls.vectors = json.loads((cls.cdir / "vectors.json").read_text(encoding="utf-8"))
        cls.mk = _require_canonical_mongrelkv()

    def test_fast_validator_parity_all_conformance_vectors(self) -> None:
        # 1. All 11 official positive fixtures: metadata matches canonical parse_mongrelkv_page 100%
        for v in self.vectors["positive"]:
            with self.subTest(positive=v["id"]):
                blob = (self.cdir / v["path"]).read_bytes()
                canonical = self.mk.parse_mongrelkv_page(blob)
                fast = dmk.validate_mongrelkv_page_fast(blob, mk=self.mk)
                # Also accept sliced memoryview cleanly
                padded = b"\xAA\xBB" + blob + b"\xCC"
                fast_mv = dmk.validate_mongrelkv_page_fast(
                    memoryview(padded)[2 : 2 + len(blob)], mk=self.mk
                )
                self.assertEqual(fast, fast_mv)
                self.assertEqual(fast.format_name, v["format"])
                if v["format"] == "MKKV":
                    self.assertEqual(fast.version, canonical.version)
                    self.assertEqual(fast.is_mixed_v2, canonical.is_mixed_v2)
                    self.assertEqual(fast.scope, canonical.scope)
                    self.assertEqual(fast.page_quant, canonical.page_quant)
                    self.assertEqual(fast.group_size, canonical.group_size)
                    self.assertEqual(fast.n_kv_heads, canonical.n_kv_heads)
                    self.assertEqual(fast.n_tokens, canonical.n_tokens)
                    self.assertEqual(fast.n_layers, len(canonical.layers))
                    self.assertEqual(fast.layer_ids, canonical.layer_ids)
                    self.assertEqual(fast.has_local_layers, canonical.has_local_layers)
                elif v["format"] == "MHSP":
                    self.assertEqual(fast.n_tokens, canonical.envelope.n_pos)
                    self.assertEqual(fast.n_layers, len(canonical.layers))
                    self.assertEqual(fast.has_mtp, canonical.header.has_mtp)
                    self.assertEqual(fast.envelope, canonical.envelope)
                else:
                    self.assertEqual(fast.n_tokens, canonical.envelope.n_pos)
                    self.assertEqual(
                        fast.n_layers, len(canonical.mamba_layers) + len(canonical.attn_layers)
                    )
                    self.assertEqual(fast.rope_dim, canonical.header.rope_dim)
                    self.assertEqual(fast.envelope, canonical.envelope)

        # 2. All 33 official negative fixtures: MUST fail closed with MongrelKVValidationError
        for v in self.vectors["negative"]:
            with self.subTest(negative=v["id"]):
                blob = (self.cdir / v["path"]).read_bytes()
                with self.assertRaises(self.mk.MongrelKVValidationError):
                    dmk.validate_mongrelkv_page_fast(blob, mk=self.mk)

    def test_fast_raw_byte_finiteness_all_quant_formats_and_structural_negatives(self) -> None:
        import struct as _st
        import numpy as np

        mk = self.mk

        # --- Direct raw-byte finiteness checks: FP32, FP16, BF16 ---
        # FP32 finite (0.0, -0.0, subnormal, max finite) vs +Inf, -Inf, qNaN, -qNaN, sNaN, bad align
        good_f32 = _st.pack("<4I", 0x00000000, 0x80000000, 0x00000001, 0x7F7FFFFF)
        dmk._validate_f32_bytes_finite(memoryview(good_f32), "f32", mk)
        for bad_bits in (0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00000, 0x7F800001):
            with self.assertRaises(mk.MongrelKVValidationError):
                dmk._validate_f32_bytes_finite(memoryview(_st.pack("<2I", 0x3F800000, bad_bits)), "f32", mk)
        with self.assertRaises(mk.MongrelKVValidationError):
            dmk._validate_f32_bytes_finite(memoryview(b"\x00\x00\x00"), "f32", mk)

        # FP16 finite vs +Inf, -Inf, qNaN, sNaN, -NaN, bad align
        good_f16 = _st.pack("<4H", 0x0000, 0x8000, 0x0001, 0x7BFF)
        dmk._validate_f16_bytes_finite(memoryview(good_f16), "f16", mk)
        for bad_bits in (0x7C00, 0xFC00, 0x7E00, 0x7C01, 0xFFFF):
            with self.assertRaises(mk.MongrelKVValidationError):
                dmk._validate_f16_bytes_finite(memoryview(_st.pack("<2H", 0x3C00, bad_bits)), "f16", mk)
        with self.assertRaises(mk.MongrelKVValidationError):
            dmk._validate_f16_bytes_finite(memoryview(b"\x00"), "f16", mk)

        # BF16 finite vs +Inf, -Inf, qNaN, sNaN, -NaN, bad align
        good_bf16 = _st.pack("<4H", 0x0000, 0x8000, 0x0001, 0x7F7F)
        dmk._validate_bf16_bytes_finite(memoryview(good_bf16), "bf16", mk)
        for bad_bits in (0x7F80, 0xFF80, 0x7FC0, 0x7F81, 0xFFFF):
            with self.assertRaises(mk.MongrelKVValidationError):
                dmk._validate_bf16_bytes_finite(memoryview(_st.pack("<2H", 0x3F80, bad_bits)), "bf16", mk)
        with self.assertRaises(mk.MongrelKVValidationError):
            dmk._validate_bf16_bytes_finite(memoryview(b"\x00"), "bf16", mk)

        # --- Hybrid Q8_0 (34-byte blocks) and Int8Group32 recurrent (with tail group) ---
        arr_q8 = np.linspace(-1.0, 1.0, 64, dtype=np.float32).reshape(1, 2, 32)
        q8_raw = mk.encode_hybrid_kv_tensor(arr_q8, mk.Qwen4KvType.Q8_0)
        dmk._validate_hybrid_kv_raw(memoryview(q8_raw), mk.Qwen4KvType.Q8_0, (1, 2, 32), "q8", mk)
        for bad_bits in (0x7C00, 0xFC00, 0x7E00):
            corrupt = bytearray(q8_raw)
            _st.pack_into("<H", corrupt, 34, bad_bits)  # 2nd block scale
            with self.assertRaises(mk.MongrelKVValidationError):
                dmk._validate_hybrid_kv_raw(memoryview(corrupt), mk.Qwen4KvType.Q8_0, (1, 2, 32), "q8", mk)
        with self.assertRaises(mk.MongrelKVValidationError):
            dmk._validate_hybrid_kv_raw(memoryview(q8_raw[:-1]), mk.Qwen4KvType.Q8_0, (1, 2, 32), "q8", mk)

        # Recurrent Int8Group32 with tail (32 + 5 = 37 elems)
        rec_arr = np.linspace(-2.0, 2.0, 37, dtype=np.float32)
        rec_raw = mk.quantize_recurrent_state(rec_arr, mk.HybridRecurrentQuant.INT8_G32)
        dmk._validate_recurrent_state_raw(memoryview(rec_raw), 37, mk.HybridRecurrentQuant.INT8_G32, "rec", mk)
        # Tail NaN scale, negative scale, -128 element, zero-scale non-zero element
        tail_off = 34
        for mut_fn in (
            lambda b: _st.pack_into("<H", b, tail_off, 0x7E00),
            lambda b: _st.pack_into("<H", b, tail_off, 0xBC00),
            lambda b: b.__setitem__(tail_off + 2, 0x80),
            lambda b: (_st.pack_into("<H", b, tail_off, 0x0000), b.__setitem__(tail_off + 2, 0x01)),
        ):
            bad_rec = bytearray(rec_raw)
            mut_fn(bad_rec)
            with self.assertRaises(mk.MongrelKVValidationError):
                dmk._validate_recurrent_state_raw(
                    memoryview(bad_rec), 37, mk.HybridRecurrentQuant.INT8_G32, "rec", mk
                )

        # --- Full MKKV v1 (BF16, INT8_G32, INT4_G32) and MKKV v2 (mixed) positive & negative parity ---
        rng = np.random.default_rng(77)
        layers_kv = {
            lid: (
                rng.standard_normal((2, 2, 64), dtype=np.float32) * 0.5,
                rng.standard_normal((2, 2, 64), dtype=np.float32) * 0.5,
            )
            for lid in (5, 11, 17, 23)
        }
        b_bf16 = mk.encode_mkkv_v1(scope="fa_5_11_17_23", quant=mk.KvQuantKind.BF16, n_tokens=2, layers_kv=layers_kv, n_kv_heads=2)
        b_i8 = mk.encode_mkkv_v1(scope="fa_5_11_17_23", quant=mk.KvQuantKind.INT8_G32, n_tokens=2, layers_kv=layers_kv, n_kv_heads=2)
        b_i4 = mk.encode_mkkv_v1(scope="fa_5_11_17_23", quant=mk.KvQuantKind.INT4_G32, n_tokens=2, layers_kv=layers_kv, n_kv_heads=2)
        b_v2 = mk.encode_mkkv_v2(
            scope="fa_5_11_17_23",
            n_tokens=2,
            layers_kv=layers_kv,
            layer_quants={5: mk.KvQuantKind.BF16, 11: mk.KvQuantKind.INT4_G32, 17: mk.KvQuantKind.INT4_G32, 23: mk.KvQuantKind.INT8_G32},
            n_kv_heads=2,
        )
        for valid_blob in (b_bf16, b_i8, b_i4, b_v2):
            m = dmk.validate_mongrelkv_page_fast(valid_blob, mk=mk)
            self.assertEqual(m.format_name, "MKKV")
            self.assertEqual(m.n_tokens, 2)
            self.assertEqual(m.n_layers, 4)

        # Negative MKKV mutations: every single one MUST fail identically in fast AND canonical validators!
        def _corrupt(base: bytes, mutator: Any) -> bytes:
            ba = bytearray(base)
            mutator(ba)
            return bytes(ba)

        # Offsets in v1 layer[0]: header=20, desc=22 -> payload starts at 42
        # For BF16 (2*2*64 = 256 elems -> k_len=512, v_len=512, scales=0): V starts at 42+512=554
        # For INT8_G32 (k_len=256, v_len=256, ks_len=16, vs_len=16): K at 42, V at 298, KS at 554, VS at 570
        # For INT4_G32 (k_len=128, v_len=128, ks_len=16, vs_len=16): K at 42, V at 170, KS at 298, VS at 314
        neg_cases: List[Tuple[str, bytes]] = [
            ("empty", b""),
            ("short_magic", b"MK"),
            ("bad_magic", b"NOPE" + b_bf16[4:]),
            ("trunc_header", b_bf16[:19]),
            ("trunc_desc", b_bf16[:30]),
            ("trunc_payload", b_bf16[:-1]),
            ("trailing_byte", b_bf16 + b"\x00"),
            ("bad_version", _corrupt(b_bf16, lambda b: _st.pack_into("<H", b, 4, 3))),
            ("bad_scope", _corrupt(b_bf16, lambda b: b.__setitem__(6, 99))),
            ("v1_bad_quant", _corrupt(b_bf16, lambda b: b.__setitem__(7, 3))),
            ("v1_bad_group_size", _corrupt(b_i8, lambda b: _st.pack_into("<H", b, 8, 16))),
            ("zero_heads", _corrupt(b_bf16, lambda b: _st.pack_into("<H", b, 10, 0))),
            ("zero_tokens", _corrupt(b_bf16, lambda b: _st.pack_into("<I", b, 12, 0))),
            ("bad_n_layers", _corrupt(b_bf16, lambda b: _st.pack_into("<H", b, 16, 3))),
            ("nonzero_flags", _corrupt(b_bf16, lambda b: _st.pack_into("<H", b, 18, 1))),
            ("v1_bad_is_global_val", _corrupt(b_bf16, lambda b: b.__setitem__(24, 2))),
            ("v1_nonzero_res", _corrupt(b_bf16, lambda b: b.__setitem__(25, 1))),
            ("v1_oob_k_len", _corrupt(b_bf16, lambda b: _st.pack_into("<I", b, 26, 0xFFFFFFFF))),
            ("v1_mismatched_v_len", _corrupt(b_bf16, lambda b: _st.pack_into("<I", b, 30, 510))),
            ("v1_mismatched_ks_len", _corrupt(b_i8, lambda b: _st.pack_into("<I", b, 34, 8))),
            ("bf16_v_nan", _corrupt(b_bf16, lambda b: _st.pack_into("<H", b, 554, 0x7FC0))),
            ("bf16_v_neg_inf", _corrupt(b_bf16, lambda b: _st.pack_into("<H", b, 556, 0xFF80))),
            ("i8_vs_nan", _corrupt(b_i8, lambda b: _st.pack_into("<H", b, 570, 0x7E00))),
            ("i8_vs_inf", _corrupt(b_i8, lambda b: _st.pack_into("<H", b, 570, 0x7C00))),
            ("i8_vs_neg", _corrupt(b_i8, lambda b: _st.pack_into("<H", b, 570, 0xBC00))),
            ("i8_vs_neg_zero", _corrupt(b_i8, lambda b: _st.pack_into("<H", b, 570, 0x8000))),
            ("i8_v_min_i8", _corrupt(b_i8, lambda b: b.__setitem__(298, 0x80))),
            ("i8_zero_scale_nonzero_v", _corrupt(b_i8, lambda b: (_st.pack_into("<H", b, 570, 0x0000), b.__setitem__(298, 0x01)))),
            ("i4_ks_nan", _corrupt(b_i4, lambda b: _st.pack_into("<H", b, 298, 0x7E00))),
            ("i4_vs_inf", _corrupt(b_i4, lambda b: _st.pack_into("<H", b, 314, 0x7C00))),
            ("i4_vs_neg_inf", _corrupt(b_i4, lambda b: _st.pack_into("<H", b, 314, 0xFC00))),
            ("v2_bad_hdr_quant", _corrupt(b_v2, lambda b: b.__setitem__(7, 0x01))),
            ("v2_bad_hdr_gsize", _corrupt(b_v2, lambda b: _st.pack_into("<H", b, 8, 32))),
            ("v2_layer_quant_0", _corrupt(b_v2, lambda b: b.__setitem__(24, 0))),
            ("v2_layer_quant_4", _corrupt(b_v2, lambda b: b.__setitem__(24, 4))),
            ("v2_layer_bad_gsize", _corrupt(b_v2, lambda b: b.__setitem__(25, 32))),  # layer 5 is bf16 -> gs must be 0
            ("v2_layer_res0", _corrupt(b_v2, lambda b: b.__setitem__(26, 1))),
            ("v2_layer_res1", _corrupt(b_v2, lambda b: b.__setitem__(27, 1))),
        ]
        for label, bad_blob in neg_cases:
            with self.subTest(neg=label):
                with self.assertRaises(mk.MongrelKVValidationError):
                    mk.parse_mongrelkv_page(bad_blob)
                with self.assertRaises(mk.MongrelKVValidationError):
                    dmk.validate_mongrelkv_page_fast(bad_blob, mk=mk)

        # Also verify malformed blob fails closed through handle_put_page_request (HTTP 400)
        pol = dmk.MongrelKVPolicy.build(allow_inline=True, arch="gemma4")
        cache = dmk.MongrelKVPageCache(max_entries=8, max_total_bytes=16 * 1024 * 1024)
        for label in ("bf16_v_nan", "i8_vs_neg", "i4_vs_inf", "v1_oob_k_len", "v2_layer_quant_0"):
            bad_blob = dict(neg_cases)[label]
            code, body = dmk.handle_put_page_request(
                bad_blob,
                content_type="application/octet-stream",
                headers={"X-Tenant-Id": "t1", "X-MongrelKV-Handle": f"bad_{label}"},
                policy=pol,
                page_cache=cache,
                effective_model_profile="generic",
                backend_model="Gemma-4-E4B",
                backend_name="Gemma-4-E4B",
            )
            self.assertEqual(code, 400, f"{label} must return HTTP 400: {body}")
        self.assertEqual(len(cache), 0)

    def test_page_handle_cache_hit_skips_reparse_and_rehash_while_enforcing_security(self) -> None:
        mk = self.mk
        g4_bytes = (self.cdir / "positive" / "mkkv_v2_mixed_l23q8_restq4.mkkv").read_bytes()
        g4_alt_bytes = (self.cdir / "positive" / "mkkv_v1_bf16.mkkv").read_bytes()
        mhsp_bytes = (self.cdir / "positive" / "mhsp_v2_int8_g32.mhsp").read_bytes()
        chsp_bytes = (self.cdir / "positive" / "chsp_v2_int8_g32.chsp").read_bytes()

        exp_sha = hashlib.sha256(g4_bytes).hexdigest()
        exp_crc = mk.compute_crc32(g4_bytes)

        pol_g4 = dmk.MongrelKVPolicy.build(allow_inline=True, arch="gemma4")
        cache = dmk.MongrelKVPageCache(max_entries=8, max_total_bytes=64 * 1024 * 1024)

        # 1. Populate via handle_put_page_request (validates & hashes ONCE on PUT)
        code, put_resp = dmk.handle_put_page_request(
            g4_bytes,
            content_type="application/octet-stream",
            headers={"X-Tenant-Id": "tenant-a", "X-MongrelKV-Handle": "h-cached"},
            policy=pol_g4,
            page_cache=cache,
            effective_model_profile="generic",
            backend_model="Gemma-4-E4B",
            backend_name="Gemma-4-E4B",
        )
        self.assertEqual(code, 200, put_resp)
        entry = cache.get_entry("tenant-a", "h-cached")
        self.assertTrue(entry.is_validated)
        self.assertEqual(entry.format_name, "MKKV")
        self.assertEqual(entry.sha256, exp_sha)
        self.assertEqual(entry.crc32, exp_crc)
        self.assertIsNotNone(entry.metadata)

        # Also store same bytes under tenant-b to verify cross-tenant salt isolation
        code_b, _ = dmk.handle_put_page_request(
            g4_bytes,
            content_type="application/octet-stream",
            headers={"X-Tenant-Id": "tenant-b", "X-MongrelKV-Handle": "h-cached"},
            policy=pol_g4,
            page_cache=cache,
            effective_model_profile="generic",
            backend_model="Gemma-4-E4B",
            backend_name="Gemma-4-E4B",
        )
        self.assertEqual(code_b, 200)

        # 2. Spy on EVERY parse and page-hash entry point!
        counts: Dict[str, int] = {
            "mk_parse": 0,
            "mk_parse_mkkv": 0,
            "mk_verify_sec": 0,
            "mk_sha256": 0,
            "mk_crc32": 0,
            "fast_val": 0,
            "fast_val_mkkv": 0,
            "digests": 0,
            "zlib_crc32": 0,
        }
        orig_mk_parse = mk.parse_mongrelkv_page
        orig_mk_parse_mkkv = mk.parse_mkkv
        orig_mk_verify_sec = mk.verify_page_security
        orig_mk_sha256 = mk.compute_sha256_hex
        orig_mk_crc32 = mk.compute_crc32
        orig_fast_val = dmk.validate_mongrelkv_page_fast
        orig_fast_val_mkkv = dmk.validate_mkkv_page_fast
        orig_digests = dmk._compute_page_digests
        orig_zlib_crc32 = dmk.zlib.crc32

        def _spy(key: str, fn: Any) -> Any:
            def _wrapped(*a: Any, **kw: Any) -> Any:
                counts[key] += 1
                return fn(*a, **kw)
            return _wrapped

        mk.parse_mongrelkv_page = _spy("mk_parse", orig_mk_parse)
        mk.parse_mkkv = _spy("mk_parse_mkkv", orig_mk_parse_mkkv)
        mk.verify_page_security = _spy("mk_verify_sec", orig_mk_verify_sec)
        mk.compute_sha256_hex = _spy("mk_sha256", orig_mk_sha256)
        mk.compute_crc32 = _spy("mk_crc32", orig_mk_crc32)
        dmk.validate_mongrelkv_page_fast = _spy("fast_val", orig_fast_val)
        dmk.validate_mkkv_page_fast = _spy("fast_val_mkkv", orig_fast_val_mkkv)
        dmk._compute_page_digests = _spy("digests", orig_digests)
        dmk.zlib.crc32 = _spy("zlib_crc32", orig_zlib_crc32)

        try:
            def _prep(mk_obj: Dict[str, Any], *, policy: dmk.MongrelKVPolicy = pol_g4, arch_model: str = "Gemma-4-E4B", hdr_tenant: Optional[str] = None) -> dmk.PreparedMongrelKVRequest:
                raw_req = json.dumps({
                    "model": arch_model,
                    "messages": [{"role": "user", "content": "recall"}],
                    "mongrel_kv": mk_obj,
                }).encode("utf-8")
                return dmk.prepare_mongrel_kv_chat_request(
                    raw_req,
                    policy=policy,
                    effective_model_profile="generic",
                    backend_model=arch_model,
                    backend_name=arch_model,
                    supported_efforts=("none",),
                    base_model=arch_model,
                    model_suffix=None,
                    page_cache=cache,
                    header_tenant_id=hdr_tenant,
                )

            # Warm cache hits (with & without expected_sha256 / expected_crc32)
            prep1 = _prep({
                "page_handle": "h-cached",
                "tenant_id": "tenant-a",
                "expected_sha256": exp_sha,
                "expected_crc32": exp_crc,
                "pos_offset": 0,
            })
            prep2 = _prep({
                "page_handle": "h-cached",
                "tenant_id": "tenant-a",
                "pos_offset": 16,
            })
            prep_b = _prep({
                "page_handle": "h-cached",
                "tenant_id": "tenant-b",
                "pos_offset": 0,
            })

            self.assertEqual(prep1.format_name, "MKKV")
            self.assertEqual(prep1.page_sha256s, (exp_sha,))
            self.assertEqual(prep1.page_crc32s, (exp_crc,))
            self.assertEqual(prep1.swa_skip_span, dmk.SwaSkipSpan(0, 4))
            self.assertEqual(prep2.swa_skip_span, dmk.SwaSkipSpan(16, 20))
            # Normative §5 cache_salt isolation across pos_offset and tenant_id!
            self.assertNotEqual(prep1.cache_salt, prep2.cache_salt)
            self.assertNotEqual(prep1.cache_salt, prep_b.cache_salt)
            self.assertEqual(
                prep1.cache_salt,
                mk.compute_prefix_cache_isolation_salt("tenant-a", (exp_sha,), pos_offset=0),
            )

            # Security checks enforced on warm cache hits with ZERO re-parse/re-hash:
            # (a) Cross-tenant isolation
            with self.assertRaises(dmk.DunnoMongrelKVError):
                _prep({"page_handle": "h-cached", "tenant_id": "tenant-other"})
            # (b) Header/body tenant conflict
            with self.assertRaises(dmk.DunnoMongrelKVError):
                _prep({"page_handle": "h-cached", "tenant_id": "tenant-a"}, hdr_tenant="tenant-b")
            # (c) Digest mismatch (SHA-256 and CRC32)
            with self.assertRaises(dmk.DunnoMongrelKVError):
                _prep({"page_handle": "h-cached", "tenant_id": "tenant-a", "expected_sha256": "0" * 64})
            with self.assertRaises(dmk.DunnoMongrelKVError):
                _prep({"page_handle": "h-cached", "tenant_id": "tenant-a", "expected_crc32": exp_crc ^ 1})
            # (d) Manifest-requiring policies fail closed on manifest-less cached handles
            pol_bfp = dmk.MongrelKVPolicy.build(allow_inline=True, arch="gemma4", base_fingerprint="a" * 64)
            with self.assertRaises(dmk.DunnoMongrelKVError):
                _prep({"page_handle": "h-cached", "tenant_id": "tenant-a"}, policy=pol_bfp)
            pol_sys = dmk.MongrelKVPolicy.build(allow_inline=True, arch="gemma4", system_prompt_sha256="b" * 64)
            with self.assertRaises(dmk.DunnoMongrelKVError):
                _prep({"page_handle": "h-cached", "tenant_id": "tenant-a"}, policy=pol_sys)
            with tempfile.TemporaryDirectory() as td_hmac:
                kf = _make_hmac_key_file(Path(td_hmac), b"cache-test-hmac-key")
                pol_hmac = dmk.MongrelKVPolicy.build(
                    allow_inline=True, arch="gemma4", hmac_key_file=str(kf)
                )
                with self.assertRaises(dmk.DunnoMongrelKVError):
                    _prep({"page_handle": "h-cached", "tenant_id": "tenant-a"}, policy=pol_hmac)
            with self.assertRaises(dmk.DunnoMongrelKVError):
                _prep({"page_handle": "h-cached", "tenant_id": "tenant-a", "model_fingerprint": "c" * 64})
            # (e) Cross-architecture rejection on cached MKKV handle
            pol_q4 = dmk.MongrelKVPolicy.build(allow_inline=True, arch="qwen4")
            with self.assertRaises(dmk.DunnoMongrelKVError):
                _prep({"page_handle": "h-cached", "tenant_id": "tenant-a"}, policy=pol_q4, arch_model="Qwen4-35B-A3B")

            # Assert ZERO parse and ZERO hash calls across ALL warm cache hits & security rejections!
            self.assertEqual(
                counts,
                {k: 0 for k in counts},
                f"Warm page_handle hits must perform ZERO parse/hash calls, got {counts}",
            )

            # 3. Direct raw cache.put (unvalidated) validates & hashes ONCE lazily, then 0 on subsequent hits!
            cache.put("tenant-a", "h-lazy", g4_bytes)
            prep_lazy1 = _prep({"page_handle": "h-lazy", "tenant_id": "tenant-a"})
            self.assertEqual(prep_lazy1.page_sha256s, (exp_sha,))
            self.assertEqual(counts["fast_val"], 1)
            self.assertEqual(counts["digests"], 1)
            self.assertEqual(counts["mk_parse"], 0)
            self.assertEqual(counts["mk_verify_sec"], 0)

            prep_lazy2 = _prep({"page_handle": "h-lazy", "tenant_id": "tenant-a", "expected_sha256": exp_sha})
            self.assertEqual(prep_lazy2.page_sha256s, (exp_sha,))
            self.assertEqual(counts["fast_val"], 1)  # unchanged!
            self.assertEqual(counts["digests"], 1)  # unchanged!

            # Overwriting handle invalidates previous cached metadata/digests!
            alt_sha = hashlib.sha256(g4_alt_bytes).hexdigest()
            cache.put("tenant-a", "h-lazy", g4_alt_bytes)
            with self.assertRaises(dmk.DunnoMongrelKVError):
                _prep({"page_handle": "h-lazy", "tenant_id": "tenant-a", "expected_sha256": exp_sha})
            prep_alt = _prep({"page_handle": "h-lazy", "tenant_id": "tenant-a", "expected_sha256": alt_sha})
            self.assertEqual(prep_alt.page_sha256s, (alt_sha,))
        finally:
            mk.parse_mongrelkv_page = orig_mk_parse
            mk.parse_mkkv = orig_mk_parse_mkkv
            mk.verify_page_security = orig_mk_verify_sec
            mk.compute_sha256_hex = orig_mk_sha256
            mk.compute_crc32 = orig_mk_crc32
            dmk.validate_mongrelkv_page_fast = orig_fast_val
            dmk.validate_mkkv_page_fast = orig_fast_val_mkkv
            dmk._compute_page_digests = orig_digests
            dmk.zlib.crc32 = orig_zlib_crc32

        # 4. Hybrid MHSP & CHSP cached handles preserve envelope fingerprint binding and MTP gating with ZERO re-parse/re-hash
        pol_q4 = dmk.MongrelKVPolicy.build(allow_inline=True, arch="qwen4", mtp_active=False)
        pol_q4_mtp = dmk.MongrelKVPolicy.build(allow_inline=True, arch="qwen4", mtp_active=True)
        pol_nem = dmk.MongrelKVPolicy.build(allow_inline=True, arch="nemotron")

        c_q4, _ = dmk.handle_put_page_request(
            mhsp_bytes,
            content_type="application/octet-stream",
            headers={"X-Tenant-Id": "t-hyb", "X-MongrelKV-Handle": "h-mhsp"},
            policy=pol_q4,
            page_cache=cache,
            effective_model_profile="qwen4_moe",
            backend_model="Qwen4-35B-A3B",
            backend_name="Qwen4-35B-A3B",
        )
        self.assertEqual(c_q4, 200)
        c_nem, _ = dmk.handle_put_page_request(
            chsp_bytes,
            content_type="application/octet-stream",
            headers={"X-Tenant-Id": "t-hyb", "X-MongrelKV-Handle": "h-chsp"},
            policy=pol_nem,
            page_cache=cache,
            effective_model_profile="generic",
            backend_model="Nemotron-H-30B",
            backend_name="Nemotron-H-30B",
        )
        self.assertEqual(c_nem, 200)

        mhsp_env = cache.get_entry("t-hyb", "h-mhsp").metadata.envelope
        chsp_env = cache.get_entry("t-hyb", "h-chsp").metadata.envelope
        assert mhsp_env is not None and chsp_env is not None

        hyb_calls = [0]
        dmk.validate_mongrelkv_page_fast = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("unexpected re-parse"))
        dmk._compute_page_digests = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("unexpected re-hash"))
        try:
            # Matching envelope fingerprints succeed on warm MHSP & CHSP cache hits
            prep_mhsp = dmk.prepare_mongrel_kv_chat_request(
                json.dumps({
                    "model": "Qwen4-35B-A3B",
                    "messages": [{"role": "user", "content": "hi"}],
                    "mongrel_kv": {
                        "page_handle": "h-mhsp",
                        "tenant_id": "t-hyb",
                        "model_fingerprint": mhsp_env.model_fingerprint.hex(),
                        "tokenizer_fingerprint": mhsp_env.tokenizer_fingerprint.hex(),
                        "adapter_fingerprint": mhsp_env.adapter_fingerprint.hex(),
                        "prefix_token_sha256": mhsp_env.prefix_token_sha256.hex(),
                    },
                }).encode("utf-8"),
                policy=pol_q4,
                effective_model_profile="qwen4_moe",
                backend_model="Qwen4-35B-A3B",
                backend_name="Qwen4-35B-A3B",
                supported_efforts=("none",),
                base_model="Qwen4-35B-A3B",
                model_suffix=None,
                page_cache=cache,
            )
            self.assertEqual(prep_mhsp.format_name, "MHSP")
            hyb_calls[0] += 1

            # Mismatched model_fingerprint on cached MHSP -> fail closed!
            with self.assertRaises(dmk.DunnoMongrelKVError):
                dmk.prepare_mongrel_kv_chat_request(
                    json.dumps({
                        "model": "Qwen4-35B-A3B",
                        "messages": [{"role": "user", "content": "hi"}],
                        "mongrel_kv": {
                            "page_handle": "h-mhsp",
                            "tenant_id": "t-hyb",
                            "model_fingerprint": "f" * 64,
                        },
                    }).encode("utf-8"),
                    policy=pol_q4,
                    effective_model_profile="qwen4_moe",
                    backend_model="Qwen4-35B-A3B",
                    backend_name="Qwen4-35B-A3B",
                    supported_efforts=("none",),
                    base_model="Qwen4-35B-A3B",
                    model_suffix=None,
                    page_cache=cache,
                )

            # MTP active policy on cached MHSP (has_mtp=0) -> fail closed!
            with self.assertRaises(dmk.DunnoMongrelKVError):
                dmk.prepare_mongrel_kv_chat_request(
                    json.dumps({
                        "model": "Qwen4-35B-A3B",
                        "messages": [{"role": "user", "content": "hi"}],
                        "mongrel_kv": {"page_handle": "h-mhsp", "tenant_id": "t-hyb"},
                    }).encode("utf-8"),
                    policy=pol_q4_mtp,
                    effective_model_profile="qwen4_moe",
                    backend_model="Qwen4-35B-A3B",
                    backend_name="Qwen4-35B-A3B",
                    supported_efforts=("none",),
                    base_model="Qwen4-35B-A3B",
                    model_suffix=None,
                    page_cache=cache,
                )

            # Warm CHSP hit with matching envelope fingerprints succeeds; mismatch fails closed
            prep_chsp = dmk.prepare_mongrel_kv_chat_request(
                json.dumps({
                    "model": "Nemotron-H-30B",
                    "messages": [{"role": "user", "content": "hi"}],
                    "mongrel_kv": {
                        "page_handle": "h-chsp",
                        "tenant_id": "t-hyb",
                        "model_fingerprint": chsp_env.model_fingerprint.hex(),
                        "prefix_token_sha256": chsp_env.prefix_token_sha256.hex(),
                    },
                }).encode("utf-8"),
                policy=pol_nem,
                effective_model_profile="generic",
                backend_model="Nemotron-H-30B",
                backend_name="Nemotron-H-30B",
                supported_efforts=("none",),
                base_model="Nemotron-H-30B",
                model_suffix=None,
                page_cache=cache,
            )
            self.assertEqual(prep_chsp.format_name, "CHSP")
            with self.assertRaises(dmk.DunnoMongrelKVError):
                dmk.prepare_mongrel_kv_chat_request(
                    json.dumps({
                        "model": "Nemotron-H-30B",
                        "messages": [{"role": "user", "content": "hi"}],
                        "mongrel_kv": {
                            "page_handle": "h-chsp",
                            "tenant_id": "t-hyb",
                            "prefix_token_sha256": "0" * 64,
                        },
                    }).encode("utf-8"),
                    policy=pol_nem,
                    effective_model_profile="generic",
                    backend_model="Nemotron-H-30B",
                    backend_name="Nemotron-H-30B",
                    supported_efforts=("none",),
                    base_model="Nemotron-H-30B",
                    model_suffix=None,
                    page_cache=cache,
                )
            self.assertEqual(hyb_calls[0], 1)
        finally:
            dmk.validate_mongrelkv_page_fast = orig_fast_val
            dmk._compute_page_digests = orig_digests

        # 5. Cache eviction by max_entries & max_total_bytes maintains accurate total_bytes
        small_cache = dmk.MongrelKVPageCache(max_entries=2, max_total_bytes=len(g4_bytes) * 2)
        meta_g4 = dmk.validate_mongrelkv_page_fast(g4_bytes, mk=mk)
        small_cache.put("t1", "h1", g4_bytes, metadata=meta_g4, sha256=exp_sha, crc32=exp_crc)
        small_cache.put("t1", "h2", g4_bytes, metadata=meta_g4, sha256=exp_sha, crc32=exp_crc)
        self.assertEqual(len(small_cache), 2)
        self.assertEqual(small_cache.total_bytes, len(g4_bytes) * 2)
        small_cache.put("t1", "h3", g4_bytes, metadata=meta_g4, sha256=exp_sha, crc32=exp_crc)
        self.assertEqual(len(small_cache), 2)
        self.assertEqual(small_cache.total_bytes, len(g4_bytes) * 2)
        with self.assertRaises(dmk.DunnoMongrelKVError):
            small_cache.get_entry("t1", "h1")
        self.assertTrue(small_cache.get_entry("t1", "h2").is_validated)
        self.assertTrue(small_cache.get_entry("t1", "h3").is_validated)

    def test_gemma4_30l_60l_e2b_scope8_generic_global_and_24l_fail_closed(self) -> None:
        import struct

        mk = dmk.import_canonical_mongrelkv()

        def _mk_scope8(ver: int, nkv: int, ntok: int, lids: list[int], hd: int, v1_glob: int = 1) -> bytes:
            out = bytearray()
            out.extend(struct.pack("<4sHBBHHIHH", b"MKKV", ver, 8, 0 if ver == 1 else 0xFF, 0, nkv, ntok, len(lids), 0))
            dlen = ntok * nkv * hd * 2
            payload = b"\x80\x3f" * (dlen // 2)
            for lid in lids:
                if ver == 1:
                    out.extend(struct.pack("<HHBBIIII", lid, hd, v1_glob, 0, dlen, dlen, 0, 0))
                else:
                    out.extend(struct.pack("<HHBBBBIIII", lid, hd, 1, 0, 0, 0, dlen, dlen, 0, 0))
                out.extend(payload)
                out.extend(payload)
            return bytes(out)

        # 30L, 60L, E2B valid scope_id=8 pages
        for ver, nkv, lids in (
            (2, 2, [5, 11, 17, 23, 29]),
            (1, 4, [5, 11, 17, 23, 29, 35, 41, 47, 53, 59]),
            (2, 1, [4, 9, 14]),
        ):
            wire = _mk_scope8(ver, nkv, 4, lids, 512)
            meta = dmk.validate_mkkv_page_fast(wire, strict_bolt_geometry=False, mk=mk)
            self.assertEqual(meta.scope, "generic_global")
            self.assertEqual([lv.layer_id for lv in meta.layers], lids)
            self.assertFalse(meta.has_local_layers)
            with self.assertRaises(mk.MongrelKVValidationError):
                dmk.validate_mkkv_page_fast(wire, strict_bolt_geometry=True, mk=mk)

        # 24L page MUST fail closed when staged for 30L or 60L Gemma 4!
        import numpy as np
        l24 = {lid: (np.ones((4, 2, 512), np.float32), np.ones((4, 2, 512), np.float32)) for lid in (5, 11, 17, 23)}
        b24 = mk.encode_mkkv_v1(scope="fa_5_11_17_23", quant="bf16", n_tokens=4, layers_kv=l24, n_kv_heads=2, strict_bolt_geometry=False)
        p24 = mk.parse_mkkv(b24, strict_bolt_geometry=False)
        with self.assertRaises(dmk.DunnoMongrelKVError):
            dmk.stage_mkkv_for_gemma4([p24], total_layers=30, global_layer_ids=(5, 11, 17, 23, 29))
        with self.assertRaises(dmk.DunnoMongrelKVError):
            dmk.stage_mkkv_for_gemma4([p24], total_layers=60, global_layer_ids=(5, 11, 17, 23, 29, 35, 41, 47, 53, 59))

        # Negative scope_id=8 cases
        for bad in (
            _mk_scope8(2, 2, 1, [11, 5], 64),
            _mk_scope8(2, 2, 1, [5, 5], 64),
            _mk_scope8(1, 2, 1, [5, 11], 64, v1_glob=0),
            _mk_scope8(2, 2, 1, [], 64),
            _mk_scope8(2, 1, 1, list(range(65)), 32),
        ):
            with self.assertRaises(mk.MongrelKVValidationError):
                dmk.validate_mkkv_page_fast(bad, mk=mk)

    def test_toctou_digest_cache_reuse_in_place_overwrite_and_constraint_enforcement(self) -> None:
        """I6: Default mode reads confined bytes every turn, reuses verified summary on digest hit, and catches same-mtime TOCTOU overwrites."""
        from unittest import mock

        mk = _require_canonical_mongrelkv()
        cdir = _find_conformance_dir()
        sec = json.loads((cdir / "vectors.json").read_text(encoding="utf-8"))["security"]
        bb = sec["bound_bundle"]
        sys_prompt = "You are a concise, faithful assistant answering from memory."

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pages = root / "pages"
            pages.mkdir()
            page_dst = pages / "doc.mkkv"
            raw_dst = pages / "doc.raw"
            mf_dst = pages / "doc.manifest.json"
            shutil.copy2(cdir / bb["page_path"], page_dst)
            shutil.copy2(cdir / bb["raw_path"], raw_dst)
            shutil.copy2(cdir / bb["manifest_path"], mf_dst)

            key_file = _make_hmac_key_file(root, bb["hmac_key_utf8"].encode("utf-8"))
            bfp_src = cdir / bb["base_fingerprint_path"]
            pol = dmk.MongrelKVPolicy.build(
                allowed_dirs=[str(pages)],
                arch="gemma4",
                hmac_key_file=str(key_file),
                base_fingerprint=str(bfp_src),
                system_prompt_sha256=bb["expected_system_prompt_sha256"],
            )
            self.assertFalse(pol.immutable_page_cache)
            vcache = dmk.MongrelKVVerificationCache.from_policy(pol)

            def _run(mk_extra: Optional[Dict[str, Any]] = None, sys_text: str = sys_prompt) -> dmk.PreparedMongrelKVRequest:
                mk_obj: Dict[str, Any] = {"page_path": "doc.mkkv", "pos_offset": 16}
                if mk_extra:
                    mk_obj.update(mk_extra)
                body = {
                    "model": "Gemma-4",
                    "messages": [
                        {"role": "system", "content": sys_text},
                        {"role": "user", "content": "Recall."},
                    ],
                    "enable_thinking": False,
                    "mongrel_kv": mk_obj,
                }
                return dmk.prepare_mongrel_kv_chat_request(
                    json.dumps(body).encode("utf-8"),
                    policy=pol,
                    effective_model_profile="generic",
                    backend_model="Gemma-4",
                    backend_name="Gemma-4",
                    supported_efforts=("none",),
                    base_model="Gemma-4",
                    model_suffix=None,
                    verification_cache=vcache,
                )

            # Cold request populates TOCTOU-safe digest cache.
            prep1 = _run()
            self.assertEqual(prep1.page_sha256s, (bb["expected_page_sha256"],))
            st1 = vcache.stats()
            self.assertEqual(st1["digest_misses"], 1)
            self.assertEqual(st1["digest_hits"], 0)
            self.assertEqual(st1["digest_entries"], 1)

            # Warm hit MUST skip binary validation, manifest JSON parsing, and cold HMAC/security verify!
            with mock.patch.object(dmk, "validate_mongrelkv_page_fast", side_effect=AssertionError("digest hit must not re-parse page")), \
                 mock.patch.object(dmk, "_verify_cold_page_security", side_effect=AssertionError("digest hit must not re-verify cold security")), \
                 mock.patch.object(mk, "parse_strict_json_object", side_effect=mk.parse_strict_json_object) as spy_json:
                prep2 = _run({"expected_crc32": bb["expected_crc32"], "expected_sha256": bb["expected_page_sha256"]})
                self.assertEqual(prep2.cache_salt, prep1.cache_salt)
                # Only request body JSON is parsed, never the sidecar manifest!
                self.assertEqual(spy_json.call_count, 1)

                # Per-request constraints MUST still fail closed on warm digest cache hits!
                with self.assertRaises(dmk.DunnoMongrelKVError):
                    _run({"expected_crc32": bb["expected_crc32"] ^ 1})
                with self.assertRaises(dmk.DunnoMongrelKVError):
                    _run({"expected_sha256": "0" * 64})
                with self.assertRaises(dmk.DunnoMongrelKVError):
                    _run({"min_policy_generation": 999999})
                with self.assertRaises(dmk.DunnoMongrelKVError):
                    _run({"min_transaction_generation": 999999})
                with self.assertRaises(dmk.DunnoMongrelKVError):
                    _run({"principal_scope": [999, 999]})
                with self.assertRaises(dmk.DunnoMongrelKVError):
                    _run(sys_text="tampered system prompt")

            self.assertGreaterEqual(vcache.stats()["digest_hits"], 6)

            # TOCTOU attack: overwrite .raw in-place with SAME length and BACKDATED identical mtime!
            orig_stat = os.stat(raw_dst)
            orig_raw = raw_dst.read_bytes()
            tampered_raw = bytes([orig_raw[0] ^ 0xFF]) + orig_raw[1:]
            self.assertEqual(len(tampered_raw), len(orig_raw))
            raw_dst.write_bytes(tampered_raw)
            os.utime(raw_dst, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns))

            # Digest key changes immediately -> cache miss -> fails closed on .raw content_hash mismatch!
            with self.assertRaises(dmk.DunnoMongrelKVError):
                _run()
            self.assertEqual(vcache.stats()["digest_misses"], 2)

            # Restore .raw and tamper page bytes with identical size & mtime -> fails closed immediately!
            raw_dst.write_bytes(orig_raw)
            os.utime(raw_dst, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns))
            p_stat = os.stat(page_dst)
            orig_page = page_dst.read_bytes()
            page_dst.write_bytes(orig_page[:-1] + bytes([orig_page[-1] ^ 0x01]))
            os.utime(page_dst, ns=(p_stat.st_atime_ns, p_stat.st_mtime_ns))
            with self.assertRaises(dmk.DunnoMongrelKVError):
                _run()
            self.assertEqual(vcache.stats()["digest_misses"], 3)

    def test_opt_in_immutable_page_cache_default_false_and_invalidation(self) -> None:
        """I6: immutable_page_cache defaults False, skips disk I/O + hashing when opted in, isolates tenants, and purges on invalidate."""
        from unittest import mock

        mk = _require_canonical_mongrelkv()
        cdir = _find_conformance_dir()
        sec = json.loads((cdir / "vectors.json").read_text(encoding="utf-8"))["security"]
        bb = sec["bound_bundle"]
        sys_prompt = "You are a concise, faithful assistant answering from memory."

        # Default config & policy MUST have immutable_page_cache=False, and enabling it while disabled fails closed!
        self.assertFalse(dp.DunnoProxyConfig().mongrel_kv_immutable_page_cache)
        with self.assertRaises(dmk.DunnoMongrelKVError):
            dmk.MongrelKVPolicy.build(immutable_page_cache=True)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pages = root / "pages"
            pages.mkdir()
            page_dst = pages / "doc.mkkv"
            raw_dst = pages / "doc.raw"
            mf_dst = pages / "doc.manifest.json"
            shutil.copy2(cdir / bb["page_path"], page_dst)
            shutil.copy2(cdir / bb["raw_path"], raw_dst)
            shutil.copy2(cdir / bb["manifest_path"], mf_dst)

            key_file = _make_hmac_key_file(root, bb["hmac_key_utf8"].encode("utf-8"))
            bfp_src = cdir / bb["base_fingerprint_path"]
            pol = dmk.MongrelKVPolicy.build(
                allowed_dirs=[str(pages)],
                arch="gemma4",
                hmac_key_file=str(key_file),
                base_fingerprint=str(bfp_src),
                system_prompt_sha256=bb["expected_system_prompt_sha256"],
                immutable_page_cache=True,
            )
            self.assertTrue(pol.immutable_page_cache)
            self.assertTrue(pol.public_summary()["immutable_page_cache"])
            vcache = dmk.MongrelKVVerificationCache.from_policy(pol)

            def _req(tenant: str = "tenant-a", mk_extra: Optional[Dict[str, Any]] = None) -> dmk.PreparedMongrelKVRequest:
                mk_obj: Dict[str, Any] = {"page_path": "doc.mkkv", "tenant_id": tenant}
                if mk_extra:
                    mk_obj.update(mk_extra)
                body = {
                    "model": "Gemma-4",
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": "Recall."},
                    ],
                    "enable_thinking": False,
                    "mongrel_kv": mk_obj,
                }
                return dmk.prepare_mongrel_kv_chat_request(
                    json.dumps(body).encode("utf-8"),
                    policy=pol,
                    effective_model_profile="generic",
                    backend_model="Gemma-4",
                    backend_name="Gemma-4",
                    supported_efforts=("none",),
                    base_model="Gemma-4",
                    model_suffix=None,
                    verification_cache=vcache,
                )

            # Cold request for tenant-a populates immutable path cache.
            p1 = _req("tenant-a")
            self.assertEqual(vcache.stats()["immutable_misses"], 1)
            self.assertEqual(vcache.stats()["immutable_entries"], 1)

            # Warm request for tenant-a skips ALL disk reads, blob hashing, and page parsing!
            with mock.patch.object(mk.security, "_open_confined_parent_dirfd", side_effect=AssertionError("immutable hit must not touch disk")), \
                 mock.patch.object(dmk, "_compute_page_digests", side_effect=AssertionError("immutable hit must not re-hash blob")), \
                 mock.patch.object(dmk, "validate_mongrelkv_page_fast", side_effect=AssertionError("immutable hit must not re-parse page")):
                p2 = _req("tenant-a", {"expected_crc32": bb["expected_crc32"]})
                self.assertEqual(p2.cache_salt, p1.cache_salt)
                # Per-request pin mismatch MUST still fail closed on immutable hit!
                with self.assertRaises(dmk.DunnoMongrelKVError):
                    _req("tenant-a", {"expected_crc32": bb["expected_crc32"] ^ 1})

            self.assertEqual(vcache.stats()["immutable_hits"], 2)

            # Tenant-b MUST NOT hit tenant-a's immutable path cache entry (tenant-scoped key).
            _req("tenant-b")
            self.assertEqual(vcache.stats()["immutable_misses"], 2)
            self.assertEqual(vcache.stats()["immutable_entries"], 2)

            # Corrupt file on disk, then invalidate_immutable_page_cache() -> next request MUST re-read & fail closed!
            raw_bytes = raw_dst.read_bytes()
            raw_dst.write_bytes(bytes([raw_bytes[0] ^ 0xFF]) + raw_bytes[1:])
            new_gen = vcache.invalidate_immutable_page_cache()
            self.assertEqual(new_gen, 1)
            self.assertEqual(vcache.stats()["immutable_entries"], 0)
            with self.assertRaises(dmk.DunnoMongrelKVError):
                _req("tenant-a")

            # Live RuntimeState wiring exposes invalidate_mongrel_kv_immutable_cache().
            cfg = dp.DunnoProxyConfig(
                profile="5090",
                mongrel_kv_dirs=(str(pages),),
                mongrel_kv_arch="gemma4",
                mongrel_kv_hmac_key_file=str(key_file),
                mongrel_kv_base_fingerprint=str(bfp_src),
                mongrel_kv_system_prompt_sha256=bb["expected_system_prompt_sha256"],
                mongrel_kv_immutable_page_cache=True,
                verbose=False,
            )
            st = dp.RuntimeState(cfg)
            self.assertIsNotNone(st.mongrel_kv_verification_cache)
            self.assertEqual(st.invalidate_mongrel_kv_immutable_cache(), 1)

    def test_page_cache_true_lru_eviction_order(self) -> None:
        """F5: MongrelKVPageCache promotes hits via move_to_end() for true LRU eviction (entries, bytes, and put_auto)."""
        # 1. Entry-cap true LRU: insert A, B, C -> hit A -> insert D -> B evicted (NOT A!)
        c = dmk.MongrelKVPageCache(max_entries=3, max_total_bytes=4096)
        c.put("t1", "A", b"aaaa")
        c.put("t1", "B", b"bbbb")
        c.put("t1", "C", b"cccc")
        self.assertEqual(c.get("t1", "A"), b"aaaa")  # promotes A -> order: [B, C, A]
        c.put("t1", "D", b"dddd")  # evicts B -> order: [C, A, D]
        with self.assertRaises(dmk.DunnoMongrelKVError):
            c.get("t1", "B")
        self.assertEqual(c.get("t1", "C"), b"cccc")  # promotes C -> order: [A, D, C]
        self.assertEqual(c.get("t1", "D"), b"dddd")  # promotes D -> order: [A, C, D]
        c.put("t1", "E", b"eeee")  # evicts A -> order: [C, D, E]
        with self.assertRaises(dmk.DunnoMongrelKVError):
            c.get("t1", "A")
        self.assertEqual(c.get("t1", "C"), b"cccc")
        self.assertEqual(c.get("t1", "D"), b"dddd")
        self.assertEqual(c.get("t1", "E"), b"eeee")

        # 2. Byte-budget true LRU: 100-byte budget, 40B each -> insert A, B -> hit A -> insert C -> B evicted!
        cb = dmk.MongrelKVPageCache(max_entries=10, max_total_bytes=100)
        cb.put("t1", "A", b"a" * 40)
        cb.put("t1", "B", b"b" * 40)
        self.assertEqual(cb.get_entry("t1", "A").raw_bytes, b"a" * 40)  # promotes A -> [B, A]
        cb.put("t1", "C", b"c" * 40)  # 80+40 > 100 -> evicts B -> [A, C]
        self.assertEqual(cb.total_bytes, 80)
        with self.assertRaises(dmk.DunnoMongrelKVError):
            cb.get("t1", "B")
        self.assertEqual(cb.get("t1", "A"), b"a" * 40)
        self.assertEqual(cb.get("t1", "C"), b"c" * 40)

        # 3. put_auto deduplication hit also promotes LRU order!
        ca = dmk.MongrelKVPageCache(max_entries=2, max_total_bytes=1024)
        ha = ca.put_auto("t1", "auto_a", b"blob-a")
        hb = ca.put_auto("t1", "auto_b", b"blob-b")
        self.assertEqual(ca.put_auto("t1", "auto_a", b"blob-a"), ha)  # dedup hit promotes ha -> [hb, ha]
        hc = ca.put_auto("t1", "auto_c", b"blob-c")  # evicts hb -> [ha, hc]
        with self.assertRaises(dmk.DunnoMongrelKVError):
            ca.get("t1", hb)
        self.assertEqual(ca.get("t1", ha), b"blob-a")
        self.assertEqual(ca.get("t1", hc), b"blob-c")


if __name__ == "__main__":
    unittest.main()

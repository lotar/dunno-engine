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


if __name__ == "__main__":
    unittest.main()

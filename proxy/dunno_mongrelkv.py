#!/usr/bin/env python3
"""MongrelKV (`MKKV` v1/v2 + `MHSP`/`CHSP` v1/v2) security gate, staging adapter,
and prefix-cache isolator for DUNNO Engine (`proxy/dunno_proxy.py`).

Consumes the canonical `mongrelkv` Python package directly — zero duplicated
wire-codec logic. All disk access, closed-schema JSON manifest verification,
HMAC-SHA256 authentication, `system_prompt_sha256` binding, `vo_basis_sha256`
/ `is_oscar_rv_folded` provenance verification, RoPE rebasing, and §5
prefix-cache salt derivation delegate directly to `mongrelkv`.

Security model:
- Disabled by default; standard requests without `mongrel_kv` incur zero
  MongrelKV overhead (and never import `mongrelkv` or `numpy`).
- Fail closed (HTTP 400 pre-stream) on any policy, path, framing, numeric,
  architecture, thinking/reasoning, multimodal, or MTP rollback violation.
- Never leaks HMAC keys, secrets, or filesystem internals in logs, `/health`,
  `/metrics`, `repr()`, or HTTP error bodies.
"""

from __future__ import annotations

import base64
import binascii
import collections
import dataclasses
import errno
import hashlib
import hmac
import math
import os
from pathlib import Path
import stat
import struct
import sys
import threading
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union
import zlib

MONGRELKV_SALT_PREFIX = "mongrelkv:"
STANDARD_SALT_ESCAPE_PREFIX = "standard:"
MAX_HMAC_KEY_FILE_BYTES = 4096
MAX_INLINE_B64_CHARS = ((1024 * 1024 * 1024 + 2) // 3) * 4 + 16  # 1 GiB default raw ceiling


def _resolve_sdk_max_blob_bytes(mk: Any) -> int:
    fn = getattr(mk, "resolve_max_blob_bytes", None)
    return int(fn()) if callable(fn) else int(mk.MAX_MONGREL_KV_BLOB_BYTES)


def _resolve_sdk_max_decoded_bytes(mk: Any) -> int:
    fn = getattr(mk, "resolve_max_decoded_bytes", None)
    return int(fn()) if callable(fn) else int(mk.MAX_DECODED_BYTES)

_VALID_ARCHES = frozenset({"auto", "none", "gemma4", "qwen4", "nemotron"})
_CONCRETE_ARCHES = frozenset({"gemma4", "qwen4", "nemotron"})
_OFF_EFFORTS = frozenset({"none", "off"})

_ALLOWED_MONGREL_KV_REQUEST_KEYS = frozenset({
    "page_path",
    "page_paths",
    "page_handle",
    "page_handles",
    "pages",
    "page_b64",
    "pages_b64",
    "manifest",
    "manifests",
    "manifest_path",
    "raw_b64",
    "pos_offset",
    "expected_sha256",
    "expected_crc32",
    "tenant_id",
    "system_prompt_sha256",
    "base_fingerprint",
    "model_fingerprint",
    "tokenizer_fingerprint",
    "adapter_fingerprint",
    "prefix_token_sha256",
    "rope_theta",
    "rope_base",
    "rope_dim",
    "partial_rotary_factor",
    "head_dim",
    "rope_type",
    "rope_style",
    "principal_scope",
    "min_policy_generation",
    "min_transaction_generation",
})

_ALLOWED_PAGE_ENTRY_KEYS = frozenset({
    "page_path",
    "page_handle",
    "page_b64",
    "manifest",
    "manifest_path",
    "raw_b64",
    "expected_sha256",
    "expected_crc32",
})

_MEDIA_BLOCK_TYPES = frozenset({
    "image",
    "image_url",
    "input_image",
    "audio",
    "audio_url",
    "input_audio",
    "video",
    "video_url",
    "input_video",
    "document",
    "file",
    "input_file",
    "media",
})

_MEDIA_DICT_KEYS = frozenset({
    "image",
    "image_url",
    "input_image",
    "audio",
    "audio_url",
    "input_audio",
    "video",
    "video_url",
    "input_video",
    "document",
    "file",
    "input_file",
    "media",
    "source",
    "url",
    "data",
    "b64_json",
    "media_type",
    "mime_type",
})

_TOP_LEVEL_MEDIA_KEYS = frozenset({
    "images",
    "image",
    "audio",
    "audios",
    "videos",
    "video",
    "media",
    "attachments",
    "files",
})

_THINKING_BUDGET_KEYS = frozenset({
    "thinking_budget",
    "thinking_budget_tokens",
    "max_thinking_tokens",
    "adaptive_min_budget",
    "budget_tokens",
    "reasoning_budget",
})

_CANONICAL_MOD: Optional[Any] = None


class DunnoMongrelKVError(ValueError):
    """Fail-closed validation / security / compatibility error (maps to HTTP 400)."""


def escape_standard_cache_salt_fast(salt: str) -> str:
    """Normative `spec/SECURITY.md §5` escape for standard requests (zero external deps)."""
    if not isinstance(salt, str) or "\x00" in salt:
        raise DunnoMongrelKVError("cache_salt must be a string without NUL bytes")
    if _CANONICAL_MOD is not None:
        return str(_CANONICAL_MOD.escape_standard_cache_salt(salt))
    if salt.startswith(MONGRELKV_SALT_PREFIX):
        return f"{STANDARD_SALT_ESCAPE_PREFIX}{salt}"
    return salt


def import_canonical_mongrelkv() -> Any:
    """Import the canonical `mongrelkv` Python package (fail closed if unavailable)."""
    global _CANONICAL_MOD
    if _CANONICAL_MOD is not None:
        return _CANONICAL_MOD
    try:
        import mongrelkv as mk  # type: ignore[import-not-found]
        _CANONICAL_MOD = mk
        return mk
    except ImportError:
        pass

    candidates: List[Path] = []
    env_dir = (os.environ.get("MONGRELKV_PYTHON_DIR") or "").strip()
    if env_dir:
        candidates.append(Path(env_dir))
    repo_root = Path(__file__).resolve().parent.parent
    candidates.append(repo_root.parent / "mongrelkv" / "python")
    candidates.append(repo_root / "third_party" / "mongrelkv" / "python")

    for cand in candidates:
        if (cand / "mongrelkv" / "__init__.py").is_file():
            cand_str = str(cand.resolve())
            if cand_str not in sys.path:
                sys.path.insert(0, cand_str)
            try:
                import mongrelkv as mk  # type: ignore[import-not-found]
                _CANONICAL_MOD = mk
                return mk
            except ImportError:
                continue

    raise DunnoMongrelKVError(
        "Canonical 'mongrelkv' Python package is not installed or discoverable "
        "(install mongrelkv or set MONGRELKV_PYTHON_DIR)"
    )


def _is_hex64(val: str) -> bool:
    s = val.strip().lower()
    return len(s) == 64 and all(c in "0123456789abcdef" for c in s)


def _norm_hex64(val: Any, label: str) -> str:
    if not isinstance(val, str) or "\x00" in val:
        raise DunnoMongrelKVError(f"{label} must be a 64-character hex SHA-256 string")
    s = val.strip().lower()
    if not _is_hex64(s):
        raise DunnoMongrelKVError(f"{label} must be a 64-character hex SHA-256 string")
    return s


def _posix_open_regular_nofollow(path: Path, max_bytes: int, label: str, *, require_owner_only: bool = False) -> bytes:
    """Open an admin-configured regular file with O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC and component-wise symlink rejection."""
    if not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_NONBLOCK") or not hasattr(os, "O_DIRECTORY"):
        raise DunnoMongrelKVError(f"POSIX confinement flags unavailable for {label}")

    raw_s = str(path)
    if not raw_s or "\x00" in raw_s:
        raise DunnoMongrelKVError(f"Invalid path for {label}")

    # Check every path component for symlinks before/during descriptor-pinned openat traversal.
    p = Path(raw_s)
    if not p.is_absolute():
        p = Path.cwd() / p
    parts = p.parts
    if not parts or parts[0] != "/":
        raise DunnoMongrelKVError(f"Expected POSIX path for {label}")
    comps = [c for c in parts[1:] if c not in ("", ".")]
    if not comps or any(c == ".." for c in comps):
        raise DunnoMongrelKVError(f"Refusing path traversal in {label}")

    root_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC
    step_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY | os.O_CLOEXEC
    leaf_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC

    dir_fd = -1
    leaf_fd = -1
    try:
        try:
            dir_fd = os.open("/", root_flags)
        except OSError as exc:
            raise DunnoMongrelKVError(f"Cannot open root for {label}: {exc}") from exc

        for comp in comps[:-1]:
            try:
                next_fd = os.open(comp, step_flags, dir_fd=dir_fd)
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise DunnoMongrelKVError(f"Refusing symlink component in {label}") from exc
                raise DunnoMongrelKVError(f"Cannot traverse {label}: {exc}") from exc
            old_fd = dir_fd
            dir_fd = next_fd
            try:
                os.close(old_fd)
            except OSError:
                pass

        try:
            leaf_fd = os.open(comps[-1], leaf_flags, dir_fd=dir_fd)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise DunnoMongrelKVError(f"Refusing symlinked file for {label}") from exc
            raise DunnoMongrelKVError(f"Cannot open {label}: {exc}") from exc

        st = os.fstat(leaf_fd)
        if not stat.S_ISREG(st.st_mode):
            raise DunnoMongrelKVError(f"{label} must be a regular file")
        if require_owner_only and (st.st_mode & 0o077) != 0:
            raise DunnoMongrelKVError(
                f"{label} permissions {oct(stat.S_IMODE(st.st_mode))} are too permissive "
                f"(must be owner-only, e.g. 0600 or 0400)"
            )
        if st.st_size > max_bytes:
            raise DunnoMongrelKVError(f"{label} size {st.st_size} exceeds {max_bytes}-byte ceiling")
        with os.fdopen(leaf_fd, "rb") as f:
            leaf_fd = -1
            data = f.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise DunnoMongrelKVError(f"{label} exceeded {max_bytes}-byte ceiling during read")
        return data
    finally:
        if leaf_fd >= 0:
            try:
                os.close(leaf_fd)
            except OSError:
                pass
        if dir_fd >= 0:
            try:
                os.close(dir_fd)
            except OSError:
                pass


def load_hmac_key_file(path: str) -> bytes:
    """Load an owner-only HMAC key file safely (rejecting symlinks, FIFOs, group/world perms, empty keys)."""
    raw = _posix_open_regular_nofollow(
        Path(path), MAX_HMAC_KEY_FILE_BYTES, "mongrel_kv_hmac_key_file", require_owner_only=True
    )
    key = raw.rstrip(b"\r\n")
    if not key:
        raise DunnoMongrelKVError("mongrel_kv_hmac_key_file must not be empty")
    return key


def validate_allowed_dir(raw_dir: str) -> Path:
    """Validate an admin-configured allowlist directory (rejects symlinks and non-directories)."""
    if not isinstance(raw_dir, str) or not raw_dir.strip() or "\x00" in raw_dir:
        raise DunnoMongrelKVError("mongrel_kv allowlist directory must be a non-empty string")
    p = Path(raw_dir)
    if not p.is_absolute():
        p = Path.cwd() / p
    # Reject symlink on any component
    cur = Path("/")
    for comp in p.parts[1:]:
        if comp in ("", "."):
            continue
        if comp == "..":
            raise DunnoMongrelKVError(f"Allowlist directory must not contain '..': {raw_dir!r}")
        cur = cur / comp
        try:
            st = os.lstat(cur)
        except OSError as exc:
            raise DunnoMongrelKVError(f"Allowlist directory component not found: {raw_dir!r}") from exc
        if stat.S_ISLNK(st.st_mode):
            raise DunnoMongrelKVError(f"Refusing symlink in allowlist directory: {raw_dir!r}")
    if not stat.S_ISDIR(st.st_mode):
        raise DunnoMongrelKVError(f"Allowlist path is not a directory: {raw_dir!r}")
    if not os.access(cur, os.R_OK | os.X_OK):
        raise DunnoMongrelKVError(f"Allowlist directory is not accessible: {raw_dir!r}")
    return cur


def load_base_fingerprint_policy(
    raw_value: str,
    explicit_folded: Optional[bool],
    mk: Any,
) -> Tuple[Optional[str], Optional[bool]]:
    """Parse either a 64-hex `vo_basis_sha256`, a `mindfall_base_fingerprint.json` path, or a model dir."""
    if not raw_value:
        return None, explicit_folded
    val = raw_value.strip()
    if _is_hex64(val):
        return val.lower(), explicit_folded
    p = Path(val)
    try:
        st_p = os.lstat(p)
    except OSError as exc:
        raise DunnoMongrelKVError(f"Cannot stat mongrel_kv_base_fingerprint path: {exc}") from exc
    if stat.S_ISLNK(st_p.st_mode):
        raise DunnoMongrelKVError("Refusing symlinked mongrel_kv_base_fingerprint path")
    if stat.S_ISDIR(st_p.st_mode):
        validated_dir = validate_allowed_dir(val)
        fp_file = validated_dir / mk.BASE_FINGERPRINT_FILENAME
        raw_bytes = _posix_open_regular_nofollow(
            fp_file, int(mk.MAX_MANIFEST_BYTES), "mongrel_kv_base_fingerprint"
        )
    else:
        raw_bytes = _posix_open_regular_nofollow(
            p, int(mk.MAX_MANIFEST_BYTES), "mongrel_kv_base_fingerprint"
        )
    obj = mk.parse_strict_json_object(raw_bytes, "mongrel_kv_base_fingerprint")
    try:
        from mongrelkv import security as mk_sec  # type: ignore[import-not-found]
        mk_sec._validate_base_fingerprint_obj(
            obj, "mongrel_kv_base_fingerprint", require_schema=True
        )
    except mk.MongrelKVError as exc:
        raise DunnoMongrelKVError(str(exc)) from exc
    vo = _norm_hex64(obj.get("vo_basis_sha256"), "base_fingerprint.vo_basis_sha256")
    folded = obj.get("is_oscar_rv_folded")
    if not isinstance(folded, bool):
        raise DunnoMongrelKVError(
            "base_fingerprint.is_oscar_rv_folded must be a strict JSON boolean"
        )
    if explicit_folded is not None and explicit_folded is not folded:
        raise DunnoMongrelKVError(
            f"Conflicting is_oscar_rv_folded policy: CLI/env={explicit_folded!r} vs file={folded!r}"
        )
    return vo, folded


@dataclasses.dataclass(frozen=True)
class MongrelKVPolicy:
    """Validated, immutable MongrelKV runtime security policy (secrets redacted in repr)."""

    enabled: bool = False
    allowed_dirs: Tuple[Path, ...] = ()
    allow_inline: bool = False
    arch: str = "auto"  # "auto", "none", "gemma4", "qwen4", "nemotron"
    hmac_key: Optional[bytes] = dataclasses.field(default=None, repr=False)
    hmac_required: bool = False
    expected_base_fingerprint: Optional[str] = None
    expected_is_oscar_rv_folded: Optional[bool] = None
    expected_system_prompt_sha256: Optional[str] = None
    expected_model_fingerprint: Optional[str] = None
    expected_tokenizer_fingerprint: Optional[str] = None
    expected_adapter_fingerprint: Optional[str] = None
    mtp_active: bool = False
    drafter_active: bool = False
    enforce_validity_window: bool = False
    max_context_tokens: int = 262144
    immutable_page_cache: bool = False
    immutable_page_cache_max_entries: int = 256
    immutable_page_cache_max_bytes: int = 64 * 1024 * 1024
    digest_cache_max_entries: int = 512
    digest_cache_max_bytes: int = 64 * 1024 * 1024

    @classmethod
    def build(
        cls,
        *,
        allowed_dirs: Sequence[str] = (),
        allow_inline: bool = False,
        arch: str = "auto",
        model_profile: str = "auto",
        hmac_key_file: str = "",
        base_fingerprint: str = "",
        is_oscar_rv_folded: Optional[bool] = None,
        system_prompt_sha256: str = "",
        model_fingerprint: str = "",
        tokenizer_fingerprint: str = "",
        adapter_fingerprint: str = "",
        mtp_active: bool = False,
        drafter_active: bool = False,
        enforce_validity_window: bool = False,
        max_context_tokens: int = 262144,
        immutable_page_cache: bool = False,
        immutable_page_cache_max_entries: int = 256,
        immutable_page_cache_max_bytes: int = 64 * 1024 * 1024,
        digest_cache_max_entries: int = 512,
        digest_cache_max_bytes: int = 64 * 1024 * 1024,
    ) -> "MongrelKVPolicy":
        if not isinstance(immutable_page_cache, bool):
            raise DunnoMongrelKVError("immutable_page_cache must be a boolean")
        for cap_name, cap_val in (
            ("immutable_page_cache_max_entries", immutable_page_cache_max_entries),
            ("immutable_page_cache_max_bytes", immutable_page_cache_max_bytes),
            ("digest_cache_max_entries", digest_cache_max_entries),
            ("digest_cache_max_bytes", digest_cache_max_bytes),
        ):
            if isinstance(cap_val, bool) or not isinstance(cap_val, int) or cap_val < 0:
                raise DunnoMongrelKVError(f"{cap_name} must be a non-negative integer")

        norm_arch = (arch or "auto").strip().lower()
        if norm_arch in ("cascade", "nemotron-h", "nemotron_h"):
            norm_arch = "nemotron"
        elif norm_arch in ("bolt", "gemma-4", "gemma_4"):
            norm_arch = "gemma4"
        elif norm_arch in ("qwen4_moe", "qwen-4", "qwen_4"):
            norm_arch = "qwen4"
        if norm_arch not in _VALID_ARCHES:
            raise DunnoMongrelKVError(
                f"Invalid mongrel_kv_arch {arch!r}; expected one of {sorted(_VALID_ARCHES)}"
            )

        clean_dirs = tuple(d.strip() for d in allowed_dirs if isinstance(d, str) and d.strip())
        has_policy_flags = any((
            bool((hmac_key_file or "").strip()),
            bool((base_fingerprint or "").strip()),
            is_oscar_rv_folded is not None,
            bool((system_prompt_sha256 or "").strip()),
            bool((model_fingerprint or "").strip()),
            bool((tokenizer_fingerprint or "").strip()),
            bool((adapter_fingerprint or "").strip()),
            bool(enforce_validity_window),
            bool(immutable_page_cache),
        ))
        enabled = bool(clean_dirs) or bool(allow_inline)
        if not enabled:
            if has_policy_flags:
                raise DunnoMongrelKVError(
                    "MongrelKV policy flags configured while MongrelKV is disabled "
                    "(pass --enable-mongrel-kv-dir or --mongrel-kv-allow-inline)"
                )
            if norm_arch in _CONCRETE_ARCHES:
                raise DunnoMongrelKVError(
                    f"--mongrel-kv-arch={norm_arch!r} configured while MongrelKV is disabled "
                    "(pass --enable-mongrel-kv-dir or --mongrel-kv-allow-inline)"
                )
            return cls(enabled=False, arch="none", max_context_tokens=max_context_tokens)

        # Reject contradictory explicit model_profile + mongrel_kv_arch at startup (fail closed)
        mp = (model_profile or "auto").strip().lower()
        if mp == "inkling2" and norm_arch in _CONCRETE_ARCHES:
            raise DunnoMongrelKVError(
                f"Contradictory startup config: model_profile='inkling2' does not support "
                f"MongrelKV architecture {norm_arch!r}"
            )
        if mp == "qwen4_moe" and norm_arch in ("gemma4", "nemotron"):
            raise DunnoMongrelKVError(
                f"Contradictory startup config: model_profile='qwen4_moe' only supports "
                f"'qwen4' (MHSP), not {norm_arch!r}"
            )

        # Fail closed at startup if canonical mongrelkv is missing when feature is enabled!
        mk = import_canonical_mongrelkv()

        validated_dirs = tuple(validate_allowed_dir(d) for d in clean_dirs)
        hmac_key = load_hmac_key_file(hmac_key_file.strip()) if (hmac_key_file or "").strip() else None
        exp_bfp, exp_folded = load_base_fingerprint_policy(
            (base_fingerprint or "").strip(), is_oscar_rv_folded, mk
        )
        exp_sys = _norm_hex64(system_prompt_sha256, "mongrel_kv_system_prompt_sha256") if (system_prompt_sha256 or "").strip() else None
        exp_model = _norm_hex64(model_fingerprint, "mongrel_kv_model_fingerprint") if (model_fingerprint or "").strip() else None
        exp_tok = _norm_hex64(tokenizer_fingerprint, "mongrel_kv_tokenizer_fingerprint") if (tokenizer_fingerprint or "").strip() else None
        exp_adp = _norm_hex64(adapter_fingerprint, "mongrel_kv_adapter_fingerprint") if (adapter_fingerprint or "").strip() else None

        return cls(
            enabled=True,
            allowed_dirs=validated_dirs,
            allow_inline=bool(allow_inline),
            arch=norm_arch,
            hmac_key=hmac_key,
            hmac_required=hmac_key is not None,
            expected_base_fingerprint=exp_bfp,
            expected_is_oscar_rv_folded=exp_folded,
            expected_system_prompt_sha256=exp_sys,
            expected_model_fingerprint=exp_model,
            expected_tokenizer_fingerprint=exp_tok,
            expected_adapter_fingerprint=exp_adp,
            mtp_active=bool(mtp_active),
            drafter_active=bool(drafter_active),
            enforce_validity_window=bool(enforce_validity_window),
            max_context_tokens=max(1, int(max_context_tokens)),
            immutable_page_cache=bool(immutable_page_cache),
            immutable_page_cache_max_entries=int(immutable_page_cache_max_entries),
            immutable_page_cache_max_bytes=int(immutable_page_cache_max_bytes),
            digest_cache_max_entries=int(digest_cache_max_entries),
            digest_cache_max_bytes=int(digest_cache_max_bytes),
        )

    def policy_digest(self) -> str:
        """Deterministic cryptographic digest of security policy state (never leaks raw HMAC key)."""
        h = hashlib.sha256()
        h.update(b"dunno:mk_policy_v1:")
        parts = [
            f"enabled={int(self.enabled)}",
            f"arch={self.arch}",
            f"allow_inline={int(self.allow_inline)}",
            f"hmac_req={int(self.hmac_required)}",
            f"hmac_fp={hashlib.sha256(self.hmac_key).hexdigest() if self.hmac_key is not None else ''}",
            f"dirs={'|'.join(str(d) for d in self.allowed_dirs)}",
            f"bfp={self.expected_base_fingerprint or ''}",
            f"folded={'' if self.expected_is_oscar_rv_folded is None else int(self.expected_is_oscar_rv_folded)}",
            f"sys={self.expected_system_prompt_sha256 or ''}",
            f"model={self.expected_model_fingerprint or ''}",
            f"tok={self.expected_tokenizer_fingerprint or ''}",
            f"adp={self.expected_adapter_fingerprint or ''}",
            f"mtp={int(self.mtp_active)}",
            f"drafter={int(self.drafter_active)}",
            f"valwin={int(self.enforce_validity_window)}",
            f"maxctx={int(self.max_context_tokens)}",
        ]
        for part in parts:
            h.update(part.encode("utf-8"))
            h.update(b"\x00")
        return h.hexdigest()

    def public_summary(self) -> Dict[str, Any]:
        """Non-sensitive summary safe for GET /health (never leaks secrets or host paths)."""
        return {
            "enabled": self.enabled,
            "arch": self.arch,
            "allow_inline": self.allow_inline,
            "hmac_required": self.hmac_required,
            "base_fingerprint_pinned": self.expected_base_fingerprint is not None,
            "is_oscar_rv_folded": self.expected_is_oscar_rv_folded,
            "system_prompt_pinned": self.expected_system_prompt_sha256 is not None,
            "allowed_dir_count": len(self.allowed_dirs),
            "mtp_active": self.mtp_active,
            "drafter_active": self.drafter_active,
            "immutable_page_cache": self.immutable_page_cache,
        }


def resolve_effective_arch(
    policy: MongrelKVPolicy,
    *,
    effective_model_profile: str,
    backend_model: str = "",
    backend_name: str = "",
    request_model: str = "",
) -> str:
    """Resolve effective MongrelKV architecture fail-closed.

    CRITICAL: Never allow an untrusted client-supplied `request_model` to upgrade
    an unsupported backend (`inkling2`, `generic`, or `--mongrel-kv-arch none`).
    """
    if policy.arch == "none":
        raise DunnoMongrelKVError(
            "MongrelKV architecture is disabled (--mongrel-kv-arch=none)"
        )

    mp = (effective_model_profile or "").strip().lower()
    if mp == "inkling2":
        raise DunnoMongrelKVError(
            "Model family 'inkling2' (Inkling-2-Mini) does not support MongrelKV pages"
        )

    # Check server-side configured model identity first (never overridden by client request_model!)
    server_hints = " ".join(x for x in (backend_model, backend_name) if x).lower()
    if any(tok in server_hints for tok in ("inkling", "zero-cool", "zero_cool", "zerocool")):
        raise DunnoMongrelKVError(
            "Server backend 'inkling2' does not support MongrelKV pages"
        )

    if policy.arch in _CONCRETE_ARCHES:
        if mp == "qwen4_moe" and policy.arch != "qwen4":
            raise DunnoMongrelKVError(
                f"Backend profile 'qwen4_moe' does not match configured mongrel_kv_arch={policy.arch!r}"
            )
        return policy.arch

    # policy.arch == "auto": infer ONLY from trusted backend profile/model metadata
    if mp == "qwen4_moe":
        return "qwen4"
    if any(tok in server_hints for tok in ("qwen4", "qwen-4", "qwen_4", "cyber-frost", "cyber_frost")):
        return "qwen4"
    if any(tok in server_hints for tok in ("gemma4", "gemma-4", "gemma_4", "bolt")):
        return "gemma4"
    if any(tok in server_hints for tok in ("nemotron", "cascade")):
        return "nemotron"

    # Never infer concrete arch purely from untrusted request_model when backend is unknown!
    raise DunnoMongrelKVError(
        f"Unsupported or unknown backend architecture for MongrelKV "
        f"(model_profile={mp!r}, backend={backend_name or backend_model or 'unknown'!r}; "
        f"configure --mongrel-kv-arch gemma4|qwen4|nemotron explicitly for supported backends)"
    )


def _check_thinking_budget_val(val: Any, label: str) -> None:
    if val is None:
        return
    if isinstance(val, bool) or not isinstance(val, int):
        raise DunnoMongrelKVError(f"{label} must be 0 or omitted on MongrelKV requests")
    if val != 0:
        raise DunnoMongrelKVError(f"{label}={val} is forbidden on MongrelKV requests (enable_thinking must be false)")


def _check_effort_val(val: Any, label: str) -> None:
    if val is None:
        return
    if not isinstance(val, str) or val.strip().lower() not in _OFF_EFFORTS:
        raise DunnoMongrelKVError(
            f"{label}={val!r} is forbidden on MongrelKV requests (only 'none'/'off' or omitted allowed)"
        )


def _check_thinking_object(obj: Any, label: str) -> None:
    if obj is None:
        return
    if isinstance(obj, bool):
        if obj is not False:
            raise DunnoMongrelKVError(f"{label}=true is forbidden on MongrelKV requests")
        return
    if not isinstance(obj, Mapping):
        raise DunnoMongrelKVError(f"{label} must be disabled or omitted on MongrelKV requests")
    if not obj:
        raise DunnoMongrelKVError(f"Empty {label}={{}} is forbidden on MongrelKV requests")
    allowed_keys = {"type", "budget_tokens"}
    unknown = set(obj.keys()) - allowed_keys
    if unknown:
        raise DunnoMongrelKVError(f"Unsupported keys in {label}: {sorted(unknown)}")
    t = obj.get("type")
    if not isinstance(t, str) or t.strip().lower() != "disabled":
        raise DunnoMongrelKVError(f"{label}.type must be 'disabled' on MongrelKV requests")
    if "budget_tokens" in obj:
        _check_thinking_budget_val(obj["budget_tokens"], f"{label}.budget_tokens")


def _check_reasoning_object(obj: Any, label: str) -> None:
    if obj is None:
        return
    if isinstance(obj, bool):
        if obj is not False:
            raise DunnoMongrelKVError(f"{label}=true is forbidden on MongrelKV requests")
        return
    if not isinstance(obj, Mapping):
        raise DunnoMongrelKVError(f"{label} must be disabled or omitted on MongrelKV requests")
    if not obj:
        raise DunnoMongrelKVError(f"Empty {label}={{}} is forbidden on MongrelKV requests")
    for k, v in obj.items():
        if k == "effort":
            _check_effort_val(v, f"{label}.effort")
        elif k in ("enabled", "enable", "exclude"):
            if k == "exclude":
                if not isinstance(v, bool):
                    raise DunnoMongrelKVError(f"{label}.exclude must be bool")
            elif v is not False:
                raise DunnoMongrelKVError(f"{label}.{k} must be false on MongrelKV requests")
        elif k == "summary":
            if v is not None and v != "":
                raise DunnoMongrelKVError(f"{label}.summary is forbidden on MongrelKV requests")
        elif k in ("budget_tokens", "max_tokens", "thinking_budget"):
            _check_thinking_budget_val(v, f"{label}.{k}")
        else:
            raise DunnoMongrelKVError(f"Unsupported key {label}.{k!r} on MongrelKV requests")


def _check_chat_template_kwargs(ctk: Any, label: str) -> None:
    if ctk is None:
        return
    if not isinstance(ctk, Mapping):
        raise DunnoMongrelKVError(f"{label} must be a JSON object")
    if "enable_thinking" in ctk:
        et = ctk["enable_thinking"]
        if et is not None and et is not False:
            raise DunnoMongrelKVError(f"{label}.enable_thinking must be false on MongrelKV requests")
    if "thinking" in ctk:
        _check_thinking_object(ctk["thinking"], f"{label}.thinking")
    if "reasoning" in ctk:
        _check_reasoning_object(ctk["reasoning"], f"{label}.reasoning")
    for ek in ("reasoning_effort", "effort", "effort_name"):
        if ek in ctk:
            _check_effort_val(ctk[ek], f"{label}.{ek}")
    if "preserve_thinking" in ctk:
        pt = ctk["preserve_thinking"]
        if pt is not None and pt is not False:
            raise DunnoMongrelKVError(f"{label}.preserve_thinking must be false on MongrelKV requests")
    if "thinking_mode" in ctk:
        tm = ctk["thinking_mode"]
        if tm is not None and tm is not False:
            if not isinstance(tm, str) or tm.strip().lower() not in ("off", "none", "disabled"):
                raise DunnoMongrelKVError(f"{label}.thinking_mode={tm!r} is forbidden on MongrelKV requests")
    for bk in _THINKING_BUDGET_KEYS:
        if bk in ctk:
            _check_thinking_budget_val(ctk[bk], f"{label}.{bk}")


def validate_no_thinking_or_reasoning(body: Mapping[str, Any]) -> None:
    """Enforce strict `enable_thinking == false` across top-level, `extra_body`, and `chat_template_kwargs`."""
    scopes: List[Tuple[str, Mapping[str, Any]]] = [("request", body)]
    eb = body.get("extra_body")
    if eb is not None:
        if not isinstance(eb, Mapping):
            raise DunnoMongrelKVError("extra_body must be a JSON object")
        scopes.append(("extra_body", eb))

    for prefix, scope in scopes:
        if "enable_thinking" in scope:
            et = scope["enable_thinking"]
            if et is not None and et is not False:
                raise DunnoMongrelKVError(
                    f"{prefix}.enable_thinking must be false on MongrelKV requests (got {et!r})"
                )
        if "thinking" in scope:
            _check_thinking_object(scope["thinking"], f"{prefix}.thinking")
        if "reasoning" in scope:
            _check_reasoning_object(scope["reasoning"], f"{prefix}.reasoning")
        for ek in ("reasoning_effort", "effort", "effort_name"):
            if ek in scope:
                _check_effort_val(scope[ek], f"{prefix}.{ek}")
        if "preserve_thinking" in scope:
            pt = scope["preserve_thinking"]
            if pt is not None and pt is not False:
                raise DunnoMongrelKVError(f"{prefix}.preserve_thinking must be false on MongrelKV requests")
        if "thinking_mode" in scope:
            tm = scope["thinking_mode"]
            if tm is not None and tm is not False:
                if not isinstance(tm, str) or tm.strip().lower() not in ("off", "none", "disabled"):
                    raise DunnoMongrelKVError(f"{prefix}.thinking_mode={tm!r} is forbidden on MongrelKV requests")
        for bk in _THINKING_BUDGET_KEYS:
            if bk in scope:
                _check_thinking_budget_val(scope[bk], f"{prefix}.{bk}")
        if "output_config" in scope and scope["output_config"] is not None:
            oc = scope["output_config"]
            if not isinstance(oc, Mapping):
                raise DunnoMongrelKVError(f"{prefix}.output_config must be a JSON object")
            if "effort" in oc:
                _check_effort_val(oc["effort"], f"{prefix}.output_config.effort")
            if "thinking" in oc:
                _check_thinking_object(oc["thinking"], f"{prefix}.output_config.thinking")
        if "chat_template_kwargs" in scope:
            _check_chat_template_kwargs(scope["chat_template_kwargs"], f"{prefix}.chat_template_kwargs")


def validate_no_multimodal_media(body: Mapping[str, Any]) -> None:
    """Pre-stream fail-closed rejection of ALL multimodal/media content (including untyped media dicts)."""
    for k in _TOP_LEVEL_MEDIA_KEYS:
        v = body.get(k)
        if v is not None and v != [] and v != {}:
            raise DunnoMongrelKVError(f"Multimodal field {k!r} is forbidden on MongrelKV requests")
    eb = body.get("extra_body")
    if isinstance(eb, Mapping):
        for k in _TOP_LEVEL_MEDIA_KEYS:
            v = eb.get(k)
            if v is not None and v != [] and v != {}:
                raise DunnoMongrelKVError(f"Multimodal field extra_body.{k!r} is forbidden on MongrelKV requests")

    messages = body.get("messages")
    if messages is None:
        return
    if not isinstance(messages, list):
        raise DunnoMongrelKVError("messages must be a JSON array")
    for idx, msg in enumerate(messages):
        if not isinstance(msg, Mapping):
            raise DunnoMongrelKVError(f"messages[{idx}] must be a JSON object")
        for mk_key in _TOP_LEVEL_MEDIA_KEYS:
            v = msg.get(mk_key)
            if v is not None and v != [] and v != {}:
                raise DunnoMongrelKVError(
                    f"Multimodal field messages[{idx}].{mk_key!r} is forbidden on MongrelKV requests"
                )
        content = msg.get("content")
        if content is None or isinstance(content, str):
            continue
        if not isinstance(content, list):
            raise DunnoMongrelKVError(f"messages[{idx}].content must be a string or list of text blocks")
        for bidx, block in enumerate(content):
            if not isinstance(block, Mapping):
                raise DunnoMongrelKVError(
                    f"messages[{idx}].content[{bidx}] must be a text block object"
                )
            btype = block.get("type")
            if btype is not None:
                if not isinstance(btype, str):
                    raise DunnoMongrelKVError(
                        f"messages[{idx}].content[{bidx}].type must be 'text'"
                    )
                bt_low = btype.strip().lower()
                if bt_low in _MEDIA_BLOCK_TYPES or bt_low != "text":
                    raise DunnoMongrelKVError(
                        f"Multimodal/non-text content block type {btype!r} is forbidden on MongrelKV requests"
                    )
            else:
                # Untyped block: reject any media keys or missing text field!
                if any(k in block for k in _MEDIA_DICT_KEYS):
                    raise DunnoMongrelKVError(
                        f"Untyped media block in messages[{idx}].content[{bidx}] is forbidden on MongrelKV requests"
                    )
                raise DunnoMongrelKVError(
                    f"messages[{idx}].content[{bidx}] missing required type='text' on MongrelKV requests"
                )
            if any(k in block for k in _MEDIA_DICT_KEYS):
                raise DunnoMongrelKVError(
                    f"Media key inside text block messages[{idx}].content[{bidx}] is forbidden on MongrelKV requests"
                )
            if not isinstance(block.get("text"), str):
                raise DunnoMongrelKVError(
                    f"messages[{idx}].content[{bidx}].text must be a string"
                )


def _merge_policy_digest(
    policy_val: Optional[str],
    req_val: Any,
    label: str,
) -> Optional[str]:
    """Never allow a request parameter to downgrade/override a server-pinned digest (`spec/SECURITY.md §2.2`)."""
    req_norm = _norm_hex64(req_val, f"mongrel_kv.{label}") if req_val is not None else None
    if policy_val is not None and req_norm is not None:
        if not hmac.compare_digest(policy_val, req_norm):
            raise DunnoMongrelKVError(
                f"Request mongrel_kv.{label} conflicts with server-pinned policy (downgrade forbidden)"
            )
    return policy_val if policy_val is not None else req_norm


def _decode_inline_b64(b64_val: Any, max_bytes: int, label: str) -> bytes:
    if not isinstance(b64_val, str) or not b64_val.strip():
        raise DunnoMongrelKVError(f"{label} must be a non-empty base64 string")
    s = b64_val.strip()
    max_chars = ((max_bytes + 2) // 3) * 4 + 16
    if len(s) > max_chars:
        raise DunnoMongrelKVError(f"{label} exceeds {max_bytes}-byte ceiling")
    try:
        raw = base64.b64decode(s, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise DunnoMongrelKVError(f"Invalid base64 in {label}: {exc}") from exc
    if not raw or len(raw) > max_bytes:
        raise DunnoMongrelKVError(f"{label} decoded size {len(raw)} outside [1, {max_bytes}]")
    return raw


_MKKV_HEADER_FMT = "<4sHBBHHIHH"
_MKKV_V1_LAYER_DESC_FMT = "<HHBBIIII"
_MKKV_V2_LAYER_DESC_FMT = "<HHBBBBIIII"
_MHSP_LAYER_ROW_FMT = "<HBBIII"

_FINITE_CHUNK_U16 = 524_288  # 1 MiB per L2-hot vectorized chunk
_FINITE_CHUNK_U32 = 262_144  # 1 MiB per L2-hot vectorized chunk
_FINITE_CHUNK_U8 = 1_048_576  # 1 MiB per L2-hot vectorized chunk
_FINITE_CHUNK_GROUPS = 32_768  # ~1 MiB of 32-byte groups

_EMPTY_F32_CACHE: Optional[Any] = None
_EMPTY_I32_CACHE: Optional[Any] = None


@dataclasses.dataclass(frozen=True)
class ValidatedMkkvLayerMeta:
    """Lightweight validated MKKV layer descriptor (zero FP32 tensor allocation)."""

    layer_id: int
    head_dim: int
    is_global: bool
    quant: Any  # mk.KvQuantKind


@dataclasses.dataclass(frozen=True)
class ValidatedPageMetadata:
    """Lightweight validated metadata for MKKV/MHSP/CHSP pages (zero tensor materialization)."""

    format_name: str  # "MKKV", "MHSP", or "CHSP"
    n_tokens: int
    n_layers: int
    version: int = 0
    is_mixed_v2: bool = False
    scope: str = ""
    page_quant: Any = None
    group_size: int = 0
    n_kv_heads: int = 0
    layers: Tuple[ValidatedMkkvLayerMeta, ...] = ()
    has_local_layers: bool = False
    envelope: Optional[Any] = None
    header: Optional[Any] = None
    has_mtp: int = 0
    rope_dim: int = 0

    @property
    def layer_ids(self) -> Tuple[int, ...]:
        return tuple(lv.layer_id for lv in self.layers)


def _compute_page_digests(raw_blob: Union[bytes, bytearray, memoryview]) -> Tuple[str, int]:
    """Compute canonical `(sha256_hex, crc32_u32)` over raw page bytes."""
    return hashlib.sha256(raw_blob).hexdigest(), (zlib.crc32(raw_blob) & 0xFFFFFFFF)


def _as_byte_view(blob: Any, mk: Any) -> Tuple[memoryview, Optional[Union[bytes, bytearray]]]:
    if isinstance(blob, (bytes, bytearray)):
        return memoryview(blob), blob
    if isinstance(blob, memoryview):
        if not blob.c_contiguous:
            b = blob.tobytes()
            return memoryview(b), b
        mv = blob if (blob.ndim == 1 and blob.format == "B") else blob.cast("B")
        return mv, None
    raise mk.MongrelKVValidationError("MongrelKV payload must be bytes")


def _validate_f32_bytes_finite(buf: memoryview, what: str, mk: Any) -> None:
    """Vectorized IEEE-754 FP32 finiteness check directly on raw LE bytes (exponent != 0x7F800000)."""
    nbytes = len(buf)
    if nbytes % 4 != 0:
        raise mk.MongrelKVValidationError(f"{what} FP32 buffer length {nbytes} is not a multiple of 4")
    if nbytes == 0:
        return
    import numpy as np

    u32 = np.frombuffer(buf, dtype="<u4")
    mask = np.uint32(0x7F800000)
    n = u32.size
    for off in range(0, n, _FINITE_CHUNK_U32):
        c = u32[off : off + _FINITE_CHUNK_U32]
        if int((c & mask).max()) == 0x7F800000:
            raise mk.MongrelKVValidationError(f"{what} contains non-finite FP32 value")


def _validate_f16_bytes_finite(buf: memoryview, what: str, mk: Any) -> None:
    """Vectorized IEEE-754 FP16 finiteness check directly on raw LE bytes ((u16 & 0x7C00) != 0x7C00)."""
    nbytes = len(buf)
    if nbytes % 2 != 0:
        raise mk.MongrelKVValidationError(f"{what} FP16 buffer length {nbytes} is not a multiple of 2")
    if nbytes == 0:
        return
    import numpy as np

    u16 = np.frombuffer(buf, dtype="<u2")
    mask = np.uint16(0x7C00)
    n = u16.size
    for off in range(0, n, _FINITE_CHUNK_U16):
        c = u16[off : off + _FINITE_CHUNK_U16]
        if int((c & mask).max()) == 0x7C00:
            raise mk.MongrelKVValidationError(f"{what} contains non-finite FP16 value")


def _validate_bf16_bytes_finite(buf: memoryview, what: str, mk: Any) -> None:
    """Vectorized BF16 finiteness check directly on raw LE bytes ((u16 & 0x7F80) != 0x7F80)."""
    nbytes = len(buf)
    if nbytes % 2 != 0:
        raise mk.MongrelKVValidationError(f"{what} BF16 buffer length {nbytes} is not a multiple of 2")
    if nbytes == 0:
        return
    import numpy as np

    u16 = np.frombuffer(buf, dtype="<u2")
    mask = np.uint16(0x7F80)
    n = u16.size
    for off in range(0, n, _FINITE_CHUNK_U16):
        c = u16[off : off + _FINITE_CHUNK_U16]
        if int((c & mask).max()) == 0x7F80:
            raise mk.MongrelKVValidationError(f"{what} contains non-finite BF16 value")


def _validate_hybrid_kv_raw(
    buf: memoryview,
    kv_type: Any,
    shape: Tuple[int, int, int],
    what: str,
    mk: Any,
) -> None:
    """Validate MHSP/CHSP F16 or Q8_0 KV raw bytes without allocating FP32 tensors."""
    n_pos, n_kv_heads, head_dim = shape
    if n_pos <= 0 or n_kv_heads <= 0 or head_dim <= 0:
        raise mk.MongrelKVValidationError(f"Invalid hybrid KV shape {shape}")
    if isinstance(kv_type, bool) or int(kv_type) not in (0, 1):
        raise mk.MongrelKVValidationError(f"Unsupported hybrid kv_type {kv_type}")
    if int(kv_type) == 0:
        exp_bytes = n_pos * n_kv_heads * head_dim * 2
        if len(buf) != exp_bytes:
            raise mk.MongrelKVValidationError(
                f"Hybrid F16 KV length {len(buf)} != expected {exp_bytes}"
            )
        _validate_f16_bytes_finite(buf, what, mk)
        return
    if head_dim % 32 != 0:
        raise mk.MongrelKVValidationError(
            f"Hybrid Q8_0 KV head_dim ({head_dim}) must be a multiple of 32"
        )
    n_blocks = n_pos * n_kv_heads * (head_dim // 32)
    exp_bytes = n_blocks * 34
    if len(buf) != exp_bytes:
        raise mk.MongrelKVValidationError(
            f"Hybrid Q8_0 KV length {len(buf)} != expected {exp_bytes}"
        )
    if n_blocks == 0:
        return
    import numpy as np

    # Each Q8_0 block is 34 bytes (2-byte LE FP16 scale + 32 int8 quants): stride 17 uint16s!
    scales_u16 = np.frombuffer(buf, dtype="<u2")[0::17]
    mask = np.uint16(0x7C00)
    for off in range(0, n_blocks, _FINITE_CHUNK_U16):
        c = scales_u16[off : off + _FINITE_CHUNK_U16]
        if int((c & mask).max()) == 0x7C00:
            raise mk.MongrelKVValidationError(f"{what} Q8_0 contains non-finite FP16 scale")


def _validate_mkkv_tensor_raw(
    data_mv: memoryview,
    scales_mv: memoryview,
    quant: Any,
    shape: Tuple[int, int, int],
    mk: Any,
    *,
    raw_bytes: Optional[Union[bytes, bytearray]] = None,
    data_start: int = 0,
    data_len: int = 0,
) -> None:
    """Validate MKKV raw `(data, scales_f16)` bytes with 100% parity to `dequantize_mkkv_tensor`."""
    n_tokens, n_kv_heads, head_dim = shape
    if n_tokens <= 0 or n_kv_heads <= 0 or head_dim <= 0 or head_dim > int(mk.MAX_HEAD_DIM):
        raise mk.MongrelKVValidationError(f"Invalid MKKV tensor shape {shape}")
    n_el = n_tokens * n_kv_heads * head_dim

    if quant == mk.KvQuantKind.BF16:
        if len(data_mv) != n_el * 2 or len(scales_mv) != 0:
            raise mk.MongrelKVValidationError(
                f"MKKV bf16 buffer length mismatch: got ({len(data_mv)}, {len(scales_mv)}), "
                f"expected ({n_el * 2}, 0)"
            )
        _validate_bf16_bytes_finite(data_mv, "MKKV BF16 payload", mk)
        return

    if head_dim % 32 != 0:
        raise mk.MongrelKVValidationError(
            f"MKKV {quant.label} head_dim ({head_dim}) must be a multiple of 32"
        )
    exp_scales_len = (n_el // 32) * 2
    if quant == mk.KvQuantKind.INT8_G32:
        exp_data_len = n_el
    elif quant == mk.KvQuantKind.INT4_G32:
        if n_el % 2 != 0:
            raise mk.MongrelKVValidationError("MKKV int4_g32 element count must be even")
        exp_data_len = n_el // 2
    else:
        raise mk.MongrelKVValidationError(f"Unsupported MKKV quant kind {quant!r}")

    if len(data_mv) != exp_data_len or len(scales_mv) != exp_scales_len:
        raise mk.MongrelKVValidationError(
            f"MKKV {quant.label} buffer length mismatch: got ({len(data_mv)}, {len(scales_mv)}), "
            f"expected ({exp_data_len}, {exp_scales_len})"
        )

    import numpy as np

    # Both INT8_G32 and INT4_G32 store group-32 scales as LE FP16; reject any NaN/Inf scale.
    scales_u16 = np.frombuffer(scales_mv, dtype="<u2")
    _validate_f16_bytes_finite(scales_mv, "MKKV scales", mk)

    if quant == mk.KvQuantKind.INT8_G32:
        # Reject negative FP16 scales (including -0.0 = 0x8000): unsigned u16 >= 0x8000 iff sign bit set.
        if scales_u16.size > 0 and int(scales_u16.max()) >= 0x8000:
            raise mk.MongrelKVValidationError("MKKV int8_g32 contains negative FP16 scale")

        # Reject non-canonical int8 -128 (raw byte 0x80).
        if raw_bytes is not None:
            if raw_bytes.find(b"\x80", data_start, data_start + data_len) != -1:
                raise mk.MongrelKVValidationError(
                    "MKKV int8_g32 contains non-canonical quantized value -128"
                )
        else:
            q_flat = np.frombuffer(data_mv, dtype=np.uint8)
            for off in range(0, q_flat.size, _FINITE_CHUNK_U8):
                if np.any(q_flat[off : off + _FINITE_CHUNK_U8] == np.uint8(0x80)):
                    raise mk.MongrelKVValidationError(
                        "MKKV int8_g32 contains non-canonical quantized value -128"
                    )

        # Reject zero scale paired with any non-zero quantized element in its 32-element group.
        zero_idx = np.flatnonzero(scales_u16 == 0)
        if zero_idx.size > 0:
            q_flat = np.frombuffer(data_mv, dtype=np.uint8)
            if zero_idx.size == scales_u16.size:
                for off in range(0, q_flat.size, _FINITE_CHUNK_U8):
                    if np.any(q_flat[off : off + _FINITE_CHUNK_U8]):
                        raise mk.MongrelKVValidationError(
                            "MKKV int8_g32 has zero scale with non-zero quantized element"
                        )
            else:
                q_groups = q_flat.reshape(-1, 32)
                for off in range(0, zero_idx.size, _FINITE_CHUNK_GROUPS):
                    if np.any(q_groups[zero_idx[off : off + _FINITE_CHUNK_GROUPS]]):
                        raise mk.MongrelKVValidationError(
                            "MKKV int8_g32 has zero scale with non-zero quantized element"
                        )
        # Note: max |q_i8 * finite_f16| <= 127 * 65504 = 8.32e6 << FP32_MAX, so dequant is always finite.
    # For INT4_G32: every packed 4-bit nibble decodes to [-8, +7], and 8 * 65504 << FP32_MAX.


def _validate_recurrent_state_raw(
    raw_mv: memoryview,
    n_elements: int,
    rquant: Any,
    what: str,
    mk: Any,
) -> None:
    """Validate MHSP/CHSP recurrent state raw bytes without materializing FP32 arrays."""
    if not isinstance(rquant, mk.HybridRecurrentQuant):
        raise mk.MongrelKVValidationError(f"Unsupported recurrent quant {rquant!r}")
    exp_len = rquant.encoded_byte_len(n_elements, what)
    if len(raw_mv) != exp_len:
        raise mk.MongrelKVValidationError(
            f"{what} length {len(raw_mv)} != expected {exp_len} for {rquant.label}"
        )
    if n_elements == 0:
        return
    if rquant == mk.HybridRecurrentQuant.FP32:
        _validate_f32_bytes_finite(raw_mv, what, mk)
        return
    if rquant == mk.HybridRecurrentQuant.BF16:
        _validate_bf16_bytes_finite(raw_mv, what, mk)
        return
    if rquant != mk.HybridRecurrentQuant.INT8_G32:
        raise mk.MongrelKVValidationError(f"Unsupported recurrent quant {rquant!r}")

    import numpy as np

    group_sz = int(mk.HYBRID_RECURRENT_GROUP_SIZE)
    block_bytes = 2 + group_sz
    n_full = n_elements // group_sz
    tail = n_elements % group_sz
    cursor = 0

    if n_full > 0:
        full_bytes = n_full * block_bytes
        scales_u16 = np.frombuffer(raw_mv[:full_bytes], dtype="<u2")[0 : n_full * (block_bytes // 2) : (block_bytes // 2)]
        if int(scales_u16.max()) >= 0x8000:
            raise mk.MongrelKVValidationError(f"{what} Int8Group32 contains negative FP16 scale")
        mask = np.uint16(0x7C00)
        for off in range(0, n_full, _FINITE_CHUNK_U16):
            c = scales_u16[off : off + _FINITE_CHUNK_U16]
            if int((c & mask).max()) == 0x7C00:
                raise mk.MongrelKVValidationError(
                    f"{what} Int8Group32 contains non-finite FP16 scale"
                )
        q_u8 = np.frombuffer(raw_mv[:full_bytes], dtype=np.uint8).reshape(n_full, block_bytes)[:, 2:]
        for off in range(0, n_full, _FINITE_CHUNK_GROUPS):
            if np.any(q_u8[off : off + _FINITE_CHUNK_GROUPS] == np.uint8(0x80)):
                raise mk.MongrelKVValidationError(
                    f"{what} Int8Group32 contains non-canonical quantized value -128"
                )
        zero_idx = np.flatnonzero(scales_u16 == 0)
        if zero_idx.size > 0:
            for off in range(0, zero_idx.size, _FINITE_CHUNK_GROUPS):
                if np.any(q_u8[zero_idx[off : off + _FINITE_CHUNK_GROUPS]]):
                    raise mk.MongrelKVValidationError(
                        f"{what} Int8Group32 has zero scale with non-zero quantized element"
                    )
        cursor = full_bytes

    if tail > 0:
        s_bits = struct.unpack_from("<H", raw_mv, cursor)[0]
        if s_bits & 0x8000:
            raise mk.MongrelKVValidationError(
                f"{what} Int8Group32 contains negative FP16 scale (0x{s_bits:04x})"
            )
        if (s_bits & 0x7C00) == 0x7C00:
            raise mk.MongrelKVValidationError(
                f"{what} Int8Group32 contains non-finite FP16 scale (0x{s_bits:04x})"
            )
        q_tail = np.frombuffer(raw_mv[cursor + 2 : cursor + 2 + tail], dtype=np.uint8)
        if np.any(q_tail == np.uint8(0x80)):
            raise mk.MongrelKVValidationError(
                f"{what} Int8Group32 contains non-canonical quantized value -128"
            )
        if s_bits == 0 and np.any(q_tail):
            raise mk.MongrelKVValidationError(
                f"{what} Int8Group32 has zero scale with non-zero quantized element"
            )


def validate_mkkv_page_fast(
    blob: Union[bytes, bytearray, memoryview],
    *,
    strict_bolt_geometry: bool = False,
    mk: Optional[Any] = None,
) -> ValidatedPageMetadata:
    """Validate MKKV v1/v2 header, descriptors, bounds, and raw-byte finiteness without FP32 allocation."""
    if mk is None:
        mk = import_canonical_mongrelkv()
    mv, raw_bytes = _as_byte_view(blob, mk)
    total_len = len(mv)
    max_blob = _resolve_sdk_max_blob_bytes(mk)
    hdr_bytes = int(mk.MKKV_HEADER_BYTES)
    if total_len > max_blob:
        hard_max = int(getattr(mk, "_MAX_CONFIGURABLE_BYTE_LIMIT", 1 << 40))
        hint = (
            f"exceeds hard maximum {hard_max} bytes"
            if total_len > hard_max
            else f"set MONGRELKV_MAX_BLOB_BYTES to at least {total_len} to override"
        )
        raise mk.MongrelKVValidationError(
            f"MKKV blob length {total_len} exceeds {max_blob} bytes ({hint})"
        )
    if total_len < hdr_bytes:
        raise mk.MongrelKVValidationError(
            f"MKKV blob truncated: {total_len} < {hdr_bytes}-byte header"
        )
    (
        magic,
        version,
        scope_id,
        quant_byte,
        group_size,
        n_kv_heads,
        n_tokens,
        n_layers,
        flags,
    ) = struct.unpack_from(_MKKV_HEADER_FMT, mv, 0)
    if magic != mk.MKKV_MAGIC:
        raise mk.MongrelKVValidationError(
            f"MKKV magic mismatch: got {magic!r}, expected {mk.MKKV_MAGIC!r}"
        )
    if flags != 0:
        raise mk.MongrelKVValidationError(f"Unsupported non-zero MKKV flags 0x{flags:04x}")
    is_generic_global = scope_id == 8
    if is_generic_global:
        if strict_bolt_geometry:
            raise mk.MongrelKVValidationError(
                "MKKV scope_id 8 ('generic_global') is incompatible with strict_bolt_geometry=True"
            )
        scope = "generic_global"
        exp_layers: Optional[Tuple[int, ...]] = None
        if n_layers < 1 or n_layers > 64:
            raise mk.MongrelKVValidationError(
                f"MKKV generic_global n_layers ({n_layers}) must be in 1..=64"
            )
    else:
        if scope_id not in mk.WIRE_ID_TO_SCOPE:
            raise mk.MongrelKVValidationError(f"Unknown MKKV scope_id {scope_id}")
        scope = mk.WIRE_ID_TO_SCOPE[scope_id]
        exp_layers = mk.SCOPE_LAYERS[scope]
        if n_layers != len(exp_layers):
            raise mk.MongrelKVValidationError(
                f"MKKV n_layers ({n_layers}) != expected {len(exp_layers)} for scope {scope!r}"
            )
    if n_tokens == 0 or n_kv_heads == 0:
        raise mk.MongrelKVValidationError(
            f"MKKV invalid geometry n_tokens={n_tokens} n_kv_heads={n_kv_heads}"
        )
    if not is_generic_global and strict_bolt_geometry and n_kv_heads != int(mk.BOLT_KV_HEADS):
        raise mk.MongrelKVValidationError(
            f"MKKV n_kv_heads ({n_kv_heads}) does not match Bolt E4B ({mk.BOLT_KV_HEADS})"
        )

    if version == int(mk.MKKV_VERSION_V1):
        is_mixed_v2 = False
        page_quant = mk.KvQuantKind.from_v1_u8(quant_byte)
        if group_size != page_quant.group_size:
            raise mk.MongrelKVValidationError(
                f"MKKV v1 group_size ({group_size}) != expected {page_quant.group_size}"
            )
        desc_size = int(mk.MKKV_V1_LAYER_DESC_BYTES)
    elif version == int(mk.MKKV_VERSION_V2):
        is_mixed_v2 = True
        page_quant = mk.KvQuantKind.BF16
        if quant_byte != int(mk.MKKV_QUANT_MIXED_V2):
            raise mk.MongrelKVValidationError(
                f"MKKV v2 header quant_id (0x{quant_byte:02x}) must be 0xFF"
            )
        if group_size != 0:
            raise mk.MongrelKVValidationError(
                f"MKKV v2 header group_size ({group_size}) must be 0"
            )
        desc_size = int(mk.MKKV_V2_LAYER_DESC_BYTES)
    else:
        raise mk.MongrelKVValidationError(
            f"Unsupported MKKV version {version} (expected 1 or 2)"
        )

    pos = hdr_bytes
    max_head_dim = int(mk.MAX_HEAD_DIM)
    max_decoded = _resolve_sdk_max_decoded_bytes(mk)
    specs: List[Tuple[int, int, bool, Any, int, int, int, int, int, int, int, int]] = []
    total_decoded_bytes = 0

    # Pass 1: validate ALL layer descriptors, geometry, bounds, alignment, and decoded ceiling.
    prev_lid = -1
    for idx in range(n_layers):
        if pos + desc_size > total_len:
            raise mk.MongrelKVValidationError(
                f"MKKV truncated layer descriptor at index {idx}"
            )
        if not is_mixed_v2:
            lid, hd, is_glob_b, res, k_len, v_len, ks_len, vs_len = struct.unpack_from(
                _MKKV_V1_LAYER_DESC_FMT, mv, pos
            )
            if is_glob_b > 1:
                raise mk.MongrelKVValidationError(
                    f"MKKV v1 invalid is_global byte {is_glob_b}"
                )
            if res != 0:
                raise mk.MongrelKVValidationError(
                    f"MKKV v1 layer {lid} non-zero reserved byte 0x{res:02x}"
                )
            if is_generic_global:
                if is_glob_b != 1:
                    raise mk.MongrelKVValidationError(
                        f"MKKV v1 generic_global layer {lid} requires is_global=1"
                    )
                exp_glob = True
            else:
                assert exp_layers is not None
                exp_lid = exp_layers[idx]
                exp_glob = mk.is_global_layer(exp_lid)
                if (is_glob_b == 1) != exp_glob:
                    raise mk.MongrelKVValidationError(
                        f"MKKV v1 layer {lid} is_global={is_glob_b == 1} != expected {exp_glob}"
                    )
            lq = page_quant
        else:
            lid, hd, lq_byte, lgs, res0, res1, k_len, v_len, ks_len, vs_len = struct.unpack_from(
                _MKKV_V2_LAYER_DESC_FMT, mv, pos
            )
            lq = mk.KvQuantKind.from_v2_u8(lq_byte)
            if lgs != lq.group_size:
                raise mk.MongrelKVValidationError(
                    f"MKKV v2 layer {lid} layer_group_size ({lgs}) != expected {lq.group_size}"
                )
            if res0 != 0 or res1 != 0:
                raise mk.MongrelKVValidationError(
                    f"MKKV v2 layer {lid} non-zero reserved bytes ({res0}, {res1})"
                )
            if is_generic_global:
                exp_glob = True
            else:
                assert exp_layers is not None
                exp_glob = mk.is_global_layer(exp_layers[idx])
        pos += desc_size

        if is_generic_global:
            if lid <= prev_lid:
                raise mk.MongrelKVValidationError(
                    f"MKKV generic_global layer[{idx}] id ({lid}) must be strictly ascending after {prev_lid}"
                )
            prev_lid = lid
        else:
            assert exp_layers is not None
            exp_lid = exp_layers[idx]
            if lid != exp_lid:
                raise mk.MongrelKVValidationError(
                    f"MKKV layer[{idx}] id ({lid}) != expected {exp_lid} for scope {scope!r}"
                )
        if hd <= 0 or hd > max_head_dim:
            raise mk.MongrelKVValidationError(
                f"Invalid MKKV head_dim {hd} (must be in 1..={max_head_dim})"
            )
        if not is_generic_global and strict_bolt_geometry:
            exp_hd = int(mk.BOLT_GLOBAL_HEAD_DIM) if exp_glob else int(mk.BOLT_LOCAL_HEAD_DIM)
            if hd != exp_hd:
                raise mk.MongrelKVValidationError(
                    f"MKKV layer {lid} head_dim ({hd}) != expected Bolt E4B {exp_hd}"
                )

        n_el = n_tokens * n_kv_heads * hd
        if lq == mk.KvQuantKind.BF16:
            exp_data_len = n_el * 2
            exp_scales_len = 0
        else:
            if hd % 32 != 0:
                raise mk.MongrelKVValidationError(
                    f"MKKV {lq.label} head_dim ({hd}) must be a multiple of 32"
                )
            exp_scales_len = (n_el // 32) * 2
            if lq == mk.KvQuantKind.INT8_G32:
                exp_data_len = n_el
            elif lq == mk.KvQuantKind.INT4_G32:
                if n_el % 2 != 0:
                    raise mk.MongrelKVValidationError("MKKV int4_g32 element count must be even")
                exp_data_len = n_el // 2
            else:
                raise mk.MongrelKVValidationError(f"Unsupported MKKV quant kind {lq!r}")

        if k_len != exp_data_len or v_len != exp_data_len:
            raise mk.MongrelKVValidationError(
                f"MKKV layer {lid} k/v byte lengths ({k_len}/{v_len}) != expected {exp_data_len}"
            )
        if ks_len != exp_scales_len or vs_len != exp_scales_len:
            raise mk.MongrelKVValidationError(
                f"MKKV layer {lid} scale byte lengths ({ks_len}/{vs_len}) != expected {exp_scales_len}"
            )
        need = k_len + v_len + ks_len + vs_len
        if pos + need > total_len:
            raise mk.MongrelKVValidationError(
                f"MKKV layer {lid} truncated payload: need {need} bytes at offset {pos}"
            )
        total_decoded_bytes += n_el * 2 * 4
        k_start = pos
        v_start = k_start + k_len
        ks_start = v_start + v_len
        vs_start = ks_start + ks_len
        pos = vs_start + vs_len
        specs.append(
            (lid, hd, exp_glob, lq, k_start, k_len, v_start, v_len, ks_start, ks_len, vs_start, vs_len)
        )

    if pos != total_len:
        raise mk.MongrelKVValidationError(
            f"MKKV trailing bytes after payload: {total_len - pos} unexpected byte(s)"
        )
    if total_decoded_bytes > max_decoded:
        hard_max = int(getattr(mk, "_MAX_CONFIGURABLE_BYTE_LIMIT", 1 << 40))
        hint = (
            f"exceeds hard maximum {hard_max} bytes"
            if total_decoded_bytes > hard_max
            else f"set MONGRELKV_MAX_DECODED_BYTES to at least {total_decoded_bytes} to override"
        )
        raise mk.MongrelKVValidationError(
            f"MKKV decoded FP32 size {total_decoded_bytes} exceeds {max_decoded} bytes ({hint})"
        )

    # Pass 2: vectorized finiteness & canonical-encoding validation directly on raw payload slices.
    layer_metas: List[ValidatedMkkvLayerMeta] = []
    for lid, hd, is_glob, lq, ks, kl, vs, vl, kss, ksl, vss, vsl in specs:
        shape = (n_tokens, n_kv_heads, hd)
        _validate_mkkv_tensor_raw(
            mv[ks : ks + kl],
            mv[kss : kss + ksl],
            lq,
            shape,
            mk,
            raw_bytes=raw_bytes,
            data_start=ks,
            data_len=kl,
        )
        _validate_mkkv_tensor_raw(
            mv[vs : vs + vl],
            mv[vss : vss + vsl],
            lq,
            shape,
            mk,
            raw_bytes=raw_bytes,
            data_start=vs,
            data_len=vl,
        )
        layer_metas.append(
            ValidatedMkkvLayerMeta(layer_id=lid, head_dim=hd, is_global=is_glob, quant=lq)
        )

    layers_tuple = tuple(layer_metas)
    return ValidatedPageMetadata(
        format_name="MKKV",
        n_tokens=int(n_tokens),
        n_layers=len(layers_tuple),
        version=int(version),
        is_mixed_v2=is_mixed_v2,
        scope=scope,
        page_quant=page_quant,
        group_size=int(group_size),
        n_kv_heads=int(n_kv_heads),
        layers=layers_tuple,
        has_local_layers=any(not lv.is_global for lv in layers_tuple),
    )


def _checked_hybrid_len(factors: Sequence[int], what: str, max_bytes: int, mk: Any) -> int:
    total = 1
    for f in factors:
        if f < 0:
            raise mk.MongrelKVValidationError(f"{what} negative factor {f}")
        total *= int(f)
        if total > max_bytes:
            raise mk.MongrelKVValidationError(f"{what} byte size {total} exceeds {max_bytes}")
    return total


def validate_mhsp_page_fast(
    blob: Union[bytes, bytearray, memoryview],
    *,
    mk: Optional[Any] = None,
) -> ValidatedPageMetadata:
    """Validate MHSP v1/v2 envelope, header, rows, and raw-byte finiteness without FP32 materialization."""
    if mk is None:
        mk = import_canonical_mongrelkv()
    mv, _ = _as_byte_view(blob, mk)
    if len(mv) < 4 or bytes(mv[:4]) != mk.MHSP_MAGIC:
        raise mk.MongrelKVValidationError(f"Expected MHSP magic, got {bytes(mv[:4])!r}")
    envelope = mk.HybridEnvelope.decode(mv)
    rquant = envelope.recurrent_quant
    env_bytes = int(mk.HYBRID_ENVELOPE_BYTES)
    max_hybrid = int(mk.MAX_HYBRID_PAGE_BYTES)
    header = mk.Qwen4Header.decode(bytes(mv[env_bytes : envelope.header_bytes]))
    payload_mv = mv[envelope.header_bytes :]

    n_pos = int(envelope.n_pos)
    kv_bytes = header.kv_tensor_bytes(n_pos)
    kv_f32_bytes = header.kv_f32_bytes(n_pos)
    ring_el = header.indexer_ring_elements()
    conv_el = header.gdn_conv_elements()
    state_el = header.gdn_state_elements()
    ple_el = header.ple_conv_elements()
    nextn_el = header.nextn_elements()

    row_bytes = int(mk.MHSP_LAYER_ROW_BYTES)
    expected_rows = int(header.n_layers) + int(header.has_mtp)
    max_rows = len(payload_mv) // row_bytes
    if expected_rows > max_rows:
        raise mk.MongrelKVValidationError(
            f"MHSP declares {expected_rows} rows but only {max_rows} fit in remaining payload"
        )

    rows: List[Any] = []
    qsa_rows = 0
    gdn_rows = 0
    mtp_rows = 0
    seen_ids: Set[int] = set()
    cursor = 0
    for _ in range(expected_rows):
        row = mk.Qwen4LayerRow(*struct.unpack_from(_MHSP_LAYER_ROW_FMT, payload_mv, cursor))
        cursor += row_bytes
        row.validate(n_pos)
        if row.presence & mk.MHSP_PRESENCE_INDEXER:
            if header.idx_hd < 1:
                raise mk.MongrelKVValidationError(
                    f"MHSP layer {row.layer_id} has PRESENCE_INDEXER set but header idx_hd == 0"
                )
            if row.pool_stride != header.idx_kpool:
                raise mk.MongrelKVValidationError(
                    f"MHSP layer {row.layer_id} indexer pool_stride {row.pool_stride} != header idx_kpool {header.idx_kpool}"
                )
        if row.layer_type in (mk.MHSP_LAYER_TYPE_QSA, mk.MHSP_LAYER_TYPE_GDN):
            if row.layer_type == mk.MHSP_LAYER_TYPE_QSA:
                qsa_rows += 1
            else:
                gdn_rows += 1
            if row.layer_id >= header.n_layers:
                raise mk.MongrelKVValidationError(
                    f"MHSP layer {row.layer_id} must be < n_layers ({header.n_layers})"
                )
            if row.layer_id in seen_ids:
                raise mk.MongrelKVValidationError(f"MHSP duplicate layer_id {row.layer_id}")
            seen_ids.add(row.layer_id)
        else:
            mtp_rows += 1
            if row.layer_id != header.n_layers:
                raise mk.MongrelKVValidationError(
                    f"MHSP MTP layer_id {row.layer_id} must equal n_layers ({header.n_layers})"
                )
        rows.append(row)

    if qsa_rows != header.n_qsa:
        raise mk.MongrelKVValidationError(f"MHSP QSA row count {qsa_rows} != n_qsa {header.n_qsa}")
    if gdn_rows != header.n_gdn:
        raise mk.MongrelKVValidationError(f"MHSP GDN row count {gdn_rows} != n_gdn {header.n_gdn}")
    if mtp_rows != header.has_mtp:
        raise mk.MongrelKVValidationError(f"MHSP MTP row count {mtp_rows} != has_mtp {header.has_mtp}")

    ple_bytes = _checked_hybrid_len((ple_el, 4), "MHSP PLE conv bytes", max_hybrid, mk)
    tok_hist_bytes = _checked_hybrid_len((n_pos, 4), "MHSP tok_hist bytes", max_hybrid, mk)
    nextn_bytes = _checked_hybrid_len((nextn_el, 4), "MHSP last_h_nextn bytes", max_hybrid, mk)
    ring_b = _checked_hybrid_len((ring_el, 4), "MHSP indexer ring bytes", max_hybrid, mk)
    conv_b = _checked_hybrid_len((conv_el, 4), "MHSP GDN conv bytes", max_hybrid, mk)
    state_b = rquant.encoded_byte_len(state_el, "MHSP GDN state bytes")
    state_fp32_b = _checked_hybrid_len((state_el, 4), "MHSP expanded FP32 GDN state bytes", max_hybrid, mk)

    expected_body = 0
    expanded_body = 0
    for row in rows:
        if row.presence & mk.MHSP_PRESENCE_KV:
            expected_body += _checked_hybrid_len((2, kv_bytes), "MHSP KV pair bytes", max_hybrid, mk)
            expanded_body += _checked_hybrid_len((2, kv_f32_bytes), "MHSP materialized FP32 KV pair bytes", max_hybrid, mk)
        if row.presence & mk.MHSP_PRESENCE_INDEXER:
            pool_b = _checked_hybrid_len((row.n_pool, header.idx_hd, 4), "MHSP pooled indexer bytes", max_hybrid, mk)
            expected_body += ring_b + pool_b
            expanded_body += ring_b + pool_b
        if row.presence & mk.MHSP_PRESENCE_CONV:
            expected_body += conv_b
            expanded_body += conv_b
        if row.presence & mk.MHSP_PRESENCE_GDN:
            expected_body += state_b
            expanded_body += state_fp32_b

    remaining = len(payload_mv) - cursor
    if expected_body + ple_bytes + tok_hist_bytes + nextn_bytes != remaining:
        raise mk.MongrelKVValidationError(
            f"MHSP payload body length {remaining} != expected "
            f"{expected_body + ple_bytes + tok_hist_bytes + nextn_bytes} (including tok_hist)"
        )
    expanded_total = (
        envelope.header_bytes
        + expected_rows * row_bytes
        + expanded_body
        + ple_bytes
        + tok_hist_bytes
        + nextn_bytes
    )
    if expanded_total > max_hybrid:
        raise mk.MongrelKVValidationError(
            f"MHSP expanded FP32 size {expanded_total} exceeds {max_hybrid}"
        )

    kv_shape = (n_pos, int(header.n_kv_heads), int(header.head_dim))
    for idx, row in enumerate(rows):
        if row.presence & mk.MHSP_PRESENCE_KV:
            _validate_hybrid_kv_raw(payload_mv[cursor : cursor + kv_bytes], header.kv_type, kv_shape, f"MHSP layer {idx} K", mk)
            cursor += kv_bytes
            _validate_hybrid_kv_raw(payload_mv[cursor : cursor + kv_bytes], header.kv_type, kv_shape, f"MHSP layer {idx} V", mk)
            cursor += kv_bytes

    for idx, row in enumerate(rows):
        if row.presence & mk.MHSP_PRESENCE_INDEXER:
            _validate_f32_bytes_finite(payload_mv[cursor : cursor + ring_b], f"MHSP layer {idx} indexer ring", mk)
            cursor += ring_b
            pool_b = int(row.n_pool) * int(header.idx_hd) * 4
            _validate_f32_bytes_finite(payload_mv[cursor : cursor + pool_b], f"MHSP layer {idx} pooled keys", mk)
            cursor += pool_b

    for idx, row in enumerate(rows):
        if row.presence & mk.MHSP_PRESENCE_CONV:
            _validate_f32_bytes_finite(payload_mv[cursor : cursor + conv_b], f"MHSP layer {idx} GDN conv", mk)
            cursor += conv_b
        if row.presence & mk.MHSP_PRESENCE_GDN:
            _validate_recurrent_state_raw(
                payload_mv[cursor : cursor + state_b], state_el, rquant, f"MHSP layer {idx} GDN state", mk
            )
            cursor += state_b

    _validate_f32_bytes_finite(payload_mv[cursor : cursor + ple_bytes], "MHSP PLE conv state", mk)
    cursor += ple_bytes

    tok_mv = payload_mv[cursor : cursor + tok_hist_bytes]
    cursor += tok_hist_bytes
    import numpy as np

    tok_i32 = np.frombuffer(tok_mv, dtype="<i4")
    max_tok = min(int(header.vocab), 0x80000000)
    if tok_i32.size > 0 and (int(tok_i32.min()) < 0 or int(tok_i32.max()) >= max_tok):
        raise mk.MongrelKVValidationError(f"MHSP tok_hist contains token outside [0, {max_tok})")
    # All tok_i32 entries are in [0, 2^31), so LE <i4 bytes are bit-identical to LE <u4 bytes.
    if not hmac.compare_digest(hashlib.sha256(tok_mv).digest(), envelope.prefix_token_sha256):
        raise mk.MongrelKVValidationError(
            "MHSP envelope prefix_token_sha256 does not match SHA-256(le32(tok_hist))"
        )

    _validate_f32_bytes_finite(payload_mv[cursor : cursor + nextn_bytes], "MHSP last_h_nextn", mk)
    cursor += nextn_bytes
    if cursor != len(payload_mv):
        raise mk.MongrelKVValidationError(
            f"MHSP payload has {len(payload_mv) - cursor} trailing unparsed byte(s)"
        )

    return ValidatedPageMetadata(
        format_name="MHSP",
        n_tokens=n_pos,
        n_layers=expected_rows,
        version=int(envelope.version),
        envelope=envelope,
        header=header,
        has_mtp=int(header.has_mtp),
        rope_dim=0,
    )


def validate_chsp_page_fast(
    blob: Union[bytes, bytearray, memoryview],
    *,
    mk: Optional[Any] = None,
) -> ValidatedPageMetadata:
    """Validate CHSP v1/v2 envelope, header, and raw-byte finiteness without FP32 materialization."""
    if mk is None:
        mk = import_canonical_mongrelkv()
    mv, _ = _as_byte_view(blob, mk)
    if len(mv) < 4 or bytes(mv[:4]) != mk.CHSP_MAGIC:
        raise mk.MongrelKVValidationError(f"Expected CHSP magic, got {bytes(mv[:4])!r}")
    envelope = mk.HybridEnvelope.decode(mv)
    rquant = envelope.recurrent_quant
    env_bytes = int(mk.HYBRID_ENVELOPE_BYTES)
    max_hybrid = int(mk.MAX_HYBRID_PAGE_BYTES)
    header = mk.CascadeHeader.decode(bytes(mv[env_bytes : envelope.header_bytes]))
    payload_mv = mv[envelope.header_bytes :]

    conv_el = header.conv_elements()
    ssm_el = header.ssm_elements()
    tensor_bytes = header.attn_tensor_bytes(envelope.n_pos)
    conv_bytes = _checked_hybrid_len((conv_el, 4), "CHSP conv bytes", max_hybrid, mk)
    ssm_bytes = rquant.encoded_byte_len(ssm_el, "CHSP SSM state bytes")
    total_mamba_bytes = _checked_hybrid_len(
        (header.n_mamba, conv_bytes + ssm_bytes), "CHSP total mamba bytes", max_hybrid, mk
    )
    total_attn_bytes = _checked_hybrid_len(
        (header.n_attn, 2, tensor_bytes), "CHSP total attn bytes", max_hybrid, mk
    )
    last_hidden_bytes = _checked_hybrid_len((header.hidden, 4), "CHSP last_hidden bytes", max_hybrid, mk)
    expected_payload = total_mamba_bytes + total_attn_bytes + last_hidden_bytes
    if expected_payload != len(payload_mv):
        raise mk.MongrelKVValidationError(
            f"CHSP payload length {len(payload_mv)} does not match header geometry ({expected_payload} expected)"
        )
    expanded_mamba_layer = _checked_hybrid_len(
        (conv_el + ssm_el, 4), "CHSP expanded FP32 mamba layer", max_hybrid, mk
    )
    expanded_attn_bytes = _checked_hybrid_len(
        (header.n_attn, 2, header.attn_f32_tensor_bytes(envelope.n_pos)),
        "CHSP materialized FP32 attn bytes",
        max_hybrid,
        mk,
    )
    expanded_total = (
        envelope.header_bytes
        + _checked_hybrid_len((header.n_mamba, expanded_mamba_layer), "CHSP expanded FP32 mamba", max_hybrid, mk)
        + expanded_attn_bytes
        + last_hidden_bytes
    )
    if expanded_total > max_hybrid:
        raise mk.MongrelKVValidationError(
            f"CHSP expanded FP32 size {expanded_total} exceeds {max_hybrid}"
        )

    cursor = 0
    for idx in range(header.n_mamba):
        _validate_f32_bytes_finite(payload_mv[cursor : cursor + conv_bytes], f"CHSP mamba layer {idx} conv", mk)
        cursor += conv_bytes
        _validate_recurrent_state_raw(
            payload_mv[cursor : cursor + ssm_bytes], ssm_el, rquant, f"CHSP mamba layer {idx} ssm", mk
        )
        cursor += ssm_bytes

    kv_shape = (int(envelope.n_pos), int(header.n_kv_heads), int(header.head_dim))
    for idx in range(header.n_attn):
        _validate_hybrid_kv_raw(payload_mv[cursor : cursor + tensor_bytes], header.kv_type, kv_shape, f"CHSP attn layer {idx} K", mk)
        cursor += tensor_bytes
        _validate_hybrid_kv_raw(payload_mv[cursor : cursor + tensor_bytes], header.kv_type, kv_shape, f"CHSP attn layer {idx} V", mk)
        cursor += tensor_bytes

    _validate_f32_bytes_finite(payload_mv[cursor : cursor + last_hidden_bytes], "CHSP last_hidden", mk)
    cursor += last_hidden_bytes
    if cursor != len(payload_mv):
        raise mk.MongrelKVValidationError(
            f"CHSP payload has {len(payload_mv) - cursor} trailing unparsed byte(s)"
        )

    return ValidatedPageMetadata(
        format_name="CHSP",
        n_tokens=int(envelope.n_pos),
        n_layers=int(header.n_mamba) + int(header.n_attn),
        version=int(envelope.version),
        envelope=envelope,
        header=header,
        has_mtp=0,
        rope_dim=int(header.rope_dim),
    )


def validate_mongrelkv_page_fast(
    blob: Union[bytes, bytearray, memoryview],
    *,
    strict_bolt_geometry: bool = False,
    mk: Optional[Any] = None,
) -> ValidatedPageMetadata:
    """Fast proxy-gate validator for MKKV/MHSP/CHSP v1/v2 pages (zero FP32 tensor materialization)."""
    if mk is None:
        mk = import_canonical_mongrelkv()
    mv, _ = _as_byte_view(blob, mk)
    if len(mv) < 4:
        raise mk.MongrelKVValidationError(
            f"MongrelKV payload truncated: {len(mv)} < 4 magic bytes"
        )
    magic = bytes(mv[:4])
    if magic == mk.MKKV_MAGIC:
        return validate_mkkv_page_fast(blob, strict_bolt_geometry=strict_bolt_geometry, mk=mk)
    if magic == mk.MHSP_MAGIC:
        return validate_mhsp_page_fast(blob, mk=mk)
    if magic == mk.CHSP_MAGIC:
        return validate_chsp_page_fast(blob, mk=mk)
    raise mk.MongrelKVValidationError(
        f"Unknown MongrelKV page magic {magic!r} (expected b'MKKV', b'MHSP', or b'CHSP')"
    )


def _build_ephemeral_security_page_shim(mk: Any, meta: ValidatedPageMetadata) -> Any:
    """Construct a zero-copy canonical page shim strictly for `mk.verify_page_security`."""
    global _EMPTY_F32_CACHE, _EMPTY_I32_CACHE
    if _EMPTY_F32_CACHE is None:
        import numpy as np

        _EMPTY_F32_CACHE = np.empty((0,), dtype=np.float32)
        _EMPTY_I32_CACHE = np.empty((0,), dtype=np.int32)
    if meta.format_name == "MKKV":
        return mk.MongrelKVPage(
            version=meta.version,
            is_mixed_v2=meta.is_mixed_v2,
            scope=meta.scope,
            page_quant=meta.page_quant,
            group_size=meta.group_size,
            n_kv_heads=meta.n_kv_heads,
            n_tokens=meta.n_tokens,
            layers=tuple(
                mk.MongrelKVLayer(
                    layer_id=lv.layer_id,
                    head_dim=lv.head_dim,
                    is_global=lv.is_global,
                    quant=lv.quant,
                    k=_EMPTY_F32_CACHE,
                    v=_EMPTY_F32_CACHE,
                )
                for lv in meta.layers
            ),
        )
    if meta.format_name == "MHSP":
        return mk.Qwen4StatePage(
            envelope=meta.envelope,
            header=meta.header,
            layers=(),
            ple_conv=_EMPTY_F32_CACHE,
            tok_hist=_EMPTY_I32_CACHE,
            last_h_nextn=_EMPTY_F32_CACHE,
        )
    if meta.format_name == "CHSP":
        return mk.CascadeStatePage(
            envelope=meta.envelope,
            header=meta.header,
            mamba_layers=(),
            attn_layers=(),
            last_hidden=_EMPTY_F32_CACHE,
        )
    raise mk.MongrelKVValidationError(f"Unsupported validated page format {meta.format_name!r}")


class _BoundedLruCache:
    """Thread-safe bounded LRU cache accounting both entry count and approximate byte budget."""

    def __init__(self, max_entries: int, max_bytes: int) -> None:
        self._max_entries = max(0, int(max_entries))
        self._max_bytes = max(0, int(max_bytes))
        self._lock = threading.Lock()
        self._entries: "collections.OrderedDict[Any, Tuple[Any, int]]" = collections.OrderedDict()
        self._total_bytes = 0

    @property
    def enabled(self) -> bool:
        return self._max_entries > 0 and self._max_bytes > 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return self._total_bytes

    def get(self, key: Any) -> Optional[Any]:
        if not self.enabled:
            return None
        with self._lock:
            hit = self._entries.get(key)
            if hit is None:
                return None
            self._entries.move_to_end(key)
            return hit[0]

    def put(self, key: Any, value: Any, nbytes: int) -> bool:
        if not self.enabled:
            return False
        sz = max(1, int(nbytes))
        if sz > self._max_bytes:
            return False
        with self._lock:
            prev = self._entries.pop(key, None)
            if prev is not None:
                self._total_bytes -= prev[1]
            while self._entries and (
                len(self._entries) >= self._max_entries
                or self._total_bytes + sz > self._max_bytes
            ):
                _, (_, old_sz) = self._entries.popitem(last=False)
                self._total_bytes -= old_sz
            self._entries[key] = (value, sz)
            self._total_bytes += sz
            return True

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._total_bytes = 0


@dataclasses.dataclass(frozen=True)
class _VerifiedPageSummary:
    """Compact verified page summary reused across TOCTOU-safe digest or immutable path hits."""

    metadata: ValidatedPageMetadata
    sha256: str
    crc32: int
    nbytes: int
    manifest: Optional[Dict[str, Any]]
    source_path: Optional[Path]
    has_manifest: bool
    has_checksum: bool
    has_hmac: bool
    system_prompt_sha256: Optional[str]
    base_fingerprint: Optional[str]
    is_oscar_rv_folded: Optional[bool]
    captured_token_origin: int
    principal_scope: Optional[Tuple[int, int]]
    policy_generation: Any
    transaction_generation: Any
    valid_from_ts: Any
    valid_to_ts: Any
    model_fingerprint: Optional[str]
    tokenizer_fingerprint: Optional[str]
    adapter_fingerprint: Optional[str]
    prefix_token_sha256: Optional[str]
    approx_bytes: int


class MongrelKVVerificationCache:
    """Two-tier verification cache: TOCTOU-safe digest-keyed LRU + opt-in immutable path LRU.

    - Default (`immutable_page_cache=False`): mutable file paths still execute confined `openat`
      disk reads and SHA-256 + CRC32 hashing on every request; on digest match, `_digest_cache`
      skips binary parsing, JSON manifest parsing, HMAC-SHA256 verification, and `.raw` combined
      checksum re-hashing while re-enforcing all per-request constraints.
    - Opt-in (`immutable_page_cache=True`): tenant-scoped `_immutable_path_cache` skips disk I/O
      and blob hashing on warm path hits while still re-enforcing all per-request constraints.
      Call `invalidate_immutable_page_cache()` to atomically bump generation and purge path entries.
    """

    def __init__(
        self,
        *,
        digest_max_entries: int = 512,
        digest_max_bytes: int = 64 * 1024 * 1024,
        immutable_max_entries: int = 256,
        immutable_max_bytes: int = 64 * 1024 * 1024,
    ) -> None:
        self._digest_cache = _BoundedLruCache(digest_max_entries, digest_max_bytes)
        self._immutable_path_cache = _BoundedLruCache(immutable_max_entries, immutable_max_bytes)
        self._state_lock = threading.Lock()
        self._immutable_generation = 0
        self._digest_hits = 0
        self._digest_misses = 0
        self._immutable_hits = 0
        self._immutable_misses = 0

    @classmethod
    def from_policy(cls, policy: MongrelKVPolicy) -> "MongrelKVVerificationCache":
        return cls(
            digest_max_entries=policy.digest_cache_max_entries,
            digest_max_bytes=policy.digest_cache_max_bytes,
            immutable_max_entries=policy.immutable_page_cache_max_entries,
            immutable_max_bytes=policy.immutable_page_cache_max_bytes,
        )

    @property
    def immutable_generation(self) -> int:
        with self._state_lock:
            return self._immutable_generation

    def invalidate_immutable_page_cache(self) -> int:
        """Atomically bump generation and purge all opt-in immutable path cache entries."""
        with self._state_lock:
            self._immutable_generation += 1
            gen = self._immutable_generation
            self._immutable_path_cache.clear()
            return gen

    def clear(self) -> None:
        """Purge both digest and immutable path caches and advance generation."""
        with self._state_lock:
            self._immutable_generation += 1
            self._immutable_path_cache.clear()
            self._digest_cache.clear()

    def get_digest(self, key: Any) -> Optional[_VerifiedPageSummary]:
        hit = self._digest_cache.get(key)
        with self._state_lock:
            if hit is not None:
                self._digest_hits += 1
            else:
                self._digest_misses += 1
        return hit

    def put_digest(self, key: Any, summary: _VerifiedPageSummary) -> bool:
        return self._digest_cache.put(key, summary, summary.approx_bytes)

    def get_immutable(self, key: Any) -> Optional[_VerifiedPageSummary]:
        hit = self._immutable_path_cache.get(key)
        with self._state_lock:
            if hit is not None:
                self._immutable_hits += 1
            else:
                self._immutable_misses += 1
        return hit

    def put_immutable(self, key: Any, summary: _VerifiedPageSummary, expected_generation: int) -> bool:
        with self._state_lock:
            if self._immutable_generation != expected_generation:
                return False
            return self._immutable_path_cache.put(key, summary, summary.approx_bytes)

    def stats(self) -> Dict[str, int]:
        with self._state_lock:
            return {
                "digest_hits": self._digest_hits,
                "digest_misses": self._digest_misses,
                "digest_entries": len(self._digest_cache),
                "digest_bytes": self._digest_cache.total_bytes,
                "immutable_hits": self._immutable_hits,
                "immutable_misses": self._immutable_misses,
                "immutable_entries": len(self._immutable_path_cache),
                "immutable_bytes": self._immutable_path_cache.total_bytes,
                "immutable_generation": self._immutable_generation,
            }


def _build_verified_page_summary(
    meta: ValidatedPageMetadata,
    blob_sha: str,
    blob_crc: int,
    nbytes: int,
    manifest: Optional[Mapping[str, Any]],
    source_path: Optional[Path],
    *,
    has_hmac: bool,
) -> _VerifiedPageSummary:
    manifest_copy: Optional[Dict[str, Any]] = dict(manifest) if manifest is not None else None
    has_manifest = manifest_copy is not None
    ch_raw = manifest_copy.get("content_hash") if manifest_copy is not None else None
    chk_raw = manifest_copy.get("checksum") if manifest_copy is not None else None
    has_checksum = (
        isinstance(ch_raw, str)
        and bool(ch_raw.strip())
        and isinstance(chk_raw, str)
        and bool(chk_raw.strip())
    )
    sys_raw = manifest_copy.get("system_prompt_sha256") if manifest_copy is not None else None
    sys_norm = sys_raw.strip().lower() if isinstance(sys_raw, str) and sys_raw.strip() else None

    bfp_obj = manifest_copy.get("base_fingerprint") if manifest_copy is not None else None
    bfp_vo: Optional[str] = None
    bfp_folded: Optional[bool] = None
    if isinstance(bfp_obj, Mapping):
        vo_val = bfp_obj.get("vo_basis_sha256")
        if isinstance(vo_val, str) and vo_val.strip():
            bfp_vo = vo_val.strip().lower()
        fld_val = bfp_obj.get("is_oscar_rv_folded")
        if isinstance(fld_val, bool):
            bfp_folded = fld_val

    cto_raw = manifest_copy.get("captured_token_origin") if manifest_copy is not None else None
    cto = int(cto_raw) if isinstance(cto_raw, int) and not isinstance(cto_raw, bool) else 0

    ps_raw = manifest_copy.get("principal_scope") if manifest_copy is not None else None
    principal_scope: Optional[Tuple[int, int]] = None
    if (
        isinstance(ps_raw, (list, tuple))
        and len(ps_raw) == 2
        and all(isinstance(x, int) and not isinstance(x, bool) for x in ps_raw)
    ):
        principal_scope = (int(ps_raw[0]), int(ps_raw[1]))

    pg_val = manifest_copy.get("policy_generation", 0) if manifest_copy is not None else 0
    tg_val = manifest_copy.get("transaction_generation", 0) if manifest_copy is not None else 0
    vf_val = manifest_copy.get("valid_from_ts", 0) if manifest_copy is not None else 0
    vt_val = manifest_copy.get("valid_to_ts", 0) if manifest_copy is not None else 0

    def _opt_str(key: str) -> Optional[str]:
        if manifest_copy is None:
            return None
        v = manifest_copy.get(key)
        return v.strip() if isinstance(v, str) and v.strip() else None

    approx_bytes = 512 + len(meta.layers) * 64 + (len(repr(manifest_copy)) if manifest_copy is not None else 0)
    return _VerifiedPageSummary(
        metadata=meta,
        sha256=blob_sha,
        crc32=int(blob_crc) & 0xFFFFFFFF,
        nbytes=int(nbytes),
        manifest=manifest_copy,
        source_path=source_path,
        has_manifest=has_manifest,
        has_checksum=has_checksum,
        has_hmac=bool(has_hmac),
        system_prompt_sha256=sys_norm,
        base_fingerprint=bfp_vo,
        is_oscar_rv_folded=bfp_folded,
        captured_token_origin=cto,
        principal_scope=principal_scope,
        policy_generation=pg_val,
        transaction_generation=tg_val,
        valid_from_ts=vf_val,
        valid_to_ts=vt_val,
        model_fingerprint=_opt_str("model_fingerprint"),
        tokenizer_fingerprint=_opt_str("tokenizer_fingerprint"),
        adapter_fingerprint=_opt_str("adapter_fingerprint"),
        prefix_token_sha256=_opt_str("prefix_token_sha256"),
        approx_bytes=approx_bytes,
    )


def _verify_summary_request_constraints(
    summary: _VerifiedPageSummary,
    mk: Any,
    *,
    expected_crc32: Optional[Union[int, str]] = None,
    expected_sha256: Optional[str] = None,
    expected_system_prompt_sha256: Optional[str] = None,
    expected_base_fingerprint: Optional[Union[str, bytes]] = None,
    expected_is_oscar_rv_folded: Optional[bool] = None,
    expected_model_fingerprint: Optional[Union[str, bytes]] = None,
    expected_tokenizer_fingerprint: Optional[Union[str, bytes]] = None,
    expected_adapter_fingerprint: Optional[Union[str, bytes]] = None,
    expected_prefix_token_sha256: Optional[Union[str, bytes]] = None,
    hmac_key: Optional[Union[bytes, str]] = None,
    require_manifest: bool = False,
    require_checksum: bool = False,
    require_system_prompt_sha256: bool = False,
    require_base_fingerprint: bool = False,
    require_complete_hybrid_contract: bool = False,
    expected_principal_scope: Optional[Tuple[int, int]] = None,
    min_policy_generation: Optional[int] = None,
    min_transaction_generation: Optional[int] = None,
    current_unix_ts: Optional[int] = None,
) -> Tuple[str, int]:
    """Enforce every per-request security constraint against a cached `_VerifiedPageSummary`."""
    mk_sec = mk.security

    if expected_crc32 is not None:
        want_crc = mk_sec._parse_expected_crc32(expected_crc32)
        if not hmac.compare_digest(f"{summary.crc32:08x}", f"{want_crc:08x}"):
            raise mk.MongrelKVIntegrityError(
                f"MongrelKV CRC32 mismatch: got 0x{summary.crc32:08x}, expected 0x{want_crc:08x}"
            )
    if expected_sha256 is not None:
        want_sha = mk_sec._normalize_hex_digest(expected_sha256, "expected_sha256")
        if not hmac.compare_digest(summary.sha256, want_sha):
            raise mk.MongrelKVIntegrityError("MongrelKV payload SHA-256 mismatch")

    need_manifest_auth = (
        require_manifest
        or hmac_key is not None
        or require_checksum
        or expected_principal_scope is not None
        or min_policy_generation is not None
        or min_transaction_generation is not None
        or current_unix_ts is not None
    )
    if need_manifest_auth and not summary.has_manifest:
        raise mk.MongrelKVSecurityError(
            "Sidecar manifest is required by security policy but absent"
        )
    if hmac_key is not None and not summary.has_hmac:
        raise mk.MongrelKVSecurityError("Manifest HMAC authentication required")
    if (hmac_key is not None or require_checksum) and not summary.has_checksum:
        raise mk.MongrelKVSecurityError(
            "Authenticated / checksum-required manifest must bind non-empty content_hash and checksum"
        )

    if expected_principal_scope is not None:
        if summary.principal_scope is None or summary.principal_scope != tuple(expected_principal_scope):
            raise mk.MongrelKVSecurityError(
                f"Manifest principal_scope {summary.principal_scope!r} does not match authorized scope {expected_principal_scope!r}"
            )
    if min_policy_generation is not None:
        pg = summary.policy_generation
        if isinstance(pg, bool) or not isinstance(pg, int) or pg < min_policy_generation:
            raise mk.MongrelKVSecurityError(
                f"Manifest policy_generation {pg!r} < required {min_policy_generation}"
            )
    if min_transaction_generation is not None:
        tg = summary.transaction_generation
        if isinstance(tg, bool) or not isinstance(tg, int) or tg < min_transaction_generation:
            raise mk.MongrelKVSecurityError(
                f"Manifest transaction_generation {tg!r} < required {min_transaction_generation}"
            )
    if current_unix_ts is not None:
        vf = summary.valid_from_ts
        vt = summary.valid_to_ts
        if (
            isinstance(vf, bool)
            or isinstance(vt, bool)
            or not isinstance(vf, int)
            or not isinstance(vt, int)
            or current_unix_ts < vf
            or (vt > 0 and current_unix_ts > vt)
        ):
            raise mk.MongrelKVSecurityError(
                f"Manifest validity window [{vf}, {vt}] excludes timestamp {current_unix_ts}"
            )

    if require_system_prompt_sha256 or expected_system_prompt_sha256 is not None:
        if summary.system_prompt_sha256 is None:
            raise mk.MongrelKVSecurityError(
                "MongrelKV page missing required system_prompt_sha256 in manifest"
            )
        if expected_system_prompt_sha256 is not None:
            want_sys = mk_sec._normalize_hex_digest(
                expected_system_prompt_sha256, "expected_system_prompt_sha256"
            )
            if not hmac.compare_digest(summary.system_prompt_sha256, want_sys):
                raise mk.MongrelKVSecurityError("MongrelKV system_prompt_sha256 mismatch")

    need_bfp = (
        require_base_fingerprint
        or expected_base_fingerprint is not None
        or expected_is_oscar_rv_folded is not None
    )
    if need_bfp:
        if summary.base_fingerprint is None and summary.is_oscar_rv_folded is None:
            raise mk.MongrelKVSecurityError(
                "base_fingerprint verification requires nested manifest.base_fingerprint provenance"
            )
        if require_base_fingerprint or expected_base_fingerprint is not None:
            if summary.base_fingerprint is None:
                raise mk.MongrelKVSecurityError(
                    "manifest.base_fingerprint missing required vo_basis_sha256"
                )
            if expected_base_fingerprint is not None:
                want_base = mk_sec._normalize_hex_digest(
                    expected_base_fingerprint, "expected_base_fingerprint"
                )
                if not hmac.compare_digest(summary.base_fingerprint, want_base):
                    raise mk.MongrelKVSecurityError(
                        "MongrelKV manifest.base_fingerprint.vo_basis_sha256 does not match expected base_fingerprint"
                    )
        if expected_is_oscar_rv_folded is not None:
            if not isinstance(expected_is_oscar_rv_folded, bool):
                raise mk.MongrelKVSecurityError("expected_is_oscar_rv_folded must be a boolean")
            if summary.is_oscar_rv_folded is not expected_is_oscar_rv_folded:
                raise mk.MongrelKVSecurityError(
                    f"manifest.base_fingerprint.is_oscar_rv_folded ({summary.is_oscar_rv_folded!r}) "
                    f"!= expected {expected_is_oscar_rv_folded!r}"
                )

    meta = summary.metadata
    if meta.format_name in ("MHSP", "CHSP"):
        if require_complete_hybrid_contract and (
            expected_model_fingerprint is None
            or expected_tokenizer_fingerprint is None
            or expected_adapter_fingerprint is None
            or expected_prefix_token_sha256 is None
        ):
            raise mk.MongrelKVSecurityError(
                "Complete hybrid serving contract requires expected model, tokenizer, adapter, and prefix_token_sha256"
            )
        if meta.envelope is None:
            raise mk.MongrelKVSecurityError("Hybrid page metadata missing envelope")
        meta.envelope.verify_fingerprints(
            expected_model=expected_model_fingerprint,
            expected_tokenizer=expected_tokenizer_fingerprint,
            expected_adapter=expected_adapter_fingerprint,
            expected_prefix_token_sha256=expected_prefix_token_sha256,
        )
    else:
        if expected_model_fingerprint is not None:
            want_m = mk_sec._normalize_fingerprint_value(expected_model_fingerprint, "expected_model_fingerprint")
            if not summary.model_fingerprint:
                raise mk.MongrelKVSecurityError("MongrelKV page missing model_fingerprint in manifest")
            if not hmac.compare_digest(
                mk_sec._normalize_fingerprint_value(summary.model_fingerprint, "manifest.model_fingerprint"),
                want_m,
            ):
                raise mk.MongrelKVSecurityError("MongrelKV model_fingerprint mismatch")
        if expected_tokenizer_fingerprint is not None:
            want_tok = mk_sec._normalize_fingerprint_value(expected_tokenizer_fingerprint, "expected_tokenizer_fingerprint")
            if not summary.tokenizer_fingerprint:
                raise mk.MongrelKVSecurityError("MongrelKV page missing tokenizer_fingerprint in manifest")
            if not hmac.compare_digest(
                mk_sec._normalize_fingerprint_value(summary.tokenizer_fingerprint, "manifest.tokenizer_fingerprint"),
                want_tok,
            ):
                raise mk.MongrelKVSecurityError("MongrelKV tokenizer_fingerprint mismatch")
        if expected_adapter_fingerprint is not None:
            want_adp = mk_sec._normalize_fingerprint_value(expected_adapter_fingerprint, "expected_adapter_fingerprint")
            if not summary.adapter_fingerprint:
                raise mk.MongrelKVSecurityError("MongrelKV page missing adapter_fingerprint in manifest")
            if not hmac.compare_digest(
                mk_sec._normalize_fingerprint_value(summary.adapter_fingerprint, "manifest.adapter_fingerprint"),
                want_adp,
            ):
                raise mk.MongrelKVSecurityError("MongrelKV adapter_fingerprint mismatch")
        if expected_prefix_token_sha256 is not None:
            want_pre = mk_sec._normalize_hex_digest(expected_prefix_token_sha256, "expected_prefix_token_sha256")
            if not summary.prefix_token_sha256:
                raise mk.MongrelKVSecurityError("MongrelKV page missing prefix_token_sha256 in manifest")
            if not hmac.compare_digest(
                mk_sec._normalize_hex_digest(summary.prefix_token_sha256, "manifest.prefix_token_sha256"),
                want_pre,
            ):
                raise mk.MongrelKVSecurityError("MongrelKV prefix_token_sha256 mismatch")

    return summary.sha256, summary.crc32


def _loaded_page_from_summary(mk: Any, summary: _VerifiedPageSummary) -> Any:
    return mk.LoadedMongrelKVPage(
        page=summary.metadata,
        sha256=summary.sha256,
        crc32=summary.crc32,
        nbytes=summary.nbytes,
        manifest=dict(summary.manifest) if summary.manifest is not None else None,
        source_path=summary.source_path,
    )


def _verify_cold_page_security(
    mk: Any,
    raw_blob: bytes,
    meta: ValidatedPageMetadata,
    *,
    manifest: Optional[Mapping[str, Any]] = None,
    raw_sidecar_bytes: Optional[bytes] = None,
    precomputed_sha256: Optional[str] = None,
    precomputed_crc32: Optional[int] = None,
    **sec_kwargs: Any,
) -> Tuple[str, int]:
    """Run full canonical `mk.verify_page_security` using an ephemeral zero-tensor shim."""
    shim = _build_ephemeral_security_page_shim(mk, meta)
    extra: Dict[str, Any] = {}
    if precomputed_sha256 is not None or precomputed_crc32 is not None:
        # Canonical mongrelkv >= 1.0.2 supports precomputed digests directly; fall back if older.
        import inspect

        try:
            params = inspect.signature(mk.verify_page_security).parameters
            if precomputed_sha256 is not None and "precomputed_sha256" in params:
                extra["precomputed_sha256"] = precomputed_sha256
            if precomputed_crc32 is not None and "precomputed_crc32" in params:
                extra["precomputed_crc32"] = precomputed_crc32
        except (TypeError, ValueError):
            pass
    return mk.verify_page_security(
        raw_blob,
        shim,
        manifest=manifest,
        raw_sidecar_bytes=raw_sidecar_bytes,
        **extra,
        **sec_kwargs,
    )


def _verify_cached_page_security(
    meta: ValidatedPageMetadata,
    blob_sha256: str,
    blob_crc32: int,
    mk: Any,
    *,
    expected_crc32: Optional[Union[int, str]] = None,
    expected_sha256: Optional[str] = None,
    expected_system_prompt_sha256: Optional[str] = None,
    expected_base_fingerprint: Optional[Union[str, bytes]] = None,
    expected_is_oscar_rv_folded: Optional[bool] = None,
    expected_model_fingerprint: Optional[Union[str, bytes]] = None,
    expected_tokenizer_fingerprint: Optional[Union[str, bytes]] = None,
    expected_adapter_fingerprint: Optional[Union[str, bytes]] = None,
    expected_prefix_token_sha256: Optional[Union[str, bytes]] = None,
    hmac_key: Optional[Union[bytes, str]] = None,
    require_manifest: bool = False,
    require_checksum: bool = False,
    expected_principal_scope: Optional[Tuple[int, int]] = None,
    min_policy_generation: Optional[int] = None,
    min_transaction_generation: Optional[int] = None,
    current_unix_ts: Optional[int] = None,
) -> Tuple[str, int]:
    """Verify all page-handle security constraints using cached metadata & digests (zero re-parse/re-hash)."""
    mk_sec = mk.security

    if expected_crc32 is not None:
        want_crc = mk_sec._parse_expected_crc32(expected_crc32)
        if not hmac.compare_digest(f"{blob_crc32:08x}", f"{want_crc:08x}"):
            raise mk.MongrelKVIntegrityError(
                f"MongrelKV CRC32 mismatch: got 0x{blob_crc32:08x}, expected 0x{want_crc:08x}"
            )
    if expected_sha256 is not None:
        want_sha = mk_sec._normalize_hex_digest(expected_sha256, "expected_sha256")
        if not hmac.compare_digest(blob_sha256, want_sha):
            raise mk.MongrelKVIntegrityError("MongrelKV payload SHA-256 mismatch")

    # Cached page_handle entries never carry a sidecar manifest; fail closed on any manifest-only policy.
    if (
        require_manifest
        or hmac_key is not None
        or require_checksum
        or expected_principal_scope is not None
        or min_policy_generation is not None
        or min_transaction_generation is not None
        or current_unix_ts is not None
    ):
        raise mk.MongrelKVSecurityError(
            "Sidecar manifest is required by security policy but absent"
        )

    if expected_system_prompt_sha256 is not None:
        raise mk.MongrelKVSecurityError(
            "MongrelKV page missing required system_prompt_sha256 in manifest"
        )

    if expected_base_fingerprint is not None or expected_is_oscar_rv_folded is not None:
        raise mk.MongrelKVSecurityError(
            "base_fingerprint verification requires nested manifest.base_fingerprint provenance"
        )

    if meta.format_name in ("MHSP", "CHSP"):
        if meta.envelope is None:
            raise mk.MongrelKVSecurityError("Hybrid page metadata missing envelope")
        meta.envelope.verify_fingerprints(
            expected_model=expected_model_fingerprint,
            expected_tokenizer=expected_tokenizer_fingerprint,
            expected_adapter=expected_adapter_fingerprint,
            expected_prefix_token_sha256=expected_prefix_token_sha256,
        )
    else:
        if expected_model_fingerprint is not None:
            mk_sec._normalize_fingerprint_value(expected_model_fingerprint, "expected_model_fingerprint")
            raise mk.MongrelKVSecurityError("MongrelKV page missing model_fingerprint in manifest")
        if expected_tokenizer_fingerprint is not None:
            mk_sec._normalize_fingerprint_value(expected_tokenizer_fingerprint, "expected_tokenizer_fingerprint")
            raise mk.MongrelKVSecurityError("MongrelKV page missing tokenizer_fingerprint in manifest")
        if expected_adapter_fingerprint is not None:
            mk_sec._normalize_fingerprint_value(expected_adapter_fingerprint, "expected_adapter_fingerprint")
            raise mk.MongrelKVSecurityError("MongrelKV page missing adapter_fingerprint in manifest")
        if expected_prefix_token_sha256 is not None:
            mk_sec._normalize_hex_digest(expected_prefix_token_sha256, "expected_prefix_token_sha256")
            raise mk.MongrelKVSecurityError("MongrelKV page missing prefix_token_sha256 in manifest")

    return blob_sha256, blob_crc32


def _load_confined_page_fast(
    mk: Any,
    page_path: str,
    allowed_dir: Path,
    load_kwargs: Dict[str, Any],
    *,
    verification_cache: Optional[MongrelKVVerificationCache] = None,
    policy_digest: str = "",
) -> Tuple[Any, Optional[_VerifiedPageSummary]]:
    """Confined disk load using canonical `mongrelkv.security` openat + TOCTOU-safe digest cache."""
    mk_sec = getattr(mk, "security", None)
    if (
        mk_sec is None
        or not hasattr(mk_sec, "_open_confined_parent_dirfd")
        or not hasattr(mk_sec, "_read_confined_leaf")
        or not hasattr(mk_sec, "_read_confined_file")
    ):
        return mk.load_mongrelkv_page(page_path, allowed_dir=allowed_dir, **load_kwargs), None

    kw = dict(load_kwargs)
    manifest_path = kw.pop("manifest_path", None)
    strict_bolt_geometry = bool(kw.pop("strict_bolt_geometry", False))

    max_blob = _resolve_sdk_max_blob_bytes(mk)
    max_manifest = int(mk.MAX_MANIFEST_BYTES)
    raw_manifest: Optional[bytes] = None
    manifest_label = ""
    raw_sidecar_bytes: Optional[bytes] = None

    parent_fd, leaf, resolved = mk_sec._open_confined_parent_dirfd(allowed_dir, str(page_path))
    try:
        raw_blob = mk_sec._read_confined_leaf(
            parent_fd, leaf, max_blob, str(page_path), optional=False
        )
        assert raw_blob is not None
        stem = Path(leaf).stem
        raw_sidecar_bytes = mk_sec._read_confined_leaf(
            parent_fd, f"{stem}.raw", max_blob, f"{stem}.raw", optional=True
        )
        if manifest_path is None:
            raw_manifest = mk_sec._read_confined_leaf(
                parent_fd,
                f"{stem}.manifest.json",
                max_manifest,
                f"{stem}.manifest.json",
                optional=True,
            )
            if raw_manifest is not None:
                manifest_label = f"{stem}.manifest.json"
            else:
                raw_manifest = mk_sec._read_confined_leaf(
                    parent_fd,
                    f"{leaf}.manifest.json",
                    max_manifest,
                    f"{leaf}.manifest.json",
                    optional=True,
                )
                if raw_manifest is not None:
                    manifest_label = f"{leaf}.manifest.json"
    finally:
        os.close(parent_fd)

    if manifest_path is not None:
        raw_manifest, _ = mk_sec._read_confined_file(
            allowed_dir, str(manifest_path), max_manifest
        )
        manifest_label = str(manifest_path)

    blob_sha, blob_crc = _compute_page_digests(raw_blob)
    manifest_sha = hashlib.sha256(raw_manifest).hexdigest() if raw_manifest is not None else ""
    raw_sha = hashlib.sha256(raw_sidecar_bytes).hexdigest() if raw_sidecar_bytes is not None else ""
    hk_val = kw.get("hmac_key")
    if isinstance(hk_val, str):
        hmac_fp = hashlib.sha256(hk_val.encode("utf-8")).hexdigest()
    elif isinstance(hk_val, (bytes, bytearray)):
        hmac_fp = hashlib.sha256(bytes(hk_val)).hexdigest()
    else:
        hmac_fp = ""

    digest_key = (
        "disk",
        blob_sha,
        blob_crc,
        manifest_sha,
        raw_sha,
        policy_digest,
        hmac_fp,
        strict_bolt_geometry,
    )
    if verification_cache is not None:
        cached_summary = verification_cache.get_digest(digest_key)
        if cached_summary is not None:
            _verify_summary_request_constraints(cached_summary, mk, **kw)
            summary_out = dataclasses.replace(cached_summary, source_path=resolved)
            return _loaded_page_from_summary(mk, summary_out), summary_out

    manifest_obj: Optional[Dict[str, Any]] = None
    if raw_manifest is not None:
        manifest_obj = mk.parse_strict_json_object(raw_manifest, manifest_label or "manifest.json")

    meta = validate_mongrelkv_page_fast(
        raw_blob, strict_bolt_geometry=strict_bolt_geometry, mk=mk
    )
    verified_sha, verified_crc = _verify_cold_page_security(
        mk,
        raw_blob,
        meta,
        manifest=manifest_obj,
        raw_sidecar_bytes=raw_sidecar_bytes,
        precomputed_sha256=blob_sha,
        precomputed_crc32=blob_crc,
        **kw,
    )
    summary = _build_verified_page_summary(
        meta,
        verified_sha,
        verified_crc,
        len(raw_blob),
        manifest_obj,
        resolved,
        has_hmac=kw.get("hmac_key") is not None,
    )
    if verification_cache is not None:
        verification_cache.put_digest(digest_key, summary)
    return _loaded_page_from_summary(mk, summary), summary


def _load_confined_page_from_dirs(
    mk: Any,
    page_path: str,
    allowed_dirs: Tuple[Path, ...],
    load_kwargs: Dict[str, Any],
    *,
    verification_cache: Optional[MongrelKVVerificationCache] = None,
    policy: Optional[MongrelKVPolicy] = None,
    tenant_id: str = "",
) -> Any:
    if not allowed_dirs:
        raise DunnoMongrelKVError(
            "Disk-based MongrelKV page loading is disabled (configure --enable-mongrel-kv-dir)"
        )
    policy_digest = policy.policy_digest() if policy is not None else ""
    use_immutable = bool(
        policy is not None and policy.immutable_page_cache and verification_cache is not None
    )
    manifest_path = load_kwargs.get("manifest_path")
    strict_bolt_geometry = bool(load_kwargs.get("strict_bolt_geometry", False))
    imm_gen = verification_cache.immutable_generation if use_immutable and verification_cache is not None else 0
    imm_key = (
        tenant_id,
        allowed_dirs,
        str(page_path),
        str(manifest_path) if manifest_path is not None else None,
        policy_digest,
        imm_gen,
        strict_bolt_geometry,
    )
    if use_immutable and verification_cache is not None:
        imm_hit = verification_cache.get_immutable(imm_key)
        if imm_hit is not None:
            kw_check = dict(load_kwargs)
            kw_check.pop("manifest_path", None)
            kw_check.pop("strict_bolt_geometry", None)
            _verify_summary_request_constraints(imm_hit, mk, **kw_check)
            return _loaded_page_from_summary(mk, imm_hit)

    last_not_found: Optional[Exception] = None
    for allowed_dir in allowed_dirs:
        try:
            lp, summary = _load_confined_page_fast(
                mk,
                page_path,
                allowed_dir,
                load_kwargs,
                verification_cache=verification_cache,
                policy_digest=policy_digest,
            )
            if use_immutable and verification_cache is not None and summary is not None:
                verification_cache.put_immutable(imm_key, summary, imm_gen)
            return lp
        except mk.MongrelKVSecurityError as exc:
            msg = str(exc)
            # Only fall through to next allowlist dir on pure ENOENT of the requested path itself.
            # NEVER fall through on symlink/FIFO/traversal/sidecar/HMAC/checksum/policy failure!
            if msg.startswith(("MongrelKV file not found:", "MongrelKV page path component not found:")):
                last_not_found = exc
                continue
            raise
    assert last_not_found is not None
    raise last_not_found


def _validate_page_entries(
    mk_req: Mapping[str, Any],
    policy: MongrelKVPolicy,
) -> List[Dict[str, Any]]:
    unknown = set(mk_req.keys()) - _ALLOWED_MONGREL_KV_REQUEST_KEYS
    if unknown:
        raise DunnoMongrelKVError(f"Unknown keys in mongrel_kv request object: {sorted(unknown)}")

    has_path = mk_req.get("page_path") is not None
    has_paths = mk_req.get("page_paths") is not None
    has_handle = mk_req.get("page_handle") is not None
    has_handles = mk_req.get("page_handles") is not None
    has_pages = mk_req.get("pages") is not None
    has_b64 = mk_req.get("page_b64") is not None
    has_b64s = mk_req.get("pages_b64") is not None

    mode_count = sum(
        int(x)
        for x in (has_path, has_paths, has_handle, has_handles, has_pages, has_b64, has_b64s)
    )
    if mode_count == 0:
        raise DunnoMongrelKVError(
            "mongrel_kv must specify one of page_path, page_paths, page_handle, page_handles, pages, page_b64, or pages_b64"
        )
    if mode_count > 1:
        raise DunnoMongrelKVError(
            "mongrel_kv must specify exactly one page source (page_path / page_paths / page_handle / page_handles / pages / page_b64 / pages_b64)"
        )

    entries: List[Dict[str, Any]] = []
    if has_handle:
        if any(mk_req.get(k) is not None for k in ("manifest", "manifests", "manifest_path", "raw_b64")):
            raise DunnoMongrelKVError(
                "Cached page_handle mode forbids manifest/manifests/manifest_path/raw_b64"
            )
        h = mk_req["page_handle"]
        if not isinstance(h, str) or not h.strip():
            raise DunnoMongrelKVError("mongrel_kv.page_handle must be a non-empty string")
        entries.append({
            "page_handle": h.strip(),
            "expected_sha256": mk_req.get("expected_sha256"),
            "expected_crc32": mk_req.get("expected_crc32"),
        })
    elif has_handles:
        if any(mk_req.get(k) is not None for k in ("manifest", "manifests", "manifest_path", "raw_b64")):
            raise DunnoMongrelKVError(
                "Cached page_handles mode forbids manifest/manifests/manifest_path/raw_b64"
            )
        hs = mk_req["page_handles"]
        if not isinstance(hs, list) or not hs:
            raise DunnoMongrelKVError("mongrel_kv.page_handles must be a non-empty list of strings")
        for idx, h in enumerate(hs):
            if not isinstance(h, str) or not h.strip():
                raise DunnoMongrelKVError(f"mongrel_kv.page_handles[{idx}] must be a non-empty string")
            entries.append({"page_handle": h.strip()})
        if len(entries) == 1:
            entries[0]["expected_sha256"] = mk_req.get("expected_sha256")
            entries[0]["expected_crc32"] = mk_req.get("expected_crc32")
        elif any(mk_req.get(k) is not None for k in ("expected_sha256", "expected_crc32")):
            raise DunnoMongrelKVError(
                "Single-page fields (expected_sha256/expected_crc32) cannot be used with multi-page page_handles; use pages[]"
            )
    elif has_path:
        if mk_req.get("manifest") is not None or mk_req.get("manifests") is not None or mk_req.get("raw_b64") is not None:
            raise DunnoMongrelKVError(
                "Disk page_path mode forbids inline manifest/manifests/raw_b64 (sidecars must load from allowlist dir)"
            )
        p = mk_req["page_path"]
        if not isinstance(p, str) or not p.strip():
            raise DunnoMongrelKVError("mongrel_kv.page_path must be a non-empty string")
        entries.append({
            "page_path": p,
            "manifest_path": mk_req.get("manifest_path"),
            "expected_sha256": mk_req.get("expected_sha256"),
            "expected_crc32": mk_req.get("expected_crc32"),
        })
    elif has_paths:
        if mk_req.get("manifest") is not None or mk_req.get("manifests") is not None or mk_req.get("raw_b64") is not None:
            raise DunnoMongrelKVError(
                "Disk page_paths mode forbids inline manifest/manifests/raw_b64"
            )
        ps = mk_req["page_paths"]
        if not isinstance(ps, list) or not ps:
            raise DunnoMongrelKVError("mongrel_kv.page_paths must be a non-empty list of strings")
        for idx, p in enumerate(ps):
            if not isinstance(p, str) or not p.strip():
                raise DunnoMongrelKVError(f"mongrel_kv.page_paths[{idx}] must be a non-empty string")
            entries.append({"page_path": p})
        if len(entries) == 1:
            entries[0]["manifest_path"] = mk_req.get("manifest_path")
            entries[0]["expected_sha256"] = mk_req.get("expected_sha256")
            entries[0]["expected_crc32"] = mk_req.get("expected_crc32")
        elif any(mk_req.get(k) is not None for k in ("manifest_path", "expected_sha256", "expected_crc32")):
            raise DunnoMongrelKVError(
                "Single-page fields (manifest_path/expected_sha256/expected_crc32) cannot be used with multi-page page_paths; use pages[]"
            )
    elif has_b64:
        if not policy.allow_inline:
            raise DunnoMongrelKVError(
                "Inline MongrelKV page_b64 payloads are disabled (opt in with --mongrel-kv-allow-inline)"
            )
        if mk_req.get("manifest_path") is not None or mk_req.get("manifests") is not None:
            raise DunnoMongrelKVError("Inline page_b64 forbids manifest_path/manifests")
        entries.append({
            "page_b64": mk_req["page_b64"],
            "manifest": mk_req.get("manifest"),
            "raw_b64": mk_req.get("raw_b64"),
            "expected_sha256": mk_req.get("expected_sha256"),
            "expected_crc32": mk_req.get("expected_crc32"),
        })
    elif has_b64s:
        if not policy.allow_inline:
            raise DunnoMongrelKVError(
                "Inline MongrelKV pages_b64 payloads are disabled (opt in with --mongrel-kv-allow-inline)"
            )
        if mk_req.get("manifest_path") is not None or mk_req.get("manifest") is not None:
            raise DunnoMongrelKVError("Inline pages_b64 forbids single-page manifest_path/manifest (use manifests[])")
        b64s = mk_req["pages_b64"]
        if not isinstance(b64s, list) or not b64s:
            raise DunnoMongrelKVError("mongrel_kv.pages_b64 must be a non-empty list")
        manifests = mk_req.get("manifests")
        if manifests is not None:
            if not isinstance(manifests, list) or len(manifests) != len(b64s):
                raise DunnoMongrelKVError("mongrel_kv.manifests length must match pages_b64 length")
        if len(b64s) > 1 and any(mk_req.get(k) is not None for k in ("raw_b64", "expected_sha256", "expected_crc32")):
            raise DunnoMongrelKVError(
                "Single-page fields (raw_b64/expected_sha256/expected_crc32) cannot be used with multi-page pages_b64; use pages[]"
            )
        for idx, b in enumerate(b64s):
            entry = {
                "page_b64": b,
                "manifest": manifests[idx] if manifests is not None else None,
            }
            if len(b64s) == 1:
                entry["raw_b64"] = mk_req.get("raw_b64")
                entry["expected_sha256"] = mk_req.get("expected_sha256")
                entry["expected_crc32"] = mk_req.get("expected_crc32")
            entries.append(entry)
    else:
        if any(mk_req.get(k) is not None for k in ("manifest", "manifests", "manifest_path", "raw_b64", "expected_sha256", "expected_crc32")):
            raise DunnoMongrelKVError(
                "Per-page fields must be nested inside each pages[] element rather than top-level mongrel_kv"
            )
        raw_pages = mk_req["pages"]
        if not isinstance(raw_pages, list) or not raw_pages:
            raise DunnoMongrelKVError("mongrel_kv.pages must be a non-empty list")
        for idx, item in enumerate(raw_pages):
            if not isinstance(item, Mapping):
                raise DunnoMongrelKVError(f"mongrel_kv.pages[{idx}] must be a JSON object")
            unk = set(item.keys()) - _ALLOWED_PAGE_ENTRY_KEYS
            if unk:
                raise DunnoMongrelKVError(f"Unknown keys in mongrel_kv.pages[{idx}]: {sorted(unk)}")
            has_ep = item.get("page_path") is not None
            has_eh = item.get("page_handle") is not None
            has_eb = item.get("page_b64") is not None
            if sum(int(x) for x in (has_ep, has_eh, has_eb)) != 1:
                raise DunnoMongrelKVError(
                    f"mongrel_kv.pages[{idx}] must set exactly one of page_path, page_handle, or page_b64"
                )
            if has_eh and any(item.get(k) is not None for k in ("manifest", "manifest_path", "raw_b64")):
                raise DunnoMongrelKVError(
                    f"mongrel_kv.pages[{idx}] cached page_handle forbids manifest/manifest_path/raw_b64"
                )
            if has_ep and (item.get("manifest") is not None or item.get("raw_b64") is not None):
                raise DunnoMongrelKVError(
                    f"mongrel_kv.pages[{idx}] disk page_path forbids inline manifest/raw_b64"
                )
            if has_eb and item.get("manifest_path") is not None:
                raise DunnoMongrelKVError(
                    f"mongrel_kv.pages[{idx}] inline page_b64 forbids manifest_path"
                )
            if has_eb and not policy.allow_inline:
                raise DunnoMongrelKVError(
                    "Inline MongrelKV page_b64 payloads are disabled (opt in with --mongrel-kv-allow-inline)"
                )
            entries.append(dict(item))

    return entries


def _validate_arch_format_match(mk: Any, page: Any, arch: str, policy: MongrelKVPolicy) -> str:
    """Enforce strict architecture <-> wire-format matching (fail closed on cross-arch)."""
    if isinstance(page, ValidatedPageMetadata):
        fmt = page.format_name
        if fmt == "MKKV":
            if arch != "gemma4":
                raise DunnoMongrelKVError(
                    f"MKKV sparse KV page is incompatible with architecture {arch!r} (requires 'gemma4')"
                )
            return "MKKV"
        if fmt == "MHSP":
            if arch != "qwen4":
                raise DunnoMongrelKVError(
                    f"MHSP hybrid state page is incompatible with architecture {arch!r} (requires 'qwen4')"
                )
            if policy.mtp_active and int(page.has_mtp) == 0:
                raise DunnoMongrelKVError(
                    "MTP speculative drafting is active on this server, but MHSP page has has_mtp=0 "
                    "(fail-closed MTP rollback safety: disable MTP or supply an MTP-enabled MHSP page)"
                )
            if policy.drafter_active:
                raise DunnoMongrelKVError(
                    "External speculative drafter is active on this server; fail-closed rollback safety "
                    "requires disabling speculative drafter on MHSP hybrid state turns"
                )
            return "MHSP"
        if fmt == "CHSP":
            if arch != "nemotron":
                raise DunnoMongrelKVError(
                    f"CHSP hybrid state page is incompatible with architecture {arch!r} (requires 'nemotron')"
                )
            if int(page.rope_dim) != 0:
                raise DunnoMongrelKVError(
                    f"CHSP Cascade 3 / Nemotron-H requires pure-NoPE rope_dim == 0 (got {page.rope_dim})"
                )
            if policy.mtp_active or policy.drafter_active:
                raise DunnoMongrelKVError(
                    "Speculative/MTP drafting is active; fail-closed rollback safety requires disabling "
                    "speculative drafting on CHSP hybrid state turns"
                )
            return "CHSP"
        raise DunnoMongrelKVError(f"Unsupported validated MongrelKV page format: {fmt!r}")

    if isinstance(page, mk.MongrelKVPage):
        if arch != "gemma4":
            raise DunnoMongrelKVError(
                f"MKKV sparse KV page is incompatible with architecture {arch!r} (requires 'gemma4')"
            )
        return "MKKV"
    if isinstance(page, mk.Qwen4StatePage):
        if arch != "qwen4":
            raise DunnoMongrelKVError(
                f"MHSP hybrid state page is incompatible with architecture {arch!r} (requires 'qwen4')"
            )
        if policy.mtp_active and page.header.has_mtp == 0:
            raise DunnoMongrelKVError(
                "MTP speculative drafting is active on this server, but MHSP page has has_mtp=0 "
                "(fail-closed MTP rollback safety: disable MTP or supply an MTP-enabled MHSP page)"
            )
        if policy.drafter_active:
            raise DunnoMongrelKVError(
                "External speculative drafter is active on this server; fail-closed rollback safety "
                "requires disabling speculative drafter on MHSP hybrid state turns"
            )
        return "MHSP"
    if isinstance(page, mk.CascadeStatePage):
        if arch != "nemotron":
            raise DunnoMongrelKVError(
                f"CHSP hybrid state page is incompatible with architecture {arch!r} (requires 'nemotron')"
            )
        if int(page.header.rope_dim) != 0:
            raise DunnoMongrelKVError(
                f"CHSP Cascade 3 / Nemotron-H requires pure-NoPE rope_dim == 0 (got {page.header.rope_dim})"
            )
        if policy.mtp_active or policy.drafter_active:
            raise DunnoMongrelKVError(
                "Speculative/MTP drafting is active; fail-closed rollback safety requires disabling "
                "speculative drafting on CHSP hybrid state turns"
            )
        return "CHSP"
    raise DunnoMongrelKVError(f"Unsupported parsed MongrelKV page type: {type(page).__name__}")


@dataclasses.dataclass(frozen=True)
class SwaSkipSpan:
    """Empty-SWA skip interval `[start, end)` for sparse global-only `MKKV` hydration."""

    start: int
    end: int

    def contains(self, pos: int) -> bool:
        return self.start <= pos < self.end

    @property
    def length(self) -> int:
        return max(0, self.end - self.start)

    def to_dict(self) -> Dict[str, int]:
        return {"start": self.start, "end": self.end}


@dataclasses.dataclass(frozen=True)
class PreparedMongrelKVRequest:
    """Verified MongrelKV turn ready for isolated single-stream upstream dispatch."""

    upstream_req: Dict[str, Any]
    base_model: str
    arch: str
    format_name: str
    cache_salt: str
    pos_offset: int
    total_tokens: int
    page_sha256s: Tuple[str, ...]
    page_crc32s: Tuple[int, ...]
    loaded_pages: Tuple[Any, ...]
    swa_skip_span: Optional[SwaSkipSpan]
    effective_system_prompt_sha256: str


def validate_completions_mongrel_kv_request(
    *,
    loaded_pages: Sequence[Any],
    expected_system_prompt_sha256: Optional[str] = None,
) -> None:
    """Unconditionally reject ANY `system_prompt_sha256`-bound page on `/v1/completions` (even `sha256("")`)."""
    if expected_system_prompt_sha256 is not None:
        raise DunnoMongrelKVError(
            "/v1/completions cannot satisfy system_prompt_sha256 binding (use /v1/chat/completions)"
        )
    for lp in loaded_pages:
        if lp.system_prompt_sha256 is not None:
            raise DunnoMongrelKVError(
                "/v1/completions unconditionally rejects system_prompt_sha256-bound MongrelKV pages "
                "(including empty-prompt sha256('')); use /v1/chat/completions"
            )


def sanitize_standard_cache_salt(body: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
    """Escape caller-supplied `mongrelkv:` `cache_salt` on non-MongrelKV requests (`spec/SECURITY.md §5`)."""
    escaped = False
    out = body

    if "cache_salt" in body and body["cache_salt"] is not None:
        raw_s = body["cache_salt"]
        new_s = escape_standard_cache_salt_fast(raw_s)
        if new_s != raw_s:
            out = dict(out)
            out["cache_salt"] = new_s
            escaped = True

    eb = out.get("extra_body")
    if isinstance(eb, Mapping) and "cache_salt" in eb and eb["cache_salt"] is not None:
        raw_es = eb["cache_salt"]
        new_es = escape_standard_cache_salt_fast(raw_es)
        if new_es != raw_es:
            if out is body:
                out = dict(out)
            neb = dict(eb)
            neb["cache_salt"] = new_es
            out["extra_body"] = neb
            escaped = True

    return out, escaped


def prepare_mongrel_kv_chat_request(
    raw_body_bytes: bytes,
    *,
    policy: MongrelKVPolicy,
    effective_model_profile: str,
    backend_model: str,
    backend_name: str,
    supported_efforts: Tuple[str, ...],
    base_model: str,
    model_suffix: Optional[str],
    endpoint: str = "/v1/chat/completions",
    page_cache: Optional["MongrelKVPageCache"] = None,
    verification_cache: Optional[MongrelKVVerificationCache] = None,
    header_tenant_id: Optional[str] = None,
) -> PreparedMongrelKVRequest:
    """Strictly parse, authenticate, verify, and isolate a MongrelKV chat request pre-stream."""
    if not policy.enabled:
        raise DunnoMongrelKVError(
            "MongrelKV is disabled on this server (opt in with --enable-mongrel-kv-dir or --mongrel-kv-allow-inline)"
        )

    mk = import_canonical_mongrelkv()

    # 1. Strict JSON object parsing on raw HTTP request bytes (rejects duplicate keys!)
    try:
        body = mk.parse_strict_json_object(raw_body_bytes, "request body")
    except mk.MongrelKVError as exc:
        raise DunnoMongrelKVError(f"Strict JSON request validation failed: {exc}") from exc

    # 2. Extract and deduplicate mongrel_kv object (top-level vs extra_body)
    top_has = "mongrel_kv" in body and body["mongrel_kv"] is not None
    eb = body.get("extra_body")
    if eb is not None and not isinstance(eb, Mapping):
        raise DunnoMongrelKVError("extra_body must be a JSON object")
    eb_has = isinstance(eb, Mapping) and "mongrel_kv" in eb and eb["mongrel_kv"] is not None
    if top_has and eb_has:
        raise DunnoMongrelKVError("mongrel_kv must not be specified in both top-level body and extra_body")
    mk_req = body["mongrel_kv"] if top_has else (eb["mongrel_kv"] if eb_has else None)
    if not isinstance(mk_req, Mapping):
        raise DunnoMongrelKVError("mongrel_kv must be a JSON object")

    # 3. Reject conflicting DUNNO multi-sample/consensus request modes
    if model_suffix == "-consensus":
        raise DunnoMongrelKVError("'-consensus' multi-sample routing is incompatible with MongrelKV turns")
    for multi_key in ("n", "best_of"):
        mv = body.get(multi_key)
        if mv is not None:
            if isinstance(mv, bool) or not isinstance(mv, int) or mv != 1:
                raise DunnoMongrelKVError(f"{multi_key}={mv!r} > 1 is forbidden on MongrelKV turns")

    # 4. Enforce fail-closed architecture resolution (never trusting spoofed client model)
    arch = resolve_effective_arch(
        policy,
        effective_model_profile=effective_model_profile,
        backend_model=backend_model,
        backend_name=backend_name,
        request_model=str(body.get("model") or ""),
    )

    # 5. Pre-stream thinking/reasoning & multimodal media rejection
    validate_no_thinking_or_reasoning(body)
    validate_no_multimodal_media(body)

    # 6. Validate request-level MongrelKV parameters
    entries = _validate_page_entries(mk_req, policy)

    raw_pos_offset = mk_req.get("pos_offset", 0)
    if isinstance(raw_pos_offset, bool) or not isinstance(raw_pos_offset, int) or raw_pos_offset < 0 or raw_pos_offset > 0xFFFFFFFF:
        raise DunnoMongrelKVError(f"mongrel_kv.pos_offset must be uint32, got {raw_pos_offset!r}")
    pos_offset = int(raw_pos_offset)

    raw_tenant = mk_req.get("tenant_id")
    if raw_tenant is not None and (not isinstance(raw_tenant, str) or "\x00" in raw_tenant):
        raise DunnoMongrelKVError("mongrel_kv.tenant_id must be a string without NUL bytes")
    if header_tenant_id is not None and (not isinstance(header_tenant_id, str) or "\x00" in header_tenant_id):
        raise DunnoMongrelKVError("X-Tenant-Id header must be a string without NUL bytes")
    hdr_t = (header_tenant_id or "").strip()
    body_t = (raw_tenant or "").strip() if raw_tenant is not None else ""
    if hdr_t and body_t and hdr_t != body_t:
        raise DunnoMongrelKVError(
            "X-Tenant-Id header conflicts with mongrel_kv.tenant_id"
        )
    tenant_id = hdr_t if hdr_t else body_t

    # Policy precedence (never allow request downgrade!)
    exp_sys = _merge_policy_digest(policy.expected_system_prompt_sha256, mk_req.get("system_prompt_sha256"), "system_prompt_sha256")
    exp_bfp = _merge_policy_digest(policy.expected_base_fingerprint, mk_req.get("base_fingerprint"), "base_fingerprint")
    exp_model = _merge_policy_digest(policy.expected_model_fingerprint, mk_req.get("model_fingerprint"), "model_fingerprint")
    exp_tok = _merge_policy_digest(policy.expected_tokenizer_fingerprint, mk_req.get("tokenizer_fingerprint"), "tokenizer_fingerprint")
    exp_adp = _merge_policy_digest(policy.expected_adapter_fingerprint, mk_req.get("adapter_fingerprint"), "adapter_fingerprint")
    exp_pre = _norm_hex64(mk_req["prefix_token_sha256"], "mongrel_kv.prefix_token_sha256") if mk_req.get("prefix_token_sha256") is not None else None

    principal_scope = None
    if mk_req.get("principal_scope") is not None:
        ps = mk_req["principal_scope"]
        if (
            not isinstance(ps, list)
            or len(ps) != 2
            or any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in ps)
        ):
            raise DunnoMongrelKVError("mongrel_kv.principal_scope must be [u64, u64]")
        principal_scope = (int(ps[0]), int(ps[1]))

    min_pg = mk_req.get("min_policy_generation")
    if min_pg is not None and (isinstance(min_pg, bool) or not isinstance(min_pg, int) or min_pg < 0):
        raise DunnoMongrelKVError("mongrel_kv.min_policy_generation must be non-negative int")
    min_tg = mk_req.get("min_transaction_generation")
    if min_tg is not None and (isinstance(min_tg, bool) or not isinstance(min_tg, int) or min_tg < 0):
        raise DunnoMongrelKVError("mongrel_kv.min_transaction_generation must be non-negative int")

    now_ts = int(time.time()) if policy.enforce_validity_window else None

    # 7. Extract chat system prompt (or fail closed on /v1/completions)
    messages = body.get("messages")
    effective_sys_prompt: Optional[str] = None
    has_developer_role = False
    if endpoint == "/v1/chat/completions":
        if not isinstance(messages, list) or not messages:
            raise DunnoMongrelKVError("messages must be a non-empty list on /v1/chat/completions")
        has_developer_role = any(
            isinstance(m, Mapping) and str(m.get("role") or "").strip().lower() == "developer"
            for m in messages
        )
        try:
            effective_sys_prompt = mk.extract_chat_system_prompt(messages)
        except mk.MongrelKVError as exc:
            raise DunnoMongrelKVError(str(exc)) from exc

    # 8. Two-phase confined load & cryptographic/schema verification of ALL pages
    loaded_pages: List[Any] = []
    format_name: Optional[str] = None
    total_tokens = 0
    saw_local_swa = False

    for idx, entry in enumerate(entries):
        common_sec_kwargs: Dict[str, Any] = dict(
            expected_crc32=entry.get("expected_crc32"),
            expected_sha256=entry.get("expected_sha256"),
            expected_system_prompt_sha256=exp_sys,
            expected_base_fingerprint=exp_bfp,
            expected_is_oscar_rv_folded=policy.expected_is_oscar_rv_folded,
            expected_model_fingerprint=exp_model,
            expected_tokenizer_fingerprint=exp_tok,
            expected_adapter_fingerprint=exp_adp,
            expected_prefix_token_sha256=exp_pre,
            hmac_key=policy.hmac_key,
            require_manifest=policy.hmac_required,
            require_checksum=policy.hmac_required,
            expected_principal_scope=principal_scope,
            min_policy_generation=min_pg,
            min_transaction_generation=min_tg,
            current_unix_ts=now_ts,
        )
        try:
            if "page_path" in entry and entry["page_path"] is not None:
                load_kwargs = dict(common_sec_kwargs)
                if entry.get("manifest_path") is not None:
                    load_kwargs["manifest_path"] = entry["manifest_path"]
                lp = _load_confined_page_from_dirs(
                    mk,
                    entry["page_path"],
                    policy.allowed_dirs,
                    load_kwargs,
                    verification_cache=verification_cache,
                    policy=policy,
                    tenant_id=tenant_id,
                )
            elif "page_handle" in entry and entry["page_handle"] is not None:
                if page_cache is None:
                    raise DunnoMongrelKVError("MongrelKV page cache is not enabled on this server")
                handle_str = str(entry["page_handle"])
                cached_entry = page_cache.get_entry(tenant_id, handle_str)
                if cached_entry.is_validated:
                    meta = cached_entry.metadata
                    blob_sha = cached_entry.sha256
                    blob_crc = cached_entry.crc32
                    assert meta is not None and blob_sha is not None and blob_crc is not None
                else:
                    cached_raw = cached_entry.raw_bytes
                    meta = validate_mongrelkv_page_fast(cached_raw, mk=mk)
                    blob_sha, blob_crc = _compute_page_digests(cached_raw)
                    page_cache.set_validated_if_same(
                        tenant_id,
                        handle_str,
                        cached_raw,
                        metadata=meta,
                        sha256=blob_sha,
                        crc32=blob_crc,
                    )
                _verify_cached_page_security(
                    meta,
                    blob_sha,
                    blob_crc,
                    mk,
                    **common_sec_kwargs,
                )
                lp = mk.LoadedMongrelKVPage(
                    page=meta,
                    sha256=blob_sha,
                    crc32=blob_crc,
                    nbytes=cached_entry.nbytes,
                    manifest=None,
                    source_path=None,
                )
            else:
                max_inline_blob = _resolve_sdk_max_blob_bytes(mk)
                raw_blob = _decode_inline_b64(
                    entry.get("page_b64"), max_inline_blob, f"page_b64[{idx}]"
                )
                raw_sidecar: Optional[bytes] = None
                if entry.get("raw_b64") is not None:
                    raw_sidecar = _decode_inline_b64(
                        entry["raw_b64"], max_inline_blob, f"raw_b64[{idx}]"
                    )
                manifest_obj = entry.get("manifest")
                if manifest_obj is not None:
                    if not isinstance(manifest_obj, Mapping):
                        raise DunnoMongrelKVError(f"Inline manifest[{idx}] must be a JSON object")
                    # spec/SECURITY.md §3.3: unsigned client-supplied inline manifests must NEVER
                    # establish provenance; require configured server HMAC key to authenticate inline manifests!
                    if policy.hmac_key is None:
                        raise DunnoMongrelKVError(
                            "Inline client-supplied manifest requires server HMAC authentication "
                            "(--mongrel-kv-hmac-key-file); unsigned inline manifests are forbidden"
                        )
                blob_sha, blob_crc = _compute_page_digests(raw_blob)
                inline_hit: Optional[_VerifiedPageSummary] = None
                inline_key: Optional[Tuple[Any, ...]] = None
                if verification_cache is not None:
                    import json as _json

                    mf_dig = (
                        hashlib.sha256(
                            _json.dumps(manifest_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
                        ).hexdigest()
                        if manifest_obj is not None
                        else ""
                    )
                    raw_dig = hashlib.sha256(raw_sidecar).hexdigest() if raw_sidecar is not None else ""
                    inline_key = ("inline", blob_sha, blob_crc, mf_dig, raw_dig, policy.policy_digest(), False)
                    inline_hit = verification_cache.get_digest(inline_key)
                if inline_hit is not None:
                    _verify_summary_request_constraints(inline_hit, mk, **common_sec_kwargs)
                    lp = _loaded_page_from_summary(mk, inline_hit)
                else:
                    meta = validate_mongrelkv_page_fast(raw_blob, mk=mk)
                    verified_sha, verified_crc = _verify_cold_page_security(
                        mk,
                        raw_blob,
                        meta,
                        manifest=manifest_obj,
                        raw_sidecar_bytes=raw_sidecar,
                        precomputed_sha256=blob_sha,
                        precomputed_crc32=blob_crc,
                        **common_sec_kwargs,
                    )
                    inline_summary = _build_verified_page_summary(
                        meta,
                        verified_sha,
                        verified_crc,
                        len(raw_blob),
                        manifest_obj,
                        None,
                        has_hmac=common_sec_kwargs.get("hmac_key") is not None,
                    )
                    if verification_cache is not None and inline_key is not None:
                        verification_cache.put_digest(inline_key, inline_summary)
                    lp = _loaded_page_from_summary(mk, inline_summary)
        except mk.MongrelKVError as exc:
            raise DunnoMongrelKVError(str(exc)) from exc

        page_fmt = _validate_arch_format_match(mk, lp.page, arch, policy)
        if format_name is None:
            format_name = page_fmt
        elif format_name != page_fmt:
            raise DunnoMongrelKVError(
                f"Mixed MongrelKV page formats ({format_name} vs {page_fmt}) in one request are forbidden"
            )

        # Format-specific invariants
        if page_fmt in ("MHSP", "CHSP"):
            if len(entries) > 1:
                raise DunnoMongrelKVError(f"{page_fmt} hybrid state requests support exactly 1 page")
            if pos_offset != 0:
                raise DunnoMongrelKVError(f"{page_fmt} hybrid state requires pos_offset == 0 (got {pos_offset})")
            if lp.captured_token_origin != 0:
                raise DunnoMongrelKVError(
                    f"{page_fmt} hybrid state requires captured_token_origin == 0 (got {lp.captured_token_origin})"
                )
            total_tokens += int(lp.page.envelope.n_pos)
        else:
            # MKKV sparse / local-SWA checks (`spec/MKKV-v2.md §6`)
            page_has_local_swa = (
                False
                if lp.page.scope == "generic_global"
                else mk.scope_has_local_layers(lp.page.scope)
            ) or any(not lv.is_global for lv in lp.page.layers)
            if page_has_local_swa:
                saw_local_swa = True
                if len(entries) > 1:
                    raise DunnoMongrelKVError(
                        "Multi-page MKKV stacking is forbidden when local SWA layers are present"
                    )
                if lp.captured_token_origin != 0:
                    raise DunnoMongrelKVError(
                        f"MKKV page with local SWA layers requires captured_token_origin == 0 "
                        f"(got {lp.captured_token_origin})"
                    )
                if pos_offset != 0:
                    raise DunnoMongrelKVError(
                        f"MKKV page with local SWA layers requires pos_offset == 0 (got {pos_offset})"
                    )
            if loaded_pages:
                p0 = loaded_pages[0].page
                if (p0.n_kv_heads, p0.scope) != (lp.page.n_kv_heads, lp.page.scope):
                    raise DunnoMongrelKVError(
                        "Multi-page MKKV stacking requires identical n_kv_heads and scope across pages"
                    )
            total_tokens += int(lp.page.n_tokens)

        loaded_pages.append(lp)

    assert format_name is not None

    if pos_offset + total_tokens > policy.max_context_tokens:
        raise DunnoMongrelKVError(
            f"Hydrated span pos_offset({pos_offset}) + tokens({total_tokens}) exceeds "
            f"context window ({policy.max_context_tokens})"
        )

    # 9. Unconditional system_prompt_sha256 binding verification
    if endpoint == "/v1/completions":
        validate_completions_mongrel_kv_request(
            loaded_pages=loaded_pages,
            expected_system_prompt_sha256=exp_sys,
        )
        eff_sys_sha = ""
    else:
        any_sys_binding = exp_sys is not None or any(lp.system_prompt_sha256 is not None for lp in loaded_pages)
        if has_developer_role and any_sys_binding:
            raise DunnoMongrelKVError(
                "Messages with role='developer' are forbidden when system_prompt_sha256 binding is active"
            )
        try:
            for lp in loaded_pages:
                mk.verify_effective_system_prompt(
                    lp,
                    effective_sys_prompt,
                    expected_system_prompt_sha256=exp_sys,
                )
            eff_sys_sha = mk.compute_system_prompt_sha256(effective_sys_prompt)
        except mk.MongrelKVError as exc:
            raise DunnoMongrelKVError(str(exc)) from exc

    # 10. Compute normative `spec/SECURITY.md §5` prefix-cache isolation salt
    page_shas = tuple(lp.sha256 for lp in loaded_pages)
    page_crcs = tuple(lp.crc32 for lp in loaded_pages)
    distinct_sys = {lp.system_prompt_sha256 for lp in loaded_pages if lp.system_prompt_sha256 is not None}
    if len(distinct_sys) > 1:
        raise DunnoMongrelKVError(
            "Multi-page MongrelKV request contains conflicting manifest system_prompt_sha256 values"
        )
    distinct_bfp = {lp.base_fingerprint for lp in loaded_pages if lp.base_fingerprint is not None}
    if len(distinct_bfp) > 1:
        raise DunnoMongrelKVError(
            "Multi-page MongrelKV request contains conflicting manifest base_fingerprint values"
        )
    salt_sys = exp_sys or (next(iter(distinct_sys)) if distinct_sys else None)
    salt_bfp = exp_bfp or (next(iter(distinct_bfp)) if distinct_bfp else None)
    try:
        cache_salt = mk.compute_prefix_cache_isolation_salt(
            tenant_id,
            page_shas,
            system_prompt_sha256=salt_sys,
            base_fingerprint=salt_bfp,
            pos_offset=pos_offset,
        )
    except mk.MongrelKVError as exc:
        raise DunnoMongrelKVError(str(exc)) from exc

    swa_skip_span: Optional[SwaSkipSpan] = None
    if format_name == "MKKV" and not saw_local_swa and total_tokens > 0:
        swa_skip_span = SwaSkipSpan(start=pos_offset, end=pos_offset + total_tokens)

    # 11. Build clean, isolated upstream request with TOCTOU-pinned digests & forced enable_thinking=False
    upstream_req = dict(body)
    upstream_req["model"] = backend_model or base_model
    upstream_req.pop("stream_options", None)
    upstream_req.pop("thinking", None)
    upstream_req.pop("reasoning", None)
    upstream_req.pop("output_config", None)
    upstream_req.pop("effort", None)
    upstream_req.pop("effort_name", None)
    upstream_req.pop("preserve_thinking", None)
    upstream_req.pop("thinking_mode", None)
    for bk in _THINKING_BUDGET_KEYS:
        upstream_req.pop(bk, None)
    upstream_req["enable_thinking"] = False
    if "none" in supported_efforts:
        upstream_req["reasoning_effort"] = "none"
    else:
        upstream_req.pop("reasoning_effort", None)

    ctk = dict(upstream_req.get("chat_template_kwargs") or {})
    ctk["enable_thinking"] = False
    ctk.pop("thinking", None)
    ctk.pop("reasoning", None)
    ctk.pop("reasoning_effort", None)
    ctk.pop("effort", None)
    ctk.pop("effort_name", None)
    ctk.pop("preserve_thinking", None)
    ctk.pop("thinking_mode", None)
    for bk in _THINKING_BUDGET_KEYS:
        ctk.pop(bk, None)
    upstream_req["chat_template_kwargs"] = ctk

    # Attach normative isolation salt and strip any conflicting extra_body copies
    upstream_req["cache_salt"] = cache_salt
    if isinstance(upstream_req.get("extra_body"), Mapping):
        clean_eb = {
            k: v
            for k, v in upstream_req["extra_body"].items()
            if k not in (
                "mongrel_kv",
                "cache_salt",
                "enable_thinking",
                "thinking",
                "reasoning",
                "reasoning_effort",
                "effort",
                "effort_name",
                "output_config",
                "preserve_thinking",
                "thinking_mode",
                "chat_template_kwargs",
            )
            and k not in _THINKING_BUDGET_KEYS
        }
        if clean_eb:
            upstream_req["extra_body"] = clean_eb
        else:
            upstream_req.pop("extra_body", None)

    # Pin verified SHA-256 and CRC32 for worker-side TOCTOU re-verification (`spec/SECURITY.md §3.5`)
    pinned_mk = dict(mk_req)
    pinned_mk["pos_offset"] = pos_offset
    pinned_mk["verified_sha256s"] = list(page_shas)
    pinned_mk["verified_crc32s"] = list(page_crcs)
    pinned_mk["arch"] = arch
    pinned_mk["format"] = format_name
    if len(page_shas) == 1:
        pinned_mk["expected_sha256"] = page_shas[0]
        pinned_mk["expected_crc32"] = page_crcs[0]
    if swa_skip_span is not None:
        pinned_mk["swa_skip_span"] = swa_skip_span.to_dict()
    upstream_req["mongrel_kv"] = pinned_mk

    return PreparedMongrelKVRequest(
        upstream_req=upstream_req,
        base_model=base_model,
        arch=arch,
        format_name=format_name,
        cache_salt=cache_salt,
        pos_offset=pos_offset,
        total_tokens=total_tokens,
        page_sha256s=page_shas,
        page_crc32s=page_crcs,
        loaded_pages=tuple(loaded_pages),
        swa_skip_span=swa_skip_span,
        effective_system_prompt_sha256=eff_sys_sha,
    )


# ---------------------------------------------------------------------------
# Two-Phase Hydration Staging, RoPE Rebasing, Empty-SWA & Rollback Safety
# (100% delegating wire dequant/decode/RoPE math to canonical `mongrelkv`)
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class StagedMkkvLayer:
    layer_id: int
    is_global: bool
    k_f32: Any  # np.ndarray [total_tokens, n_kv_heads, head_dim]
    v_f32: Any  # np.ndarray [total_tokens, n_kv_heads, head_dim]


@dataclasses.dataclass
class StagedGemma4Mkkv:
    layers: Dict[int, StagedMkkvLayer]
    total_tokens: int
    pos_offset: int
    swa_skip_span: Optional[SwaSkipSpan]
    has_swa_layers: bool
    unpopulated_swa_layers: Tuple[int, ...] = ()


def stage_mkkv_for_gemma4(
    loaded_pages: Sequence[Any],
    *,
    pos_offset: int = 0,
    total_layers: int = 24,
    global_layer_ids: Sequence[int] = (5, 11, 17, 23),
    rope_dim: int = 128,
    rope_base: float = 1_000_000.0,
    rope_type: str = "proportional",
    k_eq_v: bool = False,
    v_only: bool = False,
    has_k_norm_after_rope: bool = False,
    ext_factor: float = 0.0,
) -> StagedGemma4Mkkv:
    """Two-phase Gemma 4 sparse global-only `MKKV` v1/v2 staging + canonical FP64 RoPE rebasing.

    Enforces:
    - Fail-closed rejection of `k_eq_v` / `v_only` incompatible cache layouts.
    - Exact 100% global-layer coverage and all-or-nothing local SWA coverage.
    - Duplicate layer rejection and `lv.is_global == (layer_id in global_layer_ids)` verification.
    - Canonical `dequantize_mkkv_tensor` + `rebase_partial_rope_keys` when `pos_offset != 0`.
    """
    mk = import_canonical_mongrelkv()
    import numpy as np

    if k_eq_v or v_only:
        raise DunnoMongrelKVError(
            "Gemma 4 MKKV hydration fails closed on k_eq_v / v_only KV layouts (requires separate K and V)"
        )
    if not loaded_pages:
        raise DunnoMongrelKVError("At least one MKKV page is required")
    if isinstance(pos_offset, bool) or not isinstance(pos_offset, int) or pos_offset < 0:
        raise DunnoMongrelKVError(f"Invalid pos_offset: {pos_offset!r}")

    global_set = frozenset(int(lid) for lid in global_layer_ids)
    if not global_set or any(lid < 0 or lid >= total_layers for lid in global_set):
        raise DunnoMongrelKVError("Invalid global_layer_ids for total_layers")
    swa_set = frozenset(range(total_layers)) - global_set

    # Phase 1: validate every page's layer coverage & geometry before allocating concatenated staging buffers
    staged_per_layer_k: Dict[int, List[Any]] = {}
    staged_per_layer_v: Dict[int, List[Any]] = {}
    cursor_offset = pos_offset
    total_tokens = 0
    has_swa = False

    for pidx, lp in enumerate(loaded_pages):
        page = lp.page if hasattr(lp, "page") else lp
        if not isinstance(page, mk.MongrelKVPage):
            raise DunnoMongrelKVError(f"Page[{pidx}] is not an MKKV page")

        seen_lids = set()
        page_global_lids = set()
        page_swa_lids = set()
        for lv in page.layers:
            if lv.layer_id in seen_lids:
                raise DunnoMongrelKVError(f"Duplicate MKKV layer_id {lv.layer_id}")
            seen_lids.add(lv.layer_id)
            if lv.layer_id < 0 or lv.layer_id >= total_layers:
                raise DunnoMongrelKVError(
                    f"MKKV layer_id {lv.layer_id} out of range [0, {total_layers})"
                )
            expect_global = lv.layer_id in global_set
            if bool(lv.is_global) != expect_global:
                raise DunnoMongrelKVError(
                    f"MKKV layer {lv.layer_id} is_global={lv.is_global} contradicts model topology (expected {expect_global})"
                )
            if expect_global:
                page_global_lids.add(lv.layer_id)
            else:
                page_swa_lids.add(lv.layer_id)

        if page_global_lids != global_set:
            missing = sorted(global_set - page_global_lids)
            raise DunnoMongrelKVError(
                f"MKKV page[{pidx}] has incomplete global layer coverage (missing {missing})"
            )
        if page_swa_lids and page_swa_lids != swa_set and getattr(page, "scope", "") != "fa_plus_22":
            missing_swa = sorted(swa_set - page_swa_lids)
            raise DunnoMongrelKVError(
                f"MKKV page[{pidx}] has partial local SWA coverage (must be 0%, 100%, or fa_plus_22; missing {missing_swa[:8]})"
            )
        page_has_swa = bool(page_swa_lids)
        if pidx == 0:
            has_swa = page_has_swa
        elif page_has_swa != has_swa:
            raise DunnoMongrelKVError("Mixed global-only and full-SWA MKKV pages cannot be combined")

        p_orig = int(getattr(lp, "captured_token_origin", 0) or 0)
        delta_pos = cursor_offset - p_orig
        if page_has_swa:
            if len(loaded_pages) > 1:
                raise DunnoMongrelKVError(
                    "Multi-page MKKV stacking is forbidden when local SWA layers are present"
                )
            if p_orig != 0 or cursor_offset != 0 or delta_pos != 0:
                raise DunnoMongrelKVError(
                    f"Local SWA MKKV page requires captured_token_origin == 0, pos_offset == 0, and delta_pos == 0 "
                    f"(got p_orig={p_orig}, pos_offset={cursor_offset}, delta_pos={delta_pos})"
                )
        for lv in page.layers:
            k_f32 = lv.k.copy()
            v_f32 = lv.v.copy()
            if delta_pos != 0 and lv.is_global:
                k_f32 = mk.rebase_partial_rope_keys(
                    k_f32,
                    delta_pos=delta_pos,
                    rope_dim=min(rope_dim, lv.head_dim),
                    rope_base=rope_base,
                    rope_type=rope_type,
                    has_k_norm_after_rope=has_k_norm_after_rope,
                    ext_factor=ext_factor,
                )
            staged_per_layer_k.setdefault(lv.layer_id, []).append(k_f32)
            staged_per_layer_v.setdefault(lv.layer_id, []).append(v_f32)

        cursor_offset += int(page.n_tokens)
        total_tokens += int(page.n_tokens)

    # Phase 2: publish immutable staged layers
    layers_out: Dict[int, StagedMkkvLayer] = {}
    for lid in sorted(staged_per_layer_k.keys()):
        k_cat = np.concatenate(staged_per_layer_k[lid], axis=0)
        v_cat = np.concatenate(staged_per_layer_v[lid], axis=0)
        layers_out[lid] = StagedMkkvLayer(
            layer_id=lid,
            is_global=(lid in global_set),
            k_f32=k_cat,
            v_f32=v_cat,
        )

    unpopulated_swa = tuple(sorted(swa_set - set(layers_out.keys())))
    skip = None if not unpopulated_swa else SwaSkipSpan(start=pos_offset, end=pos_offset + total_tokens)
    return StagedGemma4Mkkv(
        layers=layers_out,
        total_tokens=total_tokens,
        pos_offset=pos_offset,
        swa_skip_span=skip,
        has_swa_layers=has_swa,
        unpopulated_swa_layers=unpopulated_swa,
    )


def swa_attention_ref_f64(
    q: Any,
    k: Any,
    v: Any,
    *,
    query_pos: int,
    window: int,
    skip_span: Optional[SwaSkipSpan] = None,
    scale: Optional[float] = None,
) -> Any:
    """Reference FP64 sliding-window attention honoring empty-SWA `skip_span` `[start, end)`.

    Positions inside `skip_span` are strictly excluded BEFORE touching `k[p]`/`v[p]`
    (matching the CUDA `SWA_SKIP` kernel contract: NaN-poisoned skipped slots never
    contaminate softmax or weighted V sums).
    """
    import numpy as np

    q64 = np.asarray(q, dtype=np.float64)
    k64 = np.asarray(k, dtype=np.float64)
    v64 = np.asarray(v, dtype=np.float64)
    hd = q64.shape[-1]
    sc = (1.0 / math.sqrt(float(hd))) if scale is None else float(scale)

    lo = max(0, query_pos - window + 1)
    hi = min(k64.shape[0] - 1, query_pos)
    valid_pos = [
        p for p in range(lo, hi + 1) if skip_span is None or not skip_span.contains(p)
    ]
    if not valid_pos:
        return np.zeros((hd,), dtype=np.float64)

    scores = np.array([float(np.dot(q64, k64[p])) * sc for p in valid_pos], dtype=np.float64)
    m = float(np.max(scores))
    exps = np.exp(scores - m)
    probs = exps / float(np.sum(exps))
    out = np.zeros((hd,), dtype=np.float64)
    for w, p in zip(probs, valid_pos):
        out += float(w) * v64[p]
    return out


@dataclasses.dataclass
class StagedQwen4Mhsp:
    n_pos: int
    n_layers: int
    has_mtp: bool
    tok_hist: Tuple[int, ...]
    qsa_kv: Dict[int, Tuple[Any, Any]]  # layer_id -> (k_f32, v_f32)
    gdn_states: Dict[int, Tuple[Any, Any]]  # layer_id -> (conv_f32, ssm_f32)
    ple_conv_f32: Any
    qsa_indexers: Dict[int, Tuple[Any, Any]] = dataclasses.field(default_factory=dict)


def stage_mhsp_for_qwen4(
    loaded_page: Any,
    *,
    expected_vocab: Optional[int] = None,
    expected_n_layers: Optional[int] = None,
) -> StagedQwen4Mhsp:
    """Two-phase Qwen 4 `MHSP` v1/v2 staging via canonical `mongrelkv` decoders."""
    mk = import_canonical_mongrelkv()
    import numpy as np

    p_orig = int(getattr(loaded_page, "captured_token_origin", 0) or 0)
    if p_orig != 0:
        raise DunnoMongrelKVError(
            f"MHSP hybrid state requires captured_token_origin == 0 (got {p_orig})"
        )
    page = loaded_page.page if hasattr(loaded_page, "page") else loaded_page
    if not isinstance(page, mk.Qwen4StatePage):
        raise DunnoMongrelKVError("Expected Qwen4StatePage (MHSP)")

    hdr = page.header
    if expected_n_layers is not None and hdr.n_layers != expected_n_layers:
        raise DunnoMongrelKVError(f"MHSP n_layers={hdr.n_layers} != expected {expected_n_layers}")
    vocab_lim = expected_vocab if expected_vocab is not None else hdr.vocab
    if vocab_lim > 0:
        for tid in page.tok_hist:
            if tid < 0 or tid >= vocab_lim:
                raise DunnoMongrelKVError(f"MHSP tok_hist entry {tid} out of bounds [0, {vocab_lim})")

    # Verify unique in-bounds layer_ids (arbitrary non-ascending wire order allowed per MHSP-v2.md)
    seen = set()
    seen_mtp = 0
    qsa_kv: Dict[int, Tuple[Any, Any]] = {}
    qsa_indexers: Dict[int, Tuple[Any, Any]] = {}
    gdn_states: Dict[int, Tuple[Any, Any]] = {}

    n_pos = page.envelope.n_pos
    kv_shape = (n_pos, hdr.n_kv_heads, hdr.head_dim)

    for layer in page.layers:
        lid = int(layer.row.layer_id)
        ltype = int(layer.row.layer_type)
        if ltype == mk.MHSP_LAYER_TYPE_MTP:
            if hdr.has_mtp == 0:
                raise DunnoMongrelKVError("MHSP contains MTP layer row while header.has_mtp == 0")
            if (layer.row.presence & mk.MHSP_PRESENCE_INDEXER) != 0:
                raise DunnoMongrelKVError("MHSP MTP layer must not carry PRESENCE_INDEXER")
            seen_mtp += 1
            if seen_mtp > 1:
                raise DunnoMongrelKVError("MHSP contains duplicate MTP layer rows")
            continue

        if lid < 0 or lid >= hdr.n_layers:
            raise DunnoMongrelKVError(f"MHSP layer_id {lid} out of range [0, {hdr.n_layers})")
        if lid in seen:
            raise DunnoMongrelKVError(f"Duplicate MHSP layer_id {lid}")
        seen.add(lid)

        if ltype == mk.MHSP_LAYER_TYPE_QSA:
            if layer.k_bytes is None or layer.v_bytes is None:
                raise DunnoMongrelKVError(f"MHSP QSA layer {lid} missing K/V tensors")
            k_f32 = mk.decode_hybrid_kv_tensor(layer.k_bytes, hdr.kv_type, kv_shape)
            v_f32 = mk.decode_hybrid_kv_tensor(layer.v_bytes, hdr.kv_type, kv_shape)
            qsa_kv[lid] = (k_f32, v_f32)
            has_idx_flag = (layer.row.presence & mk.MHSP_PRESENCE_INDEXER) != 0
            if has_idx_flag:
                if layer.row.pool_stride < 1 or layer.row.pool_stride > 64:
                    raise DunnoMongrelKVError(
                        f"MHSP QSA layer {lid} pool_stride={layer.row.pool_stride} outside [1, 64]"
                    )
            if layer.indexer is not None:
                ring = layer.indexer.ring.copy()
                pooled = layer.indexer.pooled_keys.copy()
                if not np.all(np.isfinite(ring)) or not np.all(np.isfinite(pooled)):
                    raise DunnoMongrelKVError(f"MHSP QSA layer {lid} indexer contains non-finite values")
                qsa_indexers[lid] = (ring, pooled)
            elif n_pos > 0 and (has_idx_flag or hdr.idx_hd > 0):
                raise DunnoMongrelKVError(f"MHSP QSA layer {lid} missing required indexer state")
        elif ltype == mk.MHSP_LAYER_TYPE_GDN:
            if layer.gdn is None or layer.gdn.conv_state is None or layer.gdn.state is None:
                raise DunnoMongrelKVError(f"MHSP GDN layer {lid} missing recurrent state")
            gdn_states[lid] = (layer.gdn.conv_state.copy(), layer.gdn.state.copy())
        else:
            raise DunnoMongrelKVError(f"Unsupported MHSP layer_type {ltype} at layer {lid}")

    if len(qsa_kv) != hdr.n_qsa or len(gdn_states) != hdr.n_gdn:
        raise DunnoMongrelKVError(
            f"MHSP layer counts (qsa={len(qsa_kv)}, gdn={len(gdn_states)}) != header (qsa={hdr.n_qsa}, gdn={hdr.n_gdn})"
        )

    ple_conv_f32 = (
        page.ple_conv.copy()
        if page.ple_conv is not None and page.ple_conv.size > 0
        else np.zeros((0,), dtype=np.float32)
    )

    return StagedQwen4Mhsp(
        n_pos=n_pos,
        n_layers=hdr.n_layers,
        has_mtp=bool(hdr.has_mtp),
        tok_hist=tuple(int(t) for t in page.tok_hist),
        qsa_kv=qsa_kv,
        gdn_states=gdn_states,
        ple_conv_f32=ple_conv_f32,
        qsa_indexers=qsa_indexers,
    )


@dataclasses.dataclass
class StagedNemotronChsp:
    n_pos: int
    n_mamba: int
    n_attn: int
    mamba_states: Tuple[Tuple[Any, Any], ...]  # (conv_f32, ssm_f32) per Mamba layer
    attn_kv: Tuple[Tuple[Any, Any], ...]  # (k_f32, v_f32) per Attn layer
    last_hidden_f32: Any


def stage_chsp_for_nemotron(
    loaded_page: Any,
    *,
    expected_rope_dim: Optional[int] = 0,
) -> StagedNemotronChsp:
    """Two-phase Nemotron-H / Cascade `CHSP` v1/v2 staging via canonical `mongrelkv` decoders."""
    mk = import_canonical_mongrelkv()

    p_orig = int(getattr(loaded_page, "captured_token_origin", 0) or 0)
    if p_orig != 0:
        raise DunnoMongrelKVError(
            f"CHSP hybrid state requires captured_token_origin == 0 (got {p_orig})"
        )
    page = loaded_page.page if hasattr(loaded_page, "page") else loaded_page
    if not isinstance(page, mk.CascadeStatePage):
        raise DunnoMongrelKVError("Expected CascadeStatePage (CHSP)")

    hdr = page.header
    n_pos = page.envelope.n_pos
    if n_pos <= 0:
        raise DunnoMongrelKVError(f"CHSP n_pos must be > 0 (got {n_pos})")
    if expected_rope_dim is not None and hdr.rope_dim != expected_rope_dim:
        raise DunnoMongrelKVError(
            f"CHSP rope_dim={hdr.rope_dim} != expected {expected_rope_dim}"
        )
    if len(page.mamba_layers) != hdr.n_mamba or len(page.attn_layers) != hdr.n_attn:
        raise DunnoMongrelKVError(
            f"CHSP layer counts (mamba={len(page.mamba_layers)}, attn={len(page.attn_layers)}) "
            f"!= header (mamba={hdr.n_mamba}, attn={hdr.n_attn})"
        )
    kv_shape = (n_pos, hdr.n_kv_heads, hdr.head_dim)

    mamba_states = tuple(
        (ml.conv_state.copy(), ml.ssm_state.copy())
        for ml in page.mamba_layers
    )
    attn_kv = tuple(
        (
            mk.decode_hybrid_kv_tensor(al.k_bytes, hdr.kv_type, kv_shape),
            mk.decode_hybrid_kv_tensor(al.v_bytes, hdr.kv_type, kv_shape),
        )
        for al in page.attn_layers
    )
    last_hidden = page.last_hidden.copy()
    return StagedNemotronChsp(
        n_pos=n_pos,
        n_mamba=hdr.n_mamba,
        n_attn=hdr.n_attn,
        mamba_states=mamba_states,
        attn_kv=attn_kv,
        last_hidden_f32=last_hidden,
    )


# ---------------------------------------------------------------------------
# Bounded Tenant-Scoped Page Cache + /props & /v1/mongrelkv/pages HTTP Helpers
# ---------------------------------------------------------------------------

DEFAULT_PAGE_CACHE_MAX_ENTRIES = 64
DEFAULT_PAGE_CACHE_MAX_BYTES = 512 * 1024 * 1024
_MAX_HANDLE_LEN = 128


def _normalize_cache_label(raw: Any, field: str, allow_default: bool = False) -> str:
    if raw is None:
        if allow_default:
            return ""
        raise DunnoMongrelKVError(f"{field} must be a non-empty string")
    if not isinstance(raw, str):
        raise DunnoMongrelKVError(f"{field} must be a string")
    s = raw.strip()
    if not s:
        if allow_default:
            return ""
        raise DunnoMongrelKVError(f"{field} must not be empty")
    if (
        len(s) > _MAX_HANDLE_LEN
        or "\x00" in s
        or "/" in s
        or "\\" in s
        or s in (".", "..")
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in s)
    ):
        raise DunnoMongrelKVError(f"{field} contains forbidden characters or exceeds {_MAX_HANDLE_LEN} chars")
    return s


@dataclasses.dataclass(frozen=True)
class CachedMongrelKVPage:
    """Bounded cache entry pairing raw bytes with pre-validated `(format, metadata, sha256, crc32)`."""

    raw_bytes: bytes
    format_name: Optional[str] = None
    metadata: Optional[ValidatedPageMetadata] = None
    sha256: Optional[str] = None
    crc32: Optional[int] = None
    nbytes: int = 0

    def __post_init__(self) -> None:
        if self.nbytes == 0 and self.raw_bytes:
            object.__setattr__(self, "nbytes", len(self.raw_bytes))

    @property
    def is_validated(self) -> bool:
        return (
            self.format_name is not None
            and self.metadata is not None
            and self.sha256 is not None
            and self.crc32 is not None
        )


def _make_cached_entry(
    raw_bytes: bytes,
    *,
    metadata: Optional[ValidatedPageMetadata] = None,
    sha256: Optional[str] = None,
    crc32: Optional[int] = None,
) -> CachedMongrelKVPage:
    if any(x is not None for x in (metadata, sha256, crc32)):
        if metadata is None or sha256 is None or crc32 is None:
            raise DunnoMongrelKVError(
                "Cached MongrelKV page validation fields (metadata, sha256, crc32) must all be provided together"
            )
        return CachedMongrelKVPage(
            raw_bytes=raw_bytes,
            format_name=metadata.format_name,
            metadata=metadata,
            sha256=sha256,
            crc32=int(crc32) & 0xFFFFFFFF,
            nbytes=len(raw_bytes),
        )
    return CachedMongrelKVPage(raw_bytes=raw_bytes, nbytes=len(raw_bytes))


class MongrelKVPageCache:
    """Thread-safe, bounded, tenant-scoped in-memory cache for `/v1/mongrelkv/pages`."""

    def __init__(
        self,
        max_entries: int = DEFAULT_PAGE_CACHE_MAX_ENTRIES,
        max_total_bytes: int = DEFAULT_PAGE_CACHE_MAX_BYTES,
    ) -> None:
        self._max_entries = max(1, int(max_entries))
        self._max_total_bytes = max(1, int(max_total_bytes))
        self._lock = threading.Lock()
        self._entries: "collections.OrderedDict[Tuple[str, str], CachedMongrelKVPage]" = collections.OrderedDict()
        self._explicit_keys: Set[Tuple[str, str]] = set()
        self._total_bytes = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return self._total_bytes

    def _evict_for_locked(self, nbytes: int) -> None:
        while self._entries and (
            len(self._entries) >= self._max_entries
            or self._total_bytes + nbytes > self._max_total_bytes
        ):
            oldest, removed = self._entries.popitem(last=False)
            self._explicit_keys.discard(oldest)
            self._total_bytes -= removed.nbytes

    def put(
        self,
        tenant_id: str,
        handle: str,
        raw_bytes: bytes,
        *,
        metadata: Optional[ValidatedPageMetadata] = None,
        sha256: Optional[str] = None,
        crc32: Optional[int] = None,
    ) -> None:
        tenant = _normalize_cache_label(tenant_id, "tenant_id", allow_default=True)
        clean_handle = _normalize_cache_label(handle, "page_handle", allow_default=False)
        nbytes = len(raw_bytes)
        if nbytes == 0 or nbytes > self._max_total_bytes:
            raise DunnoMongrelKVError(
                f"Page size {nbytes} outside cache budget [1, {self._max_total_bytes}]"
            )
        entry = _make_cached_entry(raw_bytes, metadata=metadata, sha256=sha256, crc32=crc32)
        key = (tenant, clean_handle)
        with self._lock:
            prev = self._entries.pop(key, None)
            if prev is not None:
                self._total_bytes -= prev.nbytes
            self._evict_for_locked(nbytes)
            self._entries[key] = entry
            self._explicit_keys.add(key)
            self._total_bytes += nbytes

    def put_auto(
        self,
        tenant_id: str,
        base_handle: str,
        raw_bytes: bytes,
        *,
        metadata: Optional[ValidatedPageMetadata] = None,
        sha256: Optional[str] = None,
        crc32: Optional[int] = None,
    ) -> str:
        """Atomically store under an auto-generated handle without overwriting or aliasing explicit handles."""
        tenant = _normalize_cache_label(tenant_id, "tenant_id", allow_default=True)
        clean_base = _normalize_cache_label(base_handle, "page_handle", allow_default=False)
        nbytes = len(raw_bytes)
        if nbytes == 0 or nbytes > self._max_total_bytes:
            raise DunnoMongrelKVError(
                f"Page size {nbytes} outside cache budget [1, {self._max_total_bytes}]"
            )
        entry = _make_cached_entry(raw_bytes, metadata=metadata, sha256=sha256, crc32=crc32)
        with self._lock:
            cand = clean_base
            suffix = 0
            while True:
                key = (tenant, cand)
                existing = self._entries.get(key)
                if existing is None:
                    break
                if key not in self._explicit_keys and (
                    (existing.sha256 is None or entry.sha256 is None or existing.sha256 == entry.sha256)
                    and existing.raw_bytes == raw_bytes
                ):
                    if not existing.is_validated and entry.is_validated:
                        self._entries[key] = entry
                    self._entries.move_to_end(key)
                    return cand
                suffix += 1
                suf_str = f"_{suffix}"
                if len(clean_base) + len(suf_str) > _MAX_HANDLE_LEN:
                    raise DunnoMongrelKVError(
                        "Unable to allocate collision-free auto page_handle within length limit"
                    )
                cand = f"{clean_base}{suf_str}"
            self._evict_for_locked(nbytes)
            key = (tenant, cand)
            self._entries[key] = entry
            self._explicit_keys.discard(key)
            self._total_bytes += nbytes
            return cand

    def get_entry(self, tenant_id: str, handle: str) -> CachedMongrelKVPage:
        tenant = _normalize_cache_label(tenant_id, "tenant_id", allow_default=True)
        clean_handle = _normalize_cache_label(handle, "page_handle", allow_default=False)
        key = (tenant, clean_handle)
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
        if entry is None:
            raise DunnoMongrelKVError(
                f"MongrelKV page_handle {clean_handle!r} not found in tenant scope"
            )
        return entry

    def set_validated_if_same(
        self,
        tenant_id: str,
        handle: str,
        raw_bytes: bytes,
        *,
        metadata: ValidatedPageMetadata,
        sha256: str,
        crc32: int,
    ) -> None:
        """Attach validated metadata/digests to an existing entry only if the exact blob is still stored."""
        tenant = _normalize_cache_label(tenant_id, "tenant_id", allow_default=True)
        clean_handle = _normalize_cache_label(handle, "page_handle", allow_default=False)
        entry = _make_cached_entry(raw_bytes, metadata=metadata, sha256=sha256, crc32=crc32)
        key = (tenant, clean_handle)
        with self._lock:
            existing = self._entries.get(key)
            if existing is not None and existing.raw_bytes is raw_bytes and not existing.is_validated:
                self._entries[key] = entry

    def get(self, tenant_id: str, handle: str) -> bytes:
        return self.get_entry(tenant_id, handle).raw_bytes

    def delete(self, tenant_id: str, handle: str) -> bool:
        tenant = _normalize_cache_label(tenant_id, "tenant_id", allow_default=True)
        clean_handle = _normalize_cache_label(handle, "page_handle", allow_default=False)
        key = (tenant, clean_handle)
        with self._lock:
            removed = self._entries.pop(key, None)
            if removed is None:
                return False
            self._explicit_keys.discard(key)
            self._total_bytes -= removed.nbytes
            return True


def build_props_payload(
    *,
    policy: Optional[MongrelKVPolicy],
    effective_model_profile: str,
    backend_model: str,
    backend_name: str,
    page_cache: Optional[MongrelKVPageCache] = None,
) -> Dict[str, Any]:
    """Build `/props` capability advertisement payload matching canonical MongrelKV contract."""
    if policy is None or not policy.enabled:
        return {
            "supports_mongrel_kv": False,
            "supports_mongrel_kv_v2": False,
            "supports_mongrel_kv_hybrid": False,
            "supports_mongrel_kv_page_cache": False,
            "supports_mongrel_kv_binary_put": False,
            "supports_mongrel_kv_kv_min_pos": False,
            "mongrel_kv_format": "none",
            "arch": "none",
            "cached_pages": 0,
        }
    try:
        arch = resolve_effective_arch(
            policy,
            effective_model_profile=effective_model_profile,
            backend_model=backend_model,
            backend_name=backend_name,
            request_model="",
        )
    except DunnoMongrelKVError:
        arch = "none"
    fmt_map = {"gemma4": "mkkv", "qwen4": "mhsp", "nemotron": "chsp"}
    fmt = fmt_map.get(arch, "none")
    active = fmt != "none"
    can_upload_cache = active and policy.allow_inline and page_cache is not None
    return {
        "supports_mongrel_kv": active,
        "supports_mongrel_kv_v2": active,
        "supports_mongrel_kv_hybrid": active and fmt in ("mhsp", "chsp"),
        "supports_mongrel_kv_page_cache": can_upload_cache,
        "supports_mongrel_kv_binary_put": can_upload_cache,
        "supports_mongrel_kv_kv_min_pos": active and fmt == "mkkv",
        "mongrel_kv_format": fmt,
        "arch": arch,
        "cached_pages": len(page_cache) if can_upload_cache else 0,
    }


def extract_single_header(headers: Mapping[str, Any], *names: str) -> Optional[str]:
    """Extract a single case-insensitive HTTP header value; fail closed on conflicting duplicates."""
    want = {n.lower() for n in names}
    values: List[str] = []
    if hasattr(headers, "get_all"):
        seen_names: Set[str] = set()
        for n in names:
            nl = n.lower()
            if nl in seen_names:
                continue
            seen_names.add(nl)
            for v in headers.get_all(n) or ():
                if v is not None:
                    values.append(str(v).strip())
    else:
        for k, v in headers.items():
            if str(k).lower() in want and v is not None:
                values.append(str(v).strip())
    if not values:
        return None
    if len(set(values)) > 1:
        raise DunnoMongrelKVError(
            f"Conflicting duplicate HTTP header values for {'/'.join(names)}"
        )
    return values[0] if values[0] else None


def _header_ci(headers: Mapping[str, Any], *names: str) -> Optional[str]:
    return extract_single_header(headers, *names)


def handle_put_page_request(
    raw_body: bytes,
    *,
    content_type: str,
    headers: Mapping[str, Any],
    policy: Optional[MongrelKVPolicy],
    page_cache: Optional[MongrelKVPageCache],
    effective_model_profile: str,
    backend_model: str,
    backend_name: str,
) -> Tuple[int, Dict[str, Any]]:
    """Validate and cache a page for `POST /v1/mongrelkv/pages` (binary octet-stream or JSON)."""
    if policy is None or not policy.enabled or page_cache is None:
        return 400, {
            "error": {
                "message": "MongrelKV is disabled on this server",
                "type": "mongrel_kv_error",
            }
        }
    if not policy.allow_inline:
        return 400, {
            "error": {
                "message": "Client MongrelKV page upload via /v1/mongrelkv/pages requires --mongrel-kv-allow-inline",
                "type": "mongrel_kv_error",
            }
        }
    mk = import_canonical_mongrelkv()
    max_blob = _resolve_sdk_max_blob_bytes(mk)
    ct = (content_type or "").split(";", 1)[0].strip().lower()
    try:
        hdr_tenant = _header_ci(headers, "x-tenant-id")
        hdr_handle = _header_ci(headers, "x-mongrelkv-handle", "x-mongrelkv-page-id")
        if ct == "application/octet-stream":
            if not raw_body or len(raw_body) > max_blob:
                raise DunnoMongrelKVError(f"Binary page size {len(raw_body)} outside [1, {max_blob}]")
            blob = raw_body
            tenant = _normalize_cache_label(hdr_tenant, "tenant_id", allow_default=True)
            req_handle = hdr_handle
        else:
            obj = mk.parse_strict_json_object(raw_body, "/v1/mongrelkv/pages body")
            allowed_keys = {
                "page_handle",
                "tenant_id",
                "mongrel_kv_v2_b64",
                "mongrelkv_v2_b64",
                "page_b64",
            }
            unk = set(obj.keys()) - allowed_keys
            if unk:
                raise DunnoMongrelKVError(f"Unknown keys in /v1/mongrelkv/pages body: {sorted(unk)}")
            b64_keys = [k for k in ("mongrel_kv_v2_b64", "mongrelkv_v2_b64", "page_b64") if obj.get(k) is not None]
            if len(b64_keys) != 1:
                raise DunnoMongrelKVError(
                    "Expected exactly one of mongrel_kv_v2_b64, mongrelkv_v2_b64, or page_b64"
                )
            blob = _decode_inline_b64(obj[b64_keys[0]], max_blob, b64_keys[0])
            body_tenant_raw = obj.get("tenant_id")
            if body_tenant_raw is not None:
                body_tenant = _normalize_cache_label(body_tenant_raw, "tenant_id", allow_default=True)
                if hdr_tenant is not None:
                    hdr_tenant_norm = _normalize_cache_label(hdr_tenant, "tenant_id", allow_default=True)
                    if body_tenant != hdr_tenant_norm:
                        raise DunnoMongrelKVError("X-Tenant-Id header conflicts with JSON tenant_id")
                tenant = body_tenant
            else:
                tenant = _normalize_cache_label(hdr_tenant, "tenant_id", allow_default=True)
            body_handle_raw = obj.get("page_handle")
            if body_handle_raw is not None:
                body_handle = _normalize_cache_label(body_handle_raw, "page_handle", allow_default=False)
                if hdr_handle is not None:
                    hdr_handle_norm = _normalize_cache_label(hdr_handle, "page_handle", allow_default=False)
                    if body_handle != hdr_handle_norm:
                        raise DunnoMongrelKVError("X-MongrelKV-Handle header conflicts with JSON page_handle")
                req_handle = body_handle
            else:
                req_handle = hdr_handle

        arch = resolve_effective_arch(
            policy,
            effective_model_profile=effective_model_profile,
            backend_model=backend_model,
            backend_name=backend_name,
            request_model="",
        )
        meta = validate_mongrelkv_page_fast(blob, mk=mk)
        fmt_name = _validate_arch_format_match(mk, meta, arch, policy)
        sha, crc = _compute_page_digests(blob)
        n_tokens = meta.n_tokens
        n_layers = meta.n_layers
        if req_handle is not None:
            handle = _normalize_cache_label(req_handle, "page_handle", allow_default=False)
            page_cache.put(tenant, handle, blob, metadata=meta, sha256=sha, crc32=crc)
        else:
            handle = page_cache.put_auto(
                tenant, f"mk_{sha[:24]}", blob, metadata=meta, sha256=sha, crc32=crc
            )
        return 200, {
            "stored": True,
            "page_handle": handle,
            "sha256": sha,
            "format": fmt_name.lower(),
            "n_tokens": n_tokens,
            "n_layers": n_layers,
            "bytes": len(blob),
        }
    except (DunnoMongrelKVError, mk.MongrelKVError) as exc:
        return 400, {"error": {"message": str(exc), "type": "mongrel_kv_error"}}


def handle_delete_page_request(
    handle: str,
    *,
    headers: Mapping[str, Any],
    policy: Optional[MongrelKVPolicy],
    page_cache: Optional[MongrelKVPageCache],
) -> Tuple[int, Dict[str, Any]]:
    """Evict a tenant-scoped cached page for `DELETE /v1/mongrelkv/pages/<handle>`."""
    if policy is None or not policy.enabled or page_cache is None:
        return 400, {
            "error": {
                "message": "MongrelKV is disabled on this server",
                "type": "mongrel_kv_error",
            }
        }
    if not policy.allow_inline:
        return 400, {
            "error": {
                "message": "Client MongrelKV page cache requires --mongrel-kv-allow-inline",
                "type": "mongrel_kv_error",
            }
        }
    try:
        hdr_tenant = _header_ci(headers, "x-tenant-id")
        tenant = _normalize_cache_label(hdr_tenant, "tenant_id", allow_default=True)
        deleted = page_cache.delete(tenant, handle)
    except DunnoMongrelKVError as exc:
        return 400, {"error": {"message": str(exc), "type": "mongrel_kv_error"}}
    if not deleted:
        return 404, {
            "error": {
                "message": f"MongrelKV page_handle {handle!r} not found",
                "type": "not_found_error",
            }
        }
    return 200, {"deleted": True, "page_handle": handle}


@dataclasses.dataclass
class SpeculativeRollbackGuard:
    """Enforces speculative / MTP rollback safety relative to hydrated KV/state boundaries."""

    hydrated_start_pos: int
    hydrated_end_pos: int
    is_hybrid_recurrent: bool
    has_mtp_state: bool = False

    def validate_rollback(self, target_pos: int) -> int:
        if isinstance(target_pos, bool) or not isinstance(target_pos, int) or target_pos < 0:
            raise DunnoMongrelKVError(f"Invalid rollback position {target_pos!r}")
        if target_pos < self.hydrated_end_pos:
            raise DunnoMongrelKVError(
                f"Speculative rollback to pos {target_pos} would cross hydrated MongrelKV "
                f"boundary [{self.hydrated_start_pos}, {self.hydrated_end_pos}) (fail closed)"
            )
        return target_pos

#!/usr/bin/env bash
# Bare-metal DUNNO 1.1.0 (Deep Unified Neural Network Optimizer — CUDA SM120 + DUNNO Proxy Minimal 210K)
# for Google Colab G4 (RTX PRO 6000 Blackwell, sm_120).
# Defaults: DUNNO Minimal (max, 210K) — Blackfrost-AI/Inkling-2-Mini-Derisked, 8 concurrent streams x 256k context,
# --reasoning-effort max, uniform T=1.0, KL-proven All-BF16 reference (`R` / `B_both`: FULL_KV_BF16=1, RING_KV_BF16=1,
# exact BF16 attention weights & exact expert activations; ATTN_FP8/ATTN_FP8_TC/PREFILL_TC/FOUROVERSIX all default OFF),
# DFlash2 + Suffix spec, START_PROXY=1, PROXY_MINIMAL_MODE=1, CONTEXT_COMPACT_TOKEN_LIMIT=210000, 0 B disk cache writes.
#
# Prerequisites:
#   Build the portable x86_64_v3 DUNNO tarball once using scripts/build_cuda.sh:
#     ./scripts/build_cuda.sh --cpu x86_64_v3 --export-tarball colab/cache/dunno-engine-sm120-1.1.0.tar.gz
#
# Usage:
#   bash dunno_colab_g4.sh setup    # restore DUNNO binary tarball, fetch + SHA-256 verify weights
#   bash dunno_colab_g4.sh start    # launch dunno + dunno-proxy + smoke/readiness gate
#   bash dunno_colab_g4.sh stop     # stop proxy + engine and free VRAM
#   bash dunno_colab_g4.sh all      # setup + start
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -z "${RELEASE_VERSION:-}" ]]; then
  RELEASE_VERSION="1.1.0"
  if [[ -f "$SCRIPT_DIR/VERSION" ]]; then
    _v="$(tr -d '[:space:]' < "$SCRIPT_DIR/VERSION")"
    [[ -n "$_v" ]] && RELEASE_VERSION="$_v"
  elif [[ -f "$SCRIPT_DIR/../VERSION" ]]; then
    _v="$(tr -d '[:space:]' < "$SCRIPT_DIR/../VERSION")"
    [[ -n "$_v" ]] && RELEASE_VERSION="$_v"
  fi
fi

# --- Checkpoint selection (defaults to Blackfrost-AI/Inkling-2-Mini-Derisked) ---
DERISKED="${DERISKED:-${RERISKED:-1}}"
WORK_ROOT="${WORK_ROOT:-/content/dunno}"
if [[ "$DERISKED" == 1 ]]; then
  HF_REPO="${HF_REPO:-Blackfrost-AI/Inkling-2-Mini-Derisked}"
  HF_REV="${HF_REV:-main}"
  SERVED_NAME="${SERVED_NAME:-Inkling-2-Mini-Derisked}"
  MODEL_DIR="${MODEL_DIR:-$WORK_ROOT/models/Inkling-2-Mini-Derisked}"
  SHARD_SHA256="${SHARD_SHA256:-b1156b5d53ddabf927a8e3f209eebc5da610d2b90ed8c14a6a945b78080bef21}"
else
  HF_REPO="${HF_REPO:-thinkingmachines/Inkling-2-Mini}"
  HF_REV="${HF_REV:-7a67ae2314b44ef05c87fd1d4d311c58aaeb18f6}"
  SERVED_NAME="${SERVED_NAME:-Inkling-2-Mini}"
  MODEL_DIR="${MODEL_DIR:-$WORK_ROOT/models/Inkling-2-Mini}"
  SHARD_SHA256="${SHARD_SHA256:-65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1}"
fi
MTP_SHA256="${MTP_SHA256:-7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2}"

DRAFTER_REPO="${DRAFTER_REPO:-incoai/Inkling-2-Mini-DFlash2}"
DRAFTER_REV="${DRAFTER_REV:-4f9088ea66c21f2b99ed657d1941c306b03e84d2}"
DRAFTER_SHA256="${DRAFTER_SHA256:-217980ab00d116693fa5946df7bbfd967caf5fac1f529afd541fbd470ddb54ee}"

# --- Workspace paths ---
SM="${SM:-120}"
DRAFTER_DIR="${DRAFTER_DIR:-$WORK_ROOT/models/Inkling-2-Mini-DFlash2}"
CACHE_DIR="${CACHE_DIR:-$WORK_ROOT/cache}"
LOG_FILE="$WORK_ROOT/server.log"
PID_FILE="$WORK_ROOT/server.pid"
PREFIX="/opt/dunno"
PRE_110=0
case "$RELEASE_VERSION" in 1.0.0|1.0.1|1.0.2) PRE_110=1 ;; esac
PREBUILT_TAR="${PREBUILT_TAR:-$WORK_ROOT/dunno-engine-sm${SM}-${RELEASE_VERSION}.tar.gz}"
DRIVE_CACHE_DIR="${DRIVE_CACHE_DIR:-}"

# --- Serving config (DUNNO Minimal max: 8 x 256k, max effort, 0 B disk cache writes) ---
INSTALL_CUDA_13_3="${INSTALL_CUDA_13_3:-1}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8888}"
ENGINE_PORT="${ENGINE_PORT:-8889}"
START_PROXY="${START_PROXY:-1}"
PROXY_PY="${PROXY_PY:-$WORK_ROOT/dunno_proxy.py}"
if [[ ! -f "$PROXY_PY" && -f "$SCRIPT_DIR/../proxy/dunno_proxy.py" ]]; then
  PROXY_PY="$SCRIPT_DIR/../proxy/dunno_proxy.py"
fi
PROXY_PID_FILE="$WORK_ROOT/proxy.pid"
PROXY_LOG_FILE="$WORK_ROOT/proxy.log"
PROXY_MINIMAL_MODE="${PROXY_MINIMAL_MODE:-1}"
CONTEXT_COMPACT_TOKEN_LIMIT="${CONTEXT_COMPACT_TOKEN_LIMIT:-210000}"
PRESUBMIT_SPEC_CRITIQUE="${PRESUBMIT_SPEC_CRITIQUE:-0}"
BG_DETACH_PENALTY="${BG_DETACH_PENALTY:-0}"
DISABLE_STUCK_QUORUM="${DISABLE_STUCK_QUORUM:-1}"
ENGINE_HAS_0079="${ENGINE_HAS_0079:-1}"
CONTEXT="${CONTEXT:-262144}"
PARALLEL="${PARALLEL:-8}"
MAX_TOKENS="${MAX_TOKENS:-65536}"
KV_DTYPE="${KV_DTYPE:-fp8}"
DRAFTS="${DRAFTS:-1}"
DRAFTER="${DRAFTER:-dflash2}"
VISION="${VISION:-1}"
VISION_MAX_IMAGES="${VISION_MAX_IMAGES:-32}"
VISION_IMAGE_TOKENS="${VISION_IMAGE_TOKENS:-16384}"
THINKING="${THINKING:-1}"
REASONING_EFFORT="${REASONING_EFFORT:-max}"
TEMPERATURE="${TEMPERATURE:-1.0}"
TOP_P="${TOP_P:-1.0}"
TOP_K="${TOP_K:-0}"

# Optional secret file (chmod 600) uploaded by controller
if [[ -z "${DUNNO_API_KEY:-}" && -f "$WORK_ROOT/secret.env" ]]; then
  # shellcheck disable=SC1091
  source "$WORK_ROOT/secret.env"
fi
if [[ -z "${DUNNO_API_KEY:-}" && -n "${TENSORFOLD_API_KEY:-}" ]]; then
  export DUNNO_API_KEY="$TENSORFOLD_API_KEY"
fi

log()  { printf '\033[1;36m[dunno-colab-g4]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[dunno-colab-g4] WARN:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31m[dunno-colab-g4] ERROR:\033[0m %s\n' "$*" >&2; exit 1; }

ensure_cuda_runtime_libs() {
  # Needed if prebuilt binary was compiled with CUDA 13.3 and restored onto a fresh Colab VM
  if [[ -d /usr/local/cuda-13.3/lib64 ]]; then
    return 0
  fi
  if [[ "$INSTALL_CUDA_13_3" == 1 ]]; then
    local ubuntu_ver="ubuntu2204"
    if grep -q 'VERSION_ID="24.04"' /etc/os-release 2>/dev/null; then
      ubuntu_ver="ubuntu2404"
    fi
    if [[ ! -f /etc/apt/sources.list.d/cuda-${ubuntu_ver}-x86_64.list ]]; then
      curl -fsSL -o /tmp/cuda-keyring.deb "https://developer.download.nvidia.com/compute/cuda/repos/${ubuntu_ver}/x86_64/cuda-keyring_1.1-1_all.deb"
      dpkg -i /tmp/cuda-keyring.deb >/dev/null
      rm -f /tmp/cuda-keyring.deb
      apt-get update -qq
    fi
    apt-get install -y -qq --no-install-recommends cuda-cudart-13-3 libcublas-13-3 >/dev/null || true
  fi
}

check_gpu() {
  command -v nvidia-smi >/dev/null || die "nvidia-smi not found — make sure Colab runtime is set to G4 GPU"
  local info
  info=$(nvidia-smi --query-gpu=name,memory.total,power.limit,driver_version --format=csv,noheader | head -1)
  log "GPU: $info"
}

# Prepend the CUDA 13.3 runtime dir (when present) to LD_LIBRARY_PATH, never adding an empty ':' entry.
export_cuda_ld_path() {
  local d="/usr/local/cuda-13.3/lib64"
  [[ -d "$d" ]] || return 0
  case ":${LD_LIBRARY_PATH:-}:" in *":$d:"*) return 0 ;; esac
  export LD_LIBRARY_PATH="${d}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
}

# Returns 0 iff root (default $PREFIX) holds exactly DUNNO $RELEASE_VERSION: binary + markers, libtfgrammar,
# version, VERSION file and all required license/notice files. Otherwise sets MISMATCH_REASON and returns 1.
installed_dunno_matches_release() {
  local root="${1:-$PREFIX}"
  local bin="$root/native/bin/dunno" doc="$root/share/doc/dunno" ver f sym
  local markers=("or the next tool call")
  [[ "$PRE_110" == 1 ]] || markers+=(DUNNO_MOE_TOP_K TF_INKLING2_DFLASH2_HOTVOCAB_32K)
  local docs=(LICENSE LICENSE-MITNC NOTICE CREDITS.md VERSION upstream-tensorfold/LICENSE upstream-tensorfold/NOTICE
    upstream-tensorfold/LICENSES/MIT.txt upstream-tensorfold/THIRD_PARTY_NOTICES.md upstream-tensorfold/credits.md)
  [[ "$PRE_110" == 1 ]] || docs+=(upstream-tensorfold/LICENSES/basalt-MIT.txt upstream-tensorfold/LICENSES/pico-MIT.txt)
  MISMATCH_REASON=""
  [[ -f "$bin" && -x "$bin" ]] || { MISMATCH_REASON="missing executable file $bin"; return 1; }
  [[ -f "$root/native/lib/libtfgrammar.so" && -s "$root/native/lib/libtfgrammar.so" ]] || \
    { MISMATCH_REASON="missing $root/native/lib/libtfgrammar.so"; return 1; }
  if ! ver="$(export_cuda_ld_path; "$bin" --version 2>&1)"; then
    MISMATCH_REASON="'$bin --version' exited non-zero: ${ver}"
    return 1
  fi
  # Exact banner from 0082: "dunno <VERSION> (based on TensorFold)" on a single line.
  [[ "$ver" == "dunno ${RELEASE_VERSION} "* && "$ver" != *$'\n'* ]] || {
    MISMATCH_REASON="'dunno --version' reports '${ver}', expected prefix 'dunno ${RELEASE_VERSION} '"
    return 1
  }
  [[ -f "$doc/VERSION" && -s "$doc/VERSION" && "$(tr -d '[:space:]' < "$doc/VERSION")" == "$RELEASE_VERSION" ]] || \
    { MISMATCH_REASON="$doc/VERSION does not equal ${RELEASE_VERSION}"; return 1; }
  for f in "${docs[@]}"; do
    [[ -f "$doc/$f" && -s "$doc/$f" ]] || { MISMATCH_REASON="missing license/notice file $doc/$f"; return 1; }
  done
  for sym in "${markers[@]}"; do
    grep -a -qF "$sym" "$bin" || { MISMATCH_REASON="$bin is missing the DUNNO ${RELEASE_VERSION} marker '${sym}' (0081/0086/0087)"; return 1; }
  done
}

REBUILD_HINT="Rebuild with: ./scripts/build_cuda.sh --cpu x86_64_v3 --export-tarball colab/cache/dunno-engine-sm${SM}-${RELEASE_VERSION}.tar.gz"

verify_dunno_binary() {
  local root="${1:-$PREFIX}"
  installed_dunno_matches_release "$root" || die "DUNNO at $root does not match release ${RELEASE_VERSION}: ${MISMATCH_REASON}. ${REBUILD_HINT}"
}

# Swap state shared with _rollback_and_die (also run from the INT/TERM trap during a restore).
SWAP_STAGE="" SWAP_BACKUP="" SWAP_MOVED=0

# Undo a restore in progress: drop the stage dir and any unverified new $PREFIX, move the previous
# install back, then die with msg plus the honest rollback outcome.
_rollback_and_die() {
  local msg="$1"
  trap - INT TERM
  [[ -z "$SWAP_STAGE" ]] || rm -rf -- "$SWAP_STAGE"
  [[ "$SWAP_MOVED" != 1 ]] || rm -rf -- "${PREFIX:?}"
  if [[ -n "$SWAP_BACKUP" && -e "$SWAP_BACKUP" ]]; then
    if [[ ! -e "$PREFIX" ]] && mv "$SWAP_BACKUP" "$PREFIX"; then
      die "${msg} (previous install restored)"
    fi
    die "${msg} (ROLLBACK FAILED: previous install remains at ${SWAP_BACKUP})"
  fi
  die "$msg"
}

build_or_restore_engine() {
  mkdir -p "$WORK_ROOT" "$CACHE_DIR/nv"

  if installed_dunno_matches_release; then
    verify_dunno_binary
    log "DUNNO ${RELEASE_VERSION} already installed at $PREFIX"
    return 0
  fi
  if [[ -e "$PREFIX" ]]; then
    log "Existing install at $PREFIX does not match release ${RELEASE_VERSION} (${MISMATCH_REASON}); replacing it from the ${RELEASE_VERSION} tarball"
  fi

  local cache_tar=""
  if [[ -n "$DRIVE_CACHE_DIR" && -d "$DRIVE_CACHE_DIR" ]]; then
    cache_tar="$DRIVE_CACHE_DIR/dunno-engine-sm${SM}-${RELEASE_VERSION}.tar.gz"
  fi

  local restore_from=""
  if [[ -s "$PREBUILT_TAR" ]]; then
    restore_from="$PREBUILT_TAR"
  elif [[ -n "$cache_tar" && -s "$cache_tar" ]]; then
    restore_from="$cache_tar"
  fi

  if [[ -z "$restore_from" ]]; then
    die "No prebuilt DUNNO tarball found at PREBUILT_TAR=$PREBUILT_TAR${cache_tar:+ or $cache_tar}. Build a portable DUNNO bundle first with:
  ./scripts/build_cuda.sh --cpu x86_64_v3 --export-tarball colab/cache/dunno-engine-sm${SM}-${RELEASE_VERSION}.tar.gz
Then upload it (or pass PREBUILT_TAR=/path/to/dunno-engine-sm${SM}-${RELEASE_VERSION}.tar.gz)."
  fi

  log "Restoring prebuilt DUNNO ${RELEASE_VERSION} binary from: $restore_from"
  tar -tzf "$restore_from" >/dev/null 2>&1 || die "Corrupt or unreadable DUNNO tarball: $restore_from (existing $PREFIX left untouched)"
  ensure_cuda_runtime_libs

  # Stage beside $PREFIX, verify fully, then swap. The previous install is kept as $SWAP_BACKUP until the
  # new one is moved in, linked and re-verified; any failure or INT/TERM before that rolls back.
  local parent
  parent="$(dirname "$PREFIX")"
  mkdir -p "$parent"
  SWAP_STAGE="" SWAP_BACKUP="" SWAP_MOVED=0
  SWAP_STAGE="$(mktemp -d "$parent/.dunno-stage.XXXXXX")" || die "Cannot create a staging directory in $parent"
  trap '_rollback_and_die "Interrupted while installing DUNNO ${RELEASE_VERSION} into $PREFIX"' INT TERM
  if ! tar -xzf "$restore_from" -C "$SWAP_STAGE" --strip-components=2 2>/dev/null; then
    _rollback_and_die "Failed to extract $restore_from (existing $PREFIX left untouched)"
  fi
  if ! installed_dunno_matches_release "$SWAP_STAGE"; then
    _rollback_and_die "DUNNO tarball $restore_from does not match release ${RELEASE_VERSION}: ${MISMATCH_REASON} (existing $PREFIX left untouched). ${REBUILD_HINT}"
  fi
  if [[ -e "$PREFIX" ]]; then
    rm -rf -- "${PREFIX}.bak.$$"
    mv "$PREFIX" "${PREFIX}.bak.$$" || _rollback_and_die "Cannot move existing $PREFIX aside (left untouched)"
    SWAP_BACKUP="${PREFIX}.bak.$$"
  fi
  mv "$SWAP_STAGE" "$PREFIX" || _rollback_and_die "Failed to install staged DUNNO ${RELEASE_VERSION} into $PREFIX"
  SWAP_STAGE="" SWAP_MOVED=1
  if ! ln -sf "$PREFIX/native/bin/dunno" /usr/local/bin/dunno || ! ln -sf /usr/local/bin/dunno /usr/local/bin/tensorfold-native; then
    _rollback_and_die "Failed to link /usr/local/bin/dunno to $PREFIX"
  fi
  if ! installed_dunno_matches_release "$PREFIX"; then
    _rollback_and_die "Installed DUNNO at $PREFIX failed post-swap verification: ${MISMATCH_REASON}"
  fi
  trap - INT TERM
  [[ -z "$SWAP_BACKUP" ]] || rm -rf -- "$SWAP_BACKUP"
  SWAP_BACKUP="" SWAP_MOVED=0

  export_cuda_ld_path
  log "Restored DUNNO (release $RELEASE_VERSION): $(dunno --version)"
}

fetch_and_verify_weights() {
  mkdir -p "$MODEL_DIR" "$DRAFTER_DIR"

  python3 -m pip install -q -U huggingface_hub hf_transfer
  export HF_HUB_ENABLE_HF_TRANSFER=1

  log "Fetching ${HF_REPO}@${HF_REV} (~19.5 GB) into $MODEL_DIR..."
  python3 - "$HF_REPO" "$HF_REV" "$MODEL_DIR" <<'PY'
import os, sys
from huggingface_hub import snapshot_download

repo_id, revision, local_dir = sys.argv[1], sys.argv[2], sys.argv[3]
snapshot_download(
    repo_id=repo_id,
    revision=revision,
    local_dir=local_dir,
    token=os.environ.get("HF_TOKEN") or None,
    ignore_patterns=["deployment-kit/*", "directions.npz", "*.md.bak"],
)
PY

  if [[ "$DRAFTS" == 1 && "$DRAFTER" == dflash2 ]]; then
    log "Fetching DFlash2 drafter ${DRAFTER_REPO}@${DRAFTER_REV:0:12} (~1 GB) into $DRAFTER_DIR..."
    python3 - "$DRAFTER_REPO" "$DRAFTER_REV" "$DRAFTER_DIR" <<'PY'
import os, sys
from huggingface_hub import snapshot_download

repo_id, revision, local_dir = sys.argv[1], sys.argv[2], sys.argv[3]
snapshot_download(
    repo_id=repo_id,
    revision=revision,
    local_dir=local_dir,
    token=os.environ.get("HF_TOKEN") or None,
    allow_patterns=["config.json", "README.md", "model.safetensors"],
)
PY
  fi

  python3 - "$MODEL_DIR" <<'PY'
import json, os, sys
d = sys.argv[1]
with open(os.path.join(d, "config.json"), encoding="utf-8") as fh:
    cfg = json.load(fh)
assert cfg.get("model_type") == "inkling2_loop", f"unexpected model_type: {cfg.get('model_type')}"
q = cfg.get("quantization_config") or {}
assert str(q.get("quant_method", "")).lower() == "modelopt", f"unexpected quant_method: {q.get('quant_method')}"
assert cfg.get("mtp_config"), "missing mtp_config"
print("Checkpoint config OK:", cfg["model_type"], q.get("quant_algo"))
PY

  local stamp_file="$WORK_ROOT/weights-${SERVED_NAME}.verified"
  local stamp
  stamp=$(stat -c '%s %Y' "$MODEL_DIR/model-00001-of-00001.safetensors" "$MODEL_DIR/mtp.safetensors" 2>/dev/null | tr '\n' ' ')
  if [[ -f "$stamp_file" && "$(cat "$stamp_file")" == "$stamp" ]]; then
    log "Weight SHA-256 already verified for current files."
    return 0
  fi

  log "Verifying SHA-256 checksums for $SERVED_NAME..."
  local got
  got=$(sha256sum "$MODEL_DIR/model-00001-of-00001.safetensors" | awk '{print $1}')
  [[ "$got" == "$SHARD_SHA256" ]] || die "Target shard SHA-256 mismatch! got=$got expected=$SHARD_SHA256"
  got=$(sha256sum "$MODEL_DIR/mtp.safetensors" | awk '{print $1}')
  [[ "$got" == "$MTP_SHA256" ]] || die "MTP shard SHA-256 mismatch! got=$got expected=$MTP_SHA256"
  if [[ "$DRAFTS" == 1 && "$DRAFTER" == dflash2 ]]; then
    got=$(sha256sum "$DRAFTER_DIR/model.safetensors" | awk '{print $1}')
    [[ "$got" == "$DRAFTER_SHA256" ]] || die "DFlash2 SHA-256 mismatch! got=$got expected=$DRAFTER_SHA256"
  fi
  printf '%s' "$stamp" > "$stamp_file"
  log "All weight SHA-256 checksums verified OK (target ${SHARD_SHA256:0:12}, MTP ${MTP_SHA256:0:12})."
}

stop_server() {
  if [[ -f "$PROXY_PID_FILE" ]]; then
    local ppid
    ppid=$(cat "$PROXY_PID_FILE")
    if kill -0 "$ppid" 2>/dev/null; then
      log "Stopping dunno-proxy (PID $ppid)..."
      kill "$ppid" || true
      sleep 1
      kill -9 "$ppid" 2>/dev/null || true
    fi
    rm -f "$PROXY_PID_FILE"
  fi
  if [[ -f "$PID_FILE" ]]; then
    local pid
    pid=$(cat "$PID_FILE")
    if kill -0 "$pid" 2>/dev/null; then
      log "Stopping dunno engine (PID $pid)..."
      kill "$pid" || true
      sleep 2
      kill -9 "$pid" 2>/dev/null || true
    fi
    rm -f "$PID_FILE"
  fi
  pkill -f "dunno serve" 2>/dev/null || true
  pkill -f "tensorfold-native serve" 2>/dev/null || true
  log "Server stopped."
}

start_server() {
  stop_server
  mkdir -p "$CACHE_DIR/nv"
  verify_dunno_binary

  if [[ "$START_PROXY" == 1 && ! -f "$PROXY_PY" ]]; then
    die "START_PROXY=1 requires dunno_proxy.py (checked PROXY_PY=$PROXY_PY). Upload proxy/dunno_proxy.py or pass START_PROXY=0 for direct engine mode."
  fi

  export_cuda_ld_path

  # Verified DUNNO RTX PRO 6000 (sm_120) tuning — KL-proven All-BF16 Reference (`R` / `B_both`) defaults:
  # FULL_KV_BF16=1 + RING_KV_BF16=1 (0.000e+00 reference KL across all 48 attention visits, >55 GiB headroom),
  # exact BF16 attention weights & exact expert activations; 0069 ANSWER_TEMP unset, 0 B disk cache writes.
  # Opt-in FAST_FP8 speed flags (ATTN_FP8, ATTN_FP8_TC, PREFILL_TC) default to 0; keep FOUROVERSIX=0 (regressed speed & KL on sm_120).
  export CUDA_CACHE_PATH="$CACHE_DIR/nv"
  export DUNNO_MEMORY_RESERVE_GIB="${DUNNO_MEMORY_RESERVE_GIB:-4}"
  export DUNNO_INKLING2_SHARED_KV="${DUNNO_INKLING2_SHARED_KV:-1}"
  export DUNNO_INKLING2_KV_HOST_GIB="${DUNNO_INKLING2_KV_HOST_GIB:-0}"
  export DUNNO_INKLING2_FULL_KV_BF16="${DUNNO_INKLING2_FULL_KV_BF16:-1}"
  export DUNNO_INKLING2_RING_KV_BF16="${DUNNO_INKLING2_RING_KV_BF16:-1}"
  export DUNNO_INKLING2_ATTN_FP8="${DUNNO_INKLING2_ATTN_FP8:-0}"
  export DUNNO_INKLING2_ATTN_FP8_TC="${DUNNO_INKLING2_ATTN_FP8_TC:-0}"
  export DUNNO_INKLING2_PREFILL_TC="${DUNNO_INKLING2_PREFILL_TC:-0}"
  export DUNNO_INKLING2_PREFILL_TC_FOUROVERSIX="${DUNNO_INKLING2_PREFILL_TC_FOUROVERSIX:-0}"
  export DUNNO_INKLING2_SLIDING_V2="${DUNNO_INKLING2_SLIDING_V2:-1}"
  export DUNNO_INKLING2_CONV_V2="${DUNNO_INKLING2_CONV_V2:-1}"
  export DUNNO_INKLING2_QKV_V2="${DUNNO_INKLING2_QKV_V2:-1}"
  export DUNNO_INKLING2_COMBINE_V2="${DUNNO_INKLING2_COMBINE_V2:-1}"
  export DUNNO_INKLING2_PDL="${DUNNO_INKLING2_PDL:-1}"
  export DUNNO_INKLING2_PROMPT_ROWS="${DUNNO_INKLING2_PROMPT_ROWS:-8192}"
  export DUNNO_INKLING2_WIDE_GRAPH_CAP="${DUNNO_INKLING2_WIDE_GRAPH_CAP:-48}"
  export DUNNO_INKLING2_SUFFIX_SPEC="${DUNNO_INKLING2_SUFFIX_SPEC:-1}"
  export DUNNO_INKLING2_SUFFIX_MAX_DRAFT="${DUNNO_INKLING2_SUFFIX_MAX_DRAFT:-15}"
  export DUNNO_INKLING2_ADAPTIVE_TEMPLATE_EFFORT="${DUNNO_INKLING2_ADAPTIVE_TEMPLATE_EFFORT:-max}"
  export DUNNO_INKLING2_AUTO_THINK_LANDING="${DUNNO_INKLING2_AUTO_THINK_LANDING:-1}"
  export DUNNO_INKLING2_AUTO_ANSWER_RESERVE="${DUNNO_INKLING2_AUTO_ANSWER_RESERVE:-4096}"
  export DUNNO_INKLING2_THINK_WARN_MAX="${DUNNO_INKLING2_THINK_WARN_MAX:-32768}"
  # Keep 0069 ANSWER_TEMP unset (uniform T=1.0) and NVMe/prompt-cache disk OFF (0 B disk cache writes)
  unset DUNNO_INKLING2_ANSWER_TEMP TF_INKLING2_ANSWER_TEMP || true
  unset DUNNO_INKLING2_KV_DISK_DIR TF_INKLING2_KV_DISK_DIR || true

  if [[ "$DERISKED" == 1 ]]; then
    export DUNNO_REASONING_FIELD="${DUNNO_REASONING_FIELD:-both}"
  fi
  if [[ -n "${DUNNO_API_KEY:-}" ]]; then
    export DUNNO_API_KEY
  fi

  local bind_engine_port="$PORT"
  if [[ "$START_PROXY" == 1 ]]; then
    bind_engine_port="$ENGINE_PORT"
  fi

  local args=(
    serve "$MODEL_DIR"
    --name "$SERVED_NAME"
    --host "$HOST"
    --port "$bind_engine_port"
    --context "$CONTEXT"
    --parallel "$PARALLEL"
    --max-tokens "$MAX_TOKENS"
    --temperature "$TEMPERATURE"
    --top-p "$TOP_P"
    --top-k "$TOP_K"
  )
  [[ "$THINKING" == 1 ]] && args+=(--thinking) || args+=(--no-thinking)
  [[ -z "$REASONING_EFFORT" ]] || args+=(--reasoning-effort "$REASONING_EFFORT")
  if [[ "$DRAFTS" != 1 ]]; then
    args+=(--no-drafts)
  elif [[ "$DRAFTER" == dflash2 ]]; then
    args+=(--drafter "$DRAFTER_DIR")
  else
    args+=(--drafter "$MODEL_DIR")
  fi
  if [[ "$VISION" == 1 ]]; then
    args+=(--vision --vision-max-images "$VISION_MAX_IMAGES" --vision-image-tokens "$VISION_IMAGE_TOKENS")
  fi
  [[ "$KV_DTYPE" != bf16 ]] && args+=(--kv-cache "$KV_DTYPE")

  log "Launching: dunno ${args[*]} (API key: $( [[ -n "${DUNNO_API_KEY:-}" ]] && echo enabled || echo off ))"
  nohup "$PREFIX/native/bin/dunno" "${args[@]}" > "$LOG_FILE" 2>&1 &
  echo $! > "$PID_FILE"

  local eng_url="http://127.0.0.1:${bind_engine_port}"
  local url="http://127.0.0.1:${PORT}"
  local auth_hdr=()
  [[ -n "${DUNNO_API_KEY:-}" ]] && auth_hdr=(-H "Authorization: Bearer ${DUNNO_API_KEY}")

  local start_s=$SECONDS
  log "Waiting for $eng_url/health ..."
  until curl -sf --max-time 5 ${auth_hdr[@]+"${auth_hdr[@]}"} "$eng_url/health" >/dev/null 2>&1; do
    if ! kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
      tail -n 60 "$LOG_FILE"
      die "dunno exited unexpectedly"
    fi
    (( SECONDS - start_s < 600 )) || { tail -n 60 "$LOG_FILE"; die "Timed out waiting for server"; }
    sleep 3
  done
  log "Engine ready in $((SECONDS - start_s))s at $eng_url/v1 (model: $SERVED_NAME, ${PARALLEL}x${CONTEXT}, reasoning_effort=${REASONING_EFFORT})"

  if [[ "$START_PROXY" == 1 ]]; then
    log "Launching dunno-proxy/${RELEASE_VERSION} on $url (PROXY_MINIMAL_MODE=$PROXY_MINIMAL_MODE, CONTEXT_COMPACT_TOKEN_LIMIT=$CONTEXT_COMPACT_TOKEN_LIMIT)..."
    PROXY_MINIMAL_MODE="$PROXY_MINIMAL_MODE" \
    CONTEXT_COMPACT=1 \
    CONTEXT_COMPACT_TOKEN_LIMIT="$CONTEXT_COMPACT_TOKEN_LIMIT" \
    CONTEXT_WINDOW="$CONTEXT" \
    PRESUBMIT_SPEC_CRITIQUE="$PRESUBMIT_SPEC_CRITIQUE" \
    BG_DETACH_PENALTY="$BG_DETACH_PENALTY" \
    DISABLE_STUCK_QUORUM="$DISABLE_STUCK_QUORUM" \
    ALLOW_ARBITER=0 \
    ENGINE_HAS_0079="$ENGINE_HAS_0079" \
    nohup python3 -u "$PROXY_PY" \
      --profile 6000 \
      --bind "$HOST" \
      --port "$PORT" \
      --backend "$eng_url" \
      --engine-has-0079 "$ENGINE_HAS_0079" > "$PROXY_LOG_FILE" 2>&1 &
    echo $! > "$PROXY_PID_FILE"
    until curl -sf --max-time 5 "$url/health" >/dev/null 2>&1; do
      if ! kill -0 "$(cat "$PROXY_PID_FILE")" 2>/dev/null; then
        tail -n 40 "$PROXY_LOG_FILE"
        die "dunno-proxy exited unexpectedly"
      fi
      sleep 1
    done
    log "Proxy ready at $url/v1"
  fi

  log "Running smoke test..."
  curl -sf --max-time 180 ${auth_hdr[@]+"${auth_hdr[@]}"} "$url/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"$SERVED_NAME\",\"max_tokens\":256,\"temperature\":0,\"chat_template_kwargs\":{\"reasoning_effort\":\"none\"},\"messages\":[{\"role\":\"user\",\"content\":\"Reply with OK.\"}]}" \
    | python3 -c 'import json,sys; r=json.load(sys.stdin); m=r["choices"][0]["message"]; c=(m.get("content") or m.get("reasoning") or m.get("reasoning_content") or "").strip(); assert c; print("Smoke OK:", repr(c[:60]), "tokens:", r["usage"]["completion_tokens"])'

  if [[ "$DERISKED" == 1 ]]; then
    log "Running Derisked readiness gate (verifying both reasoning and content fields at default effort=$REASONING_EFFORT)..."
    curl -sf --max-time 600 ${auth_hdr[@]+"${auth_hdr[@]}"} "$url/v1/chat/completions" \
      -H 'Content-Type: application/json' \
      -d "{\"model\":\"$SERVED_NAME\",\"max_tokens\":2048,\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":\"What is 17 + 25? Answer in one sentence.\"}]}" \
      | python3 -c 'import json,sys; m=json.load(sys.stdin)["choices"][0]["message"]; r=(m.get("reasoning") or m.get("reasoning_content") or "").strip(); c=(m.get("content") or "").strip(); assert r and c, f"missing field: reasoning={bool(r)} content={bool(c)}"; print("Derisked readiness OK:", len(r), "reasoning chars,", repr(c[:80]))'
  fi
}

case "${1:-all}" in
  setup) check_gpu; build_or_restore_engine; fetch_and_verify_weights ;;
  start) check_gpu; start_server ;;
  stop)  stop_server ;;
  all)   check_gpu; build_or_restore_engine; fetch_and_verify_weights; start_server ;;
  *)     die "Usage: $0 {setup|start|stop|all}" ;;
esac

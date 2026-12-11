#!/usr/bin/env bash
# Native Apple Silicon Metal Serving Launcher (`tensorfold-native` v6p.1-r2 + `unified_proxy_v6.4.1 --profile mac-metal`)
# Default: 4-fixed Minimal max (`PROXY_MINIMAL_MODE=1`, `CONTEXT_COMPACT_TOKEN_LIMIT=210000`, `0069` OFF, `0 B` SSD writes).
#
# Docker Desktop on macOS cannot access Apple Silicon Metal GPUs — this wrapper manages native macOS
# host processes on dedicated conflict-free localhost ports (default engine :8890, proxy :8891) with
# macOS HOST_RAM_RULES preflight admission, clean PID/trap lifecycle, and 1-model-at-a-time safety.
#
# Usage:
#   ./mac-metal/serve_metal.sh start  [profile] [--tf-bin /path/to/tensorfold-native] [--draft-mode none|mtp|drafter] [--direct-only] [--skip-preflight]
#   ./mac-metal/serve_metal.sh fg     [profile] [same options — foreground mode for launchd or interactive dev]
#   ./mac-metal/serve_metal.sh stop
#   ./mac-metal/serve_metal.sh status
#   ./mac-metal/serve_metal.sh health
#
# Built-in profiles (mac-metal/profiles/*.env):
#   inkling2-mini-derisked   (default)
#   cyber-frost-35b
#   qwen4-35b-a3b-base

set -euo pipefail

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname "$0")" && pwd -P)"
REPO_ROOT="$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd -P)"
PROFILES_DIR="$SCRIPT_DIR/profiles"
PREFLIGHT_PY="$SCRIPT_DIR/preflight_mac_mem.py"
PROXY_PY="$REPO_ROOT/proxy/unified_proxy_v6.py"
STATE_DIR="${MAC_METAL_STATE_DIR:-$HOME/.cache/inkling2-mac-metal}"
ENGINE_PID_FILE="$STATE_DIR/engine.pid"
PROXY_PID_FILE="$STATE_DIR/proxy.pid"
ACTIVE_PROFILE_FILE="$STATE_DIR/active_profile"
ENGINE_LOG="$STATE_DIR/engine.log"
PROXY_LOG="$STATE_DIR/proxy.log"

mkdir -p "$STATE_DIR"

usage() {
  awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
  exit "${1:-0}"
}

is_pid_alive() {
  local pid="$1"
  [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null
}

read_pid() {
  local f="$1"
  if [ -f "$f" ]; then
    tr -d '[:space:]' < "$f"
  fi
}

check_reserved_port() {
  local port="$1"
  case "$port" in
    8888|8896|8120|8081|8083|7077|11434|47800)
      echo "[mac-metal] ERROR: port $port is reserved on this Mac (avoids live tunnels/proxies/Ollama)." >&2
      exit 2
      ;;
  esac
}

resolve_tf_bin() {
  local explicit="${1:-}"
  if [ -n "$explicit" ]; then
    if [ ! -x "$explicit" ]; then
      echo "[mac-metal] ERROR: --tf-bin is not executable: $explicit" >&2
      exit 1
    fi
    printf '%s\n' "$explicit"
    return 0
  fi
  if [ -n "${TF_BIN:-}" ] && [ -x "$TF_BIN" ]; then
    printf '%s\n' "$TF_BIN"
    return 0
  fi
  if command -v tensorfold-native >/dev/null 2>&1; then
    command -v tensorfold-native
    return 0
  fi
  local cand
  for cand in \
    "$HOME/src/tensorfold-metal-unified/zig-out/native/bin/tensorfold-native" \
    "$HOME/src/tensorfold-metal-v6p/zig-out/native/bin/tensorfold-native" \
    "$HOME/src/tensorfold-metal-qwen4/zig-out/native/bin/tensorfold-native" \
    "$HOME/src/tensorfold-qwen4-pr/zig-out/native/bin/tensorfold-native" \
    "$HOME/src/tensorfold-inkling/zig-out/native/bin/tensorfold-native" \
    "$HOME/src/tensorfold-metal-unified/zig-out/bin/tensorfold-native" \
    "$HOME/src/tensorfold-metal-v6p/zig-out/bin/tensorfold-native" \
    "$HOME/src/tensorfold-metal-qwen4/zig-out/bin/tensorfold-native" \
    "$HOME/src/tensorfold-qwen4-pr/zig-out/bin/tensorfold-native" \
    "$HOME/src/tensorfold-inkling/zig-out/bin/tensorfold-native" \
    "$HOME/src/tensorfold-inkling/.release-1.3.7/x/tensorfold-1.3.7-macos-arm64/bin/tensorfold-native"; do
    if [ -x "$cand" ]; then
      printf '%s\n' "$cand"
      return 0
    fi
  done
  echo "[mac-metal] ERROR: tensorfold-native binary not found. Pass --tf-bin /path/to/tensorfold-native or set TF_BIN." >&2
  exit 1
}

wait_http_200() {
  local url="$1"
  local label="$2"
  local max_wait="${3:-180}"
  local pid_check="${4:-}"
  local elapsed=0
  while [ "$elapsed" -lt "$max_wait" ]; do
    if [ -n "$pid_check" ] && ! is_pid_alive "$pid_check"; then
      echo "[mac-metal] ERROR: $label exited prematurely (pid=$pid_check). Inspect logs under $STATE_DIR." >&2
      return 1
    fi
    if curl -sf --max-time 2 "$url" >/dev/null 2>&1; then
      return 0
    fi
    sleep 1
    elapsed=$((elapsed + 1))
  done
  echo "[mac-metal] ERROR: timed out waiting ${max_wait}s for $label at $url." >&2
  return 1
}

stop_pid_file() {
  local f="$1"
  local label="$2"
  local pid
  pid="$(read_pid "$f")"
  if [ -z "$pid" ]; then
    rm -f "$f"
    return 0
  fi
  if is_pid_alive "$pid"; then
    echo "[mac-metal] Stopping $label (pid=$pid)..."
    kill -TERM "$pid" 2>/dev/null || true
    local i=0
    while [ "$i" -lt 20 ] && is_pid_alive "$pid"; do
      sleep 0.5
      i=$((i + 1))
    done
    if is_pid_alive "$pid"; then
      echo "[mac-metal] Force-stopping $label (pid=$pid)..."
      kill -KILL "$pid" 2>/dev/null || true
    fi
  fi
  rm -f "$f"
}

cmd_stop() {
  stop_pid_file "$PROXY_PID_FILE" "unified_proxy_v6.4.1"
  stop_pid_file "$ENGINE_PID_FILE" "tensorfold-native"
  rm -f "$ACTIVE_PROFILE_FILE"
  echo "[mac-metal] Stopped."
}

cmd_status() {
  local ep pp ap
  ep="$(read_pid "$ENGINE_PID_FILE")"
  pp="$(read_pid "$PROXY_PID_FILE")"
  ap="$( [ -f "$ACTIVE_PROFILE_FILE" ] && cat "$ACTIVE_PROFILE_FILE" || echo "none" )"
  echo "active_profile: $ap"
  if is_pid_alive "$ep"; then
    echo "engine: RUNNING (pid=$ep, log=$ENGINE_LOG)"
  else
    echo "engine: STOPPED"
  fi
  if is_pid_alive "$pp"; then
    echo "proxy:  RUNNING (pid=$pp, log=$PROXY_LOG)"
  else
    echo "proxy:  STOPPED"
  fi
}

cmd_health() {
  if [ -f "$SCRIPT_DIR/.env" ]; then
    # shellcheck disable=SC1091
    source "$SCRIPT_DIR/.env"
  fi
  local bind="${BIND:-127.0.0.1}"
  local ep_port="${ENGINE_PORT:-8890}"
  local px_port="${PROXY_PORT:-8891}"
  local rc=0
  echo "=== Engine http://${bind}:${ep_port}/health ==="
  if curl -sf --max-time 3 "http://${bind}:${ep_port}/health"; then
    echo ""
  else
    echo "UNREACHABLE"
    rc=1
  fi
  echo "=== Proxy http://${bind}:${px_port}/health ==="
  if curl -sf --max-time 3 "http://${bind}:${px_port}/health"; then
    echo ""
  else
    echo "UNREACHABLE"
    rc=1
  fi
  return "$rc"
}

load_profile() {
  local prof="$1"
  local pfile="$PROFILES_DIR/${prof}.env"
  if [ ! -f "$pfile" ]; then
    echo "[mac-metal] ERROR: unknown profile '$prof' (expected one of: $(ls "$PROFILES_DIR"/*.env 2>/dev/null | xargs -n1 basename | sed 's/\.env$//' | tr '\n' ' '))" >&2
    exit 2
  fi
  # shellcheck disable=SC1090
  set -a
  source "$pfile"
  # Optional user-local secrets / overrides (e.g. TENSORFOLD_API_KEY, TF_BIN); never logged.
  if [ -f "$SCRIPT_DIR/.env" ]; then
    # shellcheck disable=SC1091
    source "$SCRIPT_DIR/.env"
  fi
  set +a
}

build_engine_cmd() {
  local tf_bin="$1"
  ENGINE_CMD=(
    "$tf_bin" serve "$MODEL_DIR"
    --name "$SERVED_NAME"
    --host "$BIND"
    --port "$ENGINE_PORT"
    --context "$CONTEXT"
    --parallel "$PARALLEL"
    --max-tokens "$MAX_TOKENS"
    --thinking
  )
  if [ -n "${REASONING_EFFORT:-}" ]; then
    ENGINE_CMD+=(--reasoning-effort "$REASONING_EFFORT")
  fi
  if [ -n "${KV_DTYPE:-}" ]; then
    ENGINE_CMD+=(--kv-cache "$KV_DTYPE")
  fi
  if [ -n "${PROMPT_CACHE_GIB:-}" ] && [ "${PROMPT_CACHE_GIB}" != "0" ]; then
    ENGINE_CMD+=(--prompt-cache-gib "$PROMPT_CACHE_GIB")
  fi
  # Disk prompt caching is intentionally NOT enabled by default (0 B inference SSD writes)
  if [ -n "${TEMPERATURE:-}" ]; then
    ENGINE_CMD+=(--temperature "$TEMPERATURE")
  fi
  if [ -n "${TOP_P:-}" ]; then
    ENGINE_CMD+=(--top-p "$TOP_P")
  fi
  if [ -n "${TOP_K:-}" ]; then
    ENGINE_CMD+=(--top-k "$TOP_K")
  fi
  if [ "${ENABLE_VISION:-0}" = "1" ]; then
    ENGINE_CMD+=(--vision)
  fi

  # Mutual exclusion guard: --drafter and --mtp-drafts cannot both be passed!
  case "${DRAFT_MODE:-none}" in
    drafter)
      if [ -z "${DRAFTER_DIR:-}" ] || [ ! -d "$DRAFTER_DIR" ]; then
        echo "[mac-metal] ERROR: DRAFT_MODE=drafter requires an existing DRAFTER_DIR (got: '${DRAFTER_DIR:-}')" >&2
        exit 1
      fi
      ENGINE_CMD+=(--drafter "$DRAFTER_DIR")
      ;;
    mtp)
      local mtp_n="${MTP_DRAFTS:-1}"
      if [ -z "$mtp_n" ] || [ "$mtp_n" -le 0 ]; then
        mtp_n="1"
      fi
      ENGINE_CMD+=(--mtp-drafts "$mtp_n")
      ;;
    none|"")
      ;;
    *)
      echo "[mac-metal] ERROR: invalid DRAFT_MODE '${DRAFT_MODE}' (use none|mtp|drafter)" >&2
      exit 2
      ;;
  esac
}

cmd_start_or_fg() {
  local mode="$1" # start | fg
  shift
  local profile="inkling2-mini-derisked"
  if [ "$#" -gt 0 ] && [[ "$1" != --* ]]; then
    profile="$1"
    shift
  fi

  local explicit_tf_bin=""
  local override_draft_mode=""
  local direct_only="0"
  local skip_preflight="0"

  while [ "$#" -gt 0 ]; do
    case "$1" in
      --tf-bin)
        explicit_tf_bin="${2:?Missing path after --tf-bin}"
        shift 2
        ;;
      --draft-mode)
        override_draft_mode="${2:?Missing value after --draft-mode}"
        shift 2
        ;;
      --direct-only)
        direct_only="1"
        shift
        ;;
      --skip-preflight)
        skip_preflight="1"
        shift
        ;;
      -h|--help)
        usage 0
        ;;
      *)
        echo "[mac-metal] ERROR: unknown argument: $1" >&2
        exit 2
        ;;
    esac
  done

  # Refuse to stack two Metal models concurrently
  local existing_ep
  existing_ep="$(read_pid "$ENGINE_PID_FILE")"
  if is_pid_alive "$existing_ep"; then
    echo "[mac-metal] ERROR: Metal engine already running (pid=$existing_ep). Run '$0 stop' first." >&2
    exit 1
  fi

  load_profile "$profile"
  if [ -n "$override_draft_mode" ]; then
    DRAFT_MODE="$override_draft_mode"
  fi

  BIND="${BIND:-127.0.0.1}"
  ENGINE_PORT="${ENGINE_PORT:-8890}"
  PROXY_PORT="${PROXY_PORT:-8891}"
  check_reserved_port "$ENGINE_PORT"
  if [ "$direct_only" != "1" ]; then
    check_reserved_port "$PROXY_PORT"
  fi

  if [ ! -d "$MODEL_DIR" ]; then
    echo "[mac-metal] ERROR: MODEL_DIR does not exist: $MODEL_DIR" >&2
    exit 1
  fi

  local tf_bin
  tf_bin="$(resolve_tf_bin "$explicit_tf_bin")"

  local check_ports="$ENGINE_PORT"
  if [ "$direct_only" != "1" ]; then
    check_ports="${ENGINE_PORT},${PROXY_PORT}"
  fi

  if [ "$skip_preflight" != "1" ]; then
    echo "[mac-metal] Running macOS HOST_RAM_RULES preflight..."
    python3 -B -I "$PREFLIGHT_PY" \
      --bind "$BIND" \
      --ports "$check_ports" \
      --min-avail-gib "${MIN_AVAIL_GIB:-32}" \
      --weights-gib "${WEIGHTS_GIB:-0}" \
      --kv-gib "${KV_BUDGET_GIB:-8}" \
      --memory-limit-gb "${TENSORFOLD_MEMORY_LIMIT_GB:-72}"
  fi

  build_engine_cmd "$tf_bin"

  export TENSORFOLD_MEMORY_LIMIT_GB="${TENSORFOLD_MEMORY_LIMIT_GB:-72}"
  export TF_REASONING_FIELD="${TF_REASONING_FIELD:-both}"
  export PROXY_MINIMAL_MODE="${PROXY_MINIMAL_MODE:-1}"
  export CONTEXT_COMPACT="${CONTEXT_COMPACT:-1}"
  export CONTEXT_COMPACT_TOKEN_LIMIT="${CONTEXT_COMPACT_TOKEN_LIMIT:-210000}"
  export CONTEXT_WINDOW="${CONTEXT_WINDOW:-${CONTEXT:-262144}}"
  export PRESUBMIT_SPEC_CRITIQUE="${PRESUBMIT_SPEC_CRITIQUE:-0}"
  export BG_DETACH_PENALTY="${BG_DETACH_PENALTY:-0}"
  export DISABLE_STUCK_QUORUM="${DISABLE_STUCK_QUORUM:-1}"
  # Keep 0069 ANSWER_TEMP unset by default (uniform T=1.0) and NVMe disk KV OFF (0 B SSD writes)
  if [ -z "${TF_INKLING2_ANSWER_TEMP:-}" ]; then
    unset TF_INKLING2_ANSWER_TEMP || true
  fi
  unset TF_INKLING2_KV_DISK_DIR || true
  export PYTHONUNBUFFERED="1"

  echo "[mac-metal] Starting engine ($SERVED_NAME, profile=$PROFILE_NAME, model_profile=$MODEL_PROFILE, draft=$DRAFT_MODE) on http://${BIND}:${ENGINE_PORT}"
  if [ "$mode" = "fg" ]; then
    local eng_pid=""
    local px_pid=""
    cleanup_fg() {
      echo "[mac-metal] Signal received — shutting down cleanly..."
      [ -n "$px_pid" ] && kill -TERM "$px_pid" 2>/dev/null || true
      [ -n "$eng_pid" ] && kill -TERM "$eng_pid" 2>/dev/null || true
      wait 2>/dev/null || true
      rm -f "$ENGINE_PID_FILE" "$PROXY_PID_FILE" "$ACTIVE_PROFILE_FILE"
    }
    trap cleanup_fg INT TERM EXIT

    "${ENGINE_CMD[@]}" >"$ENGINE_LOG" 2>&1 &
    eng_pid=$!
    echo "$eng_pid" >"$ENGINE_PID_FILE"
    echo "$PROFILE_NAME" >"$ACTIVE_PROFILE_FILE"
    wait_http_200 "http://${BIND}:${ENGINE_PORT}/health" "tensorfold-native" 240 "$eng_pid"

    if [ "$direct_only" != "1" ]; then
      echo "[mac-metal] Starting unified_proxy_v6.4.1 (--profile mac-metal --model-profile $MODEL_PROFILE) on http://${BIND}:${PROXY_PORT}"
      python3 -u "$PROXY_PY" \
        --profile mac-metal \
        --model-profile "$MODEL_PROFILE" \
        --bind "$BIND" \
        --port "$PROXY_PORT" \
        --backend "http://${BIND}:${ENGINE_PORT}" \
        --backend-name "$SERVED_NAME" \
        --backend-model "$SERVED_NAME" \
        --engine-has-0079 "${ENGINE_HAS_0079:-auto}" >"$PROXY_LOG" 2>&1 &
      px_pid=$!
      echo "$px_pid" >"$PROXY_PID_FILE"
      wait_http_200 "http://${BIND}:${PROXY_PORT}/health" "unified_proxy_v6.4.1" 30 "$px_pid"
    fi
    echo "[mac-metal] Ready! Engine=http://${BIND}:${ENGINE_PORT}/v1 Proxy=http://${BIND}:${PROXY_PORT}/v1 (Ctrl-C to stop)"
    wait "$eng_pid"
    return $?
  fi

  # Background daemonized start
  nohup "${ENGINE_CMD[@]}" >"$ENGINE_LOG" 2>&1 </dev/null &
  local eng_pid=$!
  echo "$eng_pid" >"$ENGINE_PID_FILE"
  echo "$PROFILE_NAME" >"$ACTIVE_PROFILE_FILE"
  if ! wait_http_200 "http://${BIND}:${ENGINE_PORT}/health" "tensorfold-native" 240 "$eng_pid"; then
    cmd_stop
    exit 1
  fi

  if [ "$direct_only" != "1" ]; then
    echo "[mac-metal] Starting unified_proxy_v6.4.1 (--profile mac-metal --model-profile $MODEL_PROFILE) on http://${BIND}:${PROXY_PORT}"
    nohup python3 -u "$PROXY_PY" \
      --profile mac-metal \
      --model-profile "$MODEL_PROFILE" \
      --bind "$BIND" \
      --port "$PROXY_PORT" \
      --backend "http://${BIND}:${ENGINE_PORT}" \
      --backend-name "$SERVED_NAME" \
      --backend-model "$SERVED_NAME" \
      --engine-has-0079 "${ENGINE_HAS_0079:-auto}" >"$PROXY_LOG" 2>&1 </dev/null &
    local px_pid=$!
    echo "$px_pid" >"$PROXY_PID_FILE"
    if ! wait_http_200 "http://${BIND}:${PROXY_PORT}/health" "unified_proxy_v6.4.1" 30 "$px_pid"; then
      cmd_stop
      exit 1
    fi
  fi

  echo "[mac-metal] Ready!"
  echo "  Engine (Direct): http://${BIND}:${ENGINE_PORT}/v1  (model: ${SERVED_NAME})"
  if [ "$direct_only" != "1" ]; then
    echo "  Proxy (v6.4.1):  http://${BIND}:${PROXY_PORT}/v1  (model: ${SERVED_NAME} | ${SERVED_NAME}-direct)"
  fi
  echo "  Logs:            $ENGINE_LOG | $PROXY_LOG"
}

CMD="${1:-}"
[ -n "$CMD" ] || usage 2
shift

case "$CMD" in
  start)  cmd_start_or_fg start "$@" ;;
  fg)     cmd_start_or_fg fg "$@" ;;
  stop)   cmd_stop ;;
  status) cmd_status ;;
  health) cmd_health ;;
  -h|--help|help) usage 0 ;;
  *)
    echo "[mac-metal] ERROR: unknown command '$CMD'" >&2
    usage 2
    ;;
esac

#!/usr/bin/env python3
"""Native macOS Unified Memory, Swap, Pressure, Disk & Port Preflight Guard for Metal Serving.

Enforces HOST_RAM_RULES before launching `tensorfold-native` + `unified_proxy_v6.py` on Apple Silicon:
  1. macOS memory pressure level must be normal (`kern.memorystatus_vm_pressure_level == 1`).
  2. Swap usage must stay below `--max-swap-gib` (default 20 GiB).
  3. Reclaimable unified memory (`vm_stat`) must satisfy `max(--min-avail-gib, weights + kv + headroom)`.
  4. Configured engine/proxy ports must NEVER collide with reserved local Mac ports
     (8888, 8896, 8120, 8081, 8083, 7077, 11434, 47800) and must be unbound on 127.0.0.1.

Zero external dependencies (Python 3 stdlib only). Never prints secrets or API keys.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

RESERVED_MAC_PORTS = frozenset({8888, 8896, 8120, 8081, 8083, 7077, 11434, 47800})


def parse_vm_stat(text: str, physical_bytes: int) -> Dict[str, Any]:
    """Compute reclaimable unified memory from macOS `vm_stat` output."""
    m_ps = re.search(r"page size of (\d+) bytes", text or "")
    pagesize = int(m_ps.group(1)) if m_ps else 16384
    pages: Dict[str, int] = {}
    for k, v in re.findall(r"^([^:\n]+):\s+(\d+)\.", text or "", re.M):
        pages[k.strip()] = int(v)

    active = pages.get("Pages active", 0)
    inactive = pages.get("Pages inactive", 0)
    speculative = pages.get("Pages speculative", 0)
    wired = pages.get("Pages wired down", 0)
    compressor = pages.get("Pages occupied by compressor", 0)
    file_backed = pages.get("File-backed pages", 0)
    purgeable = pages.get("Pages purgeable", 0)

    used_pages = active + inactive + speculative + wired + compressor - file_backed - purgeable
    used_bytes = max(0, used_pages * pagesize)
    avail_bytes = max(0, int(physical_bytes) - used_bytes)
    return {
        "pagesize": pagesize,
        "physical_gib": round(physical_bytes / (1024**3), 2),
        "used_nonreclaim_gib": round(used_bytes / (1024**3), 2),
        "reclaimable_gib": round(avail_bytes / (1024**3), 2),
        "wired_gib": round((wired * pagesize) / (1024**3), 2),
    }


def parse_swap_usage(text: str) -> float:
    """Return macOS swap used in GiB from `sysctl -n vm.swapusage`."""
    m = re.search(r"used\s*=\s*([\d.]+)\s*([KMGTP]?)", text or "", re.I)
    if not m:
        return 0.0
    val = float(m.group(1))
    unit = (m.group(2) or "M").upper()
    scale = {
        "K": 1.0 / (1024**2),
        "M": 1.0 / 1024.0,
        "G": 1.0,
        "T": 1024.0,
    }.get(unit, 1.0 / 1024.0)
    return round(val * scale, 3)


def check_port_unbound(host: str, port: int) -> bool:
    """Return True if (host, port) is currently free to bind."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((host, int(port)))
        return True
    except OSError:
        return False
    finally:
        try:
            s.close()
        except Exception:
            pass


def read_live_mac_memory() -> Tuple[Dict[str, Any], float, int]:
    """Query live macOS unified memory, swap usage, and VM pressure level."""
    physical = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
    vm_out = subprocess.check_output(["vm_stat"], text=True)
    swap_out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
    pressure_raw = subprocess.check_output(
        ["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], text=True
    ).strip()
    mem = parse_vm_stat(vm_out, physical)
    swap_gib = parse_swap_usage(swap_out)
    pressure = int(pressure_raw)
    return mem, swap_gib, pressure


def parse_ports(raw: str) -> List[int]:
    ports: List[int] = []
    for tok in (raw or "").split(","):
        tok = tok.strip()
        if not tok:
            continue
        p = int(tok)
        if not (1 <= p <= 65535):
            raise ValueError(f"Invalid TCP port: {p}")
        if p not in ports:
            ports.append(p)
    return ports


def evaluate_preflight(
    *,
    mem: Dict[str, Any],
    swap_gib: float,
    pressure: int,
    ports: Sequence[int],
    bind_host: str = "127.0.0.1",
    min_avail_gib: float = 32.0,
    weights_gib: float = 0.0,
    kv_gib: float = 8.0,
    headroom_gib: float = 12.0,
    max_swap_gib: float = 20.0,
    allow_reserved: bool = False,
    check_port_free: bool = True,
    port_free_fn=check_port_unbound,
    disk_path: str = "",
    min_disk_gib: float = 0.0,
    requested_mem_limit_gb: Optional[int] = None,
) -> Dict[str, Any]:
    """Pure admission evaluator returning structured JSON status & reasons."""
    errors: List[str] = []
    warnings: List[str] = []

    required_gib = round(max(float(min_avail_gib), float(weights_gib) + float(kv_gib) + float(headroom_gib)), 2)
    reclaimable_gib = float(mem.get("reclaimable_gib", 0.0))
    physical_gib = float(mem.get("physical_gib", 0.0))

    if pressure != 1:
        errors.append(
            f"macOS memory pressure level is {pressure} (expected 1=normal); free RAM before launching Metal server."
        )
    if swap_gib > max_swap_gib:
        errors.append(
            f"Swap used {swap_gib:.2f} GiB exceeds HOST_RAM_RULES limit {max_swap_gib:.1f} GiB."
        )
    if reclaimable_gib < required_gib:
        errors.append(
            f"Reclaimable unified RAM {reclaimable_gib:.2f} GiB < required {required_gib:.2f} GiB "
            f"(weights={weights_gib:.1f} + kv={kv_gib:.1f} + headroom={headroom_gib:.1f}, min={min_avail_gib:.1f}). "
            f"Unload idle local models (e.g. Ollama) or pause idle Docker workloads before launching."
        )
    elif reclaimable_gib < required_gib + 8.0:
        warnings.append(
            f"Tight RAM margin: reclaimable {reclaimable_gib:.2f} GiB vs required {required_gib:.2f} GiB."
        )

    reserved_hits = [p for p in ports if p in RESERVED_MAC_PORTS]
    if reserved_hits and not allow_reserved:
        errors.append(
            f"Refusing reserved Mac port(s) {reserved_hits}; reserved set is {sorted(RESERVED_MAC_PORTS)}."
        )

    busy_ports: List[int] = []
    if check_port_free:
        for p in ports:
            if not port_free_fn(bind_host, p):
                busy_ports.append(p)
        if busy_ports:
            errors.append(
                f"Port(s) {busy_ports} already in use on {bind_host}; stop existing server before stacking another model."
            )

    disk_avail_gib: Optional[float] = None
    if disk_path:
        if os.path.exists(disk_path):
            usage = shutil.disk_usage(disk_path)
            disk_avail_gib = round(usage.free / (1024**3), 2)
            if min_disk_gib > 0 and disk_avail_gib < min_disk_gib:
                errors.append(
                    f"Disk {disk_path} has {disk_avail_gib:.2f} GiB free < minimum {min_disk_gib:.1f} GiB."
                )
        else:
            errors.append(f"Disk path does not exist: {disk_path}")

    # Recommend safe TENSORFOLD_MEMORY_LIMIT_GB capped to ~70% of physical RAM (or 88 GiB on 128 GiB M5 Max)
    default_cap = min(88, max(16, int(physical_gib * 0.70))) if physical_gib > 0 else 64
    rec_limit = int(requested_mem_limit_gb) if (requested_mem_limit_gb and requested_mem_limit_gb > 0) else default_cap
    if physical_gib > 0 and rec_limit > int(physical_gib * 0.80):
        warnings.append(
            f"Requested TENSORFOLD_MEMORY_LIMIT_GB={rec_limit} exceeds 80% of {physical_gib:.0f} GiB unified RAM."
        )

    return {
        "ok": len(errors) == 0,
        "physical_gib": physical_gib,
        "used_nonreclaim_gib": mem.get("used_nonreclaim_gib", 0.0),
        "reclaimable_gib": reclaimable_gib,
        "wired_gib": mem.get("wired_gib", 0.0),
        "required_gib": required_gib,
        "swap_used_gib": swap_gib,
        "max_swap_gib": max_swap_gib,
        "pressure_level": pressure,
        "ports": list(ports),
        "reserved_ports_hit": reserved_hits,
        "busy_ports": busy_ports,
        "disk_path": disk_path or None,
        "disk_avail_gib": disk_avail_gib,
        "recommended_memory_limit_gb": rec_limit,
        "warnings": warnings,
        "errors": errors,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="macOS Apple Silicon Metal Preflight Guard (HOST_RAM_RULES + Reserved Port Protection)"
    )
    p.add_argument("--bind", default="127.0.0.1", help="Bind address to check (default: 127.0.0.1)")
    p.add_argument("--ports", default="8890,8891", help="Comma-separated engine/proxy ports (default: 8890,8891)")
    p.add_argument("--min-avail-gib", type=float, default=32.0, help="Minimum reclaimable unified RAM in GiB")
    p.add_argument("--weights-gib", type=float, default=0.0, help="Model + drafter weight footprint in GiB")
    p.add_argument("--kv-gib", type=float, default=8.0, help="Expected KV + prompt cache footprint in GiB")
    p.add_argument("--headroom-gib", type=float, default=12.0, help="macOS + Metal safety headroom in GiB")
    p.add_argument("--max-swap-gib", type=float, default=20.0, help="Maximum allowed swap used in GiB (default: 20)")
    p.add_argument("--memory-limit-gb", type=int, default=None, help="Requested TENSORFOLD_MEMORY_LIMIT_GB")
    p.add_argument("--disk-path", default="", help="Optional path to verify free disk space")
    p.add_argument("--min-disk-gib", type=float, default=0.0, help="Minimum free disk GiB at --disk-path")
    p.add_argument("--allow-reserved", action="store_true", help="Override reserved Mac port guard (not recommended)")
    p.add_argument("--no-check-port-free", action="store_true", help="Skip live bind check on ports")
    p.add_argument("--json", action="store_true", help="Print compact JSON report only")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        ports = parse_ports(args.ports)
    except ValueError as e:
        print(json.dumps({"ok": False, "errors": [str(e)]}), file=sys.stderr)
        return 2

    if sys.platform != "darwin":
        print(json.dumps({"ok": False, "errors": [f"mac-metal preflight requires macOS (got {sys.platform})"]}))
        return 1

    mem, swap_gib, pressure = read_live_mac_memory()
    report = evaluate_preflight(
        mem=mem,
        swap_gib=swap_gib,
        pressure=pressure,
        ports=ports,
        bind_host=args.bind,
        min_avail_gib=args.min_avail_gib,
        weights_gib=args.weights_gib,
        kv_gib=args.kv_gib,
        headroom_gib=args.headroom_gib,
        max_swap_gib=args.max_swap_gib,
        allow_reserved=args.allow_reserved,
        check_port_free=not args.no_check_port_free,
        disk_path=args.disk_path,
        min_disk_gib=args.min_disk_gib,
        requested_mem_limit_gb=args.memory_limit_gb,
    )
    print(json.dumps(report, indent=None if args.json else 2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

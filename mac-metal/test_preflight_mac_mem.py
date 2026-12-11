#!/usr/bin/env python3
"""Offline unit tests for mac-metal/preflight_mac_mem.py (100% stdlib, zero side effects)."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import unittest

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import preflight_mac_mem as pm  # noqa: E402

SAMPLE_VM_STAT = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                    50000.
Pages active:                                1500000.
Pages inactive:                              1500000.
Pages speculative:                             20000.
Pages wired down:                            1000000.
Pages purgeable:                               50000.
File-backed pages:                           1500000.
Pages occupied by compressor:                 500000.
"""


class TestPreflightMacMem(unittest.TestCase):
    def test_01_parse_vm_stat_and_swap_usage(self):
        phys = 128 * (1024**3)
        mem = pm.parse_vm_stat(SAMPLE_VM_STAT, phys)
        self.assertEqual(mem["pagesize"], 16384)
        self.assertAlmostEqual(mem["physical_gib"], 128.0)
        # used_pages = 1.5M + 1.5M + 20k + 1.0M + 0.5M - 1.5M - 50k = 2,970,000 pages (~45.32 GiB)
        self.assertAlmostEqual(mem["used_nonreclaim_gib"], 45.32, places=1)
        self.assertAlmostEqual(mem["reclaimable_gib"], 82.68, places=1)
        self.assertAlmostEqual(pm.parse_swap_usage("total = 3072.00M  used = 2048.00M  free = 1024.00M"), 2.0, places=2)
        self.assertAlmostEqual(pm.parse_swap_usage("total = 32.00G used = 21.50G free = 10.50G"), 21.5, places=2)

    def test_02_pass_on_healthy_headroom_and_clean_ports(self):
        mem = {"physical_gib": 128.0, "used_nonreclaim_gib": 45.0, "reclaimable_gib": 83.0, "wired_gib": 16.0}
        res = pm.evaluate_preflight(
            mem=mem,
            swap_gib=2.0,
            pressure=1,
            ports=[8890, 8891],
            min_avail_gib=58.0,
            weights_gib=44.0,
            kv_gib=8.0,
            headroom_gib=12.0,
            port_free_fn=lambda h, p: True,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["errors"], [])
        self.assertEqual(res["required_gib"], 64.0)
        self.assertEqual(res["recommended_memory_limit_gb"], 88)

    def test_03_refuses_reserved_mac_ports(self):
        mem = {"physical_gib": 128.0, "used_nonreclaim_gib": 40.0, "reclaimable_gib": 88.0, "wired_gib": 16.0}
        for bad_port in (8888, 8896, 8120, 8081, 8083, 7077, 11434, 47800):
            res = pm.evaluate_preflight(
                mem=mem,
                swap_gib=0.5,
                pressure=1,
                ports=[bad_port],
                port_free_fn=lambda h, p: True,
            )
            self.assertFalse(res["ok"], f"Reserved port {bad_port} MUST be refused")
            self.assertIn(bad_port, res["reserved_ports_hit"])

    def test_04_refuses_pressure_swap_low_ram_and_busy_port(self):
        mem = {"physical_gib": 128.0, "used_nonreclaim_gib": 100.0, "reclaimable_gib": 28.0, "wired_gib": 30.0}
        res = pm.evaluate_preflight(
            mem=mem,
            swap_gib=24.0,
            pressure=2,
            ports=[8890, 8891],
            weights_gib=44.0,
            kv_gib=8.0,
            headroom_gib=12.0,
            port_free_fn=lambda h, p: p != 8890,
        )
        self.assertFalse(res["ok"])
        self.assertEqual(len(res["errors"]), 4)
        self.assertEqual(res["busy_ports"], [8890])

    def test_05_disk_check_and_parse_ports(self):
        self.assertEqual(pm.parse_ports("8890, 8891, 8890"), [8890, 8891])
        with self.assertRaises(ValueError):
            pm.parse_ports("70000")
        mem = {"physical_gib": 128.0, "used_nonreclaim_gib": 40.0, "reclaimable_gib": 88.0, "wired_gib": 16.0}
        with tempfile.TemporaryDirectory() as td:
            res = pm.evaluate_preflight(
                mem=mem,
                swap_gib=0.0,
                pressure=1,
                ports=[8890],
                port_free_fn=lambda h, p: True,
                disk_path=td,
                min_disk_gib=0.01,
            )
            self.assertTrue(res["ok"])
            self.assertGreater(res["disk_avail_gib"], 0.01)

    def test_06_profile_env_preserves_caller_overrides_and_model_root(self):
        ink_env = os.path.join(_THIS_DIR, "profiles", "inkling2-mini-derisked.env")
        out = subprocess.check_output(
            [
                "bash",
                "-c",
                f'set -a; source "{ink_env}"; printf "%s|%s|%s|%s|%s" '
                '"$PROXY_MINIMAL_MODE" "$REASONING_EFFORT" "$MODEL_DIR" "$DRAFTER_DIR" "$CONTEXT_COMPACT_TOKEN_LIMIT"',
            ],
            env={
                "PATH": os.environ["PATH"],
                "HOME": "/tmp/fakehome",
                "PROXY_MINIMAL_MODE": "0",
                "REASONING_EFFORT": "auto",
                "MODEL_ROOT": "/custom/models",
            },
            text=True,
        )
        self.assertEqual(
            out,
            "0|auto|/custom/models/Inkling-2-Mini-Derisked|/custom/models/Inkling-2-Mini-DFlash2|210000",
        )

        # Verify 131K Qwen4 profiles default CONTEXT_COMPACT_TOKEN_LIMIT=120000, WEIGHTS_GIB=30,
        # carry no hardcoded LAN IPs or machine-specific volume paths, and use DUNNO_* env vars.
        for prof in ("cyber-frost-35b.env", "qwen4-35b-a3b-base.env"):
            pfile = os.path.join(_THIS_DIR, "profiles", prof)
            with open(pfile, "r", encoding="utf-8") as fh:
                raw = fh.read()
            self.assertIsNone(
                re.search(r"\b(?:192\.168|10\.\d+|172\.(?:1[6-9]|2\d|3[01]))\.\d+\.\d+\b", raw),
                f"Unexpected private LAN IP in {prof}",
            )
            self.assertNotIn("/Volumes/", raw, f"Unexpected machine-specific mount path in {prof}")
            self.assertIn("DUNNO_MEMORY_LIMIT_GB", raw)
            qout = subprocess.check_output(
                [
                    "bash",
                    "-c",
                    f'set -a; source "{pfile}"; printf "%s|%s|%s" "$PROXY_MINIMAL_MODE" "$CONTEXT_COMPACT_TOKEN_LIMIT" "$WEIGHTS_GIB"',
                ],
                env={"PATH": os.environ["PATH"], "HOME": "/tmp/fakehome"},
                text=True,
            )
            self.assertEqual(qout, "1|120000|30", f"Unexpected defaults in {prof}: {qout}")


if __name__ == "__main__":
    unittest.main(verbosity=2)

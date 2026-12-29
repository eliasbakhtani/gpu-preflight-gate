"""End-to-end deterministic & fail-closed engine tests across all scenarios."""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gpu_preflight_gate.engine import evaluate_snapshot
from gpu_preflight_gate.models import ExecutionMode, Verdict
from gpu_preflight_gate.parsers import load_node_snapshot
from gpu_preflight_gate.rulebook import load_rulebook


class TestPreflightEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rulebook = load_rulebook(REPO_ROOT / "rulebook.toml")
        cls.fleet = REPO_ROOT / "fixtures" / "fleet"
        cls.now = datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC)

    def _eval(self, node_dir: Path, execute: bool = False):
        snap = load_node_snapshot(
            node_dir, expected_gpu_count=self.rulebook.expected_gpu_count
        )
        return evaluate_snapshot(snap, self.rulebook, execute=execute, now_utc=self.now)

    def test_all_nine_fleet_scenarios(self) -> None:
        expected = {
            "node-01-healthy": (Verdict.PASS, "READY_FOR_WORKLOAD", False),
            "node-02-xid48-dbe": (Verdict.ACTION_RECOMMENDED, "QUARANTINE_DRAIN_AND_RMA_GPU", False),
            "node-03-pcie-downgrade": (Verdict.ACTION_RECOMMENDED, "RESEAT_AND_RETEST_PCIE_SLOT", False),
            "node-04-optical-dom-ber": (Verdict.ACTION_RECOMMENDED, "CLEAN_OR_REPLACE_OPTIC_AND_LINK_RETEST", False),
            "node-05-ipmi-psu-thermal": (Verdict.ACTION_RECOMMENDED, "ESCALATE_FACILITY_AND_POWER_CHECK", False),
            "node-06-multi-fault-conflict": (Verdict.ESCALATE_HUMAN, "ESCALATE_MULTI_FAULT_CONFLICT", False),
            # Xid 149 (NVLink NETIR_LINK_EVT) intentionally omitted from rulebook allowlist.
            "node-07-unknown-xid": (Verdict.ESCALATE_HUMAN, "ESCALATE_UNKNOWN_FAULT", False),
            "node-08-corrupt-telemetry": (Verdict.ESCALATE_HUMAN, "ESCALATE_INCOMPLETE_TELEMETRY", False),
            "node-09-transient-xid31": (Verdict.ACTION_RECOMMENDED, "RESET_GPU_AND_RECHECK", False),
        }
        for node_name, (exp_verdict, exp_action, exp_auto) in expected.items():
            with self.subTest(node=node_name):
                dec, _ = self._eval(self.fleet / node_name, execute=False)
                self.assertEqual(dec.verdict, exp_verdict)
                self.assertEqual(dec.recommended_action, exp_action)
                self.assertEqual(dec.execution_mode, ExecutionMode.DRY_RUN)
                self.assertEqual(dec.auto_dispatch_permitted, exp_auto)

    def test_execute_flag_only_permits_auto_executable_rules(self) -> None:
        dec_xid48, _ = self._eval(self.fleet / "node-02-xid48-dbe", execute=True)
        self.assertEqual(dec_xid48.execution_mode, ExecutionMode.LIVE_GATED)
        self.assertTrue(dec_xid48.auto_dispatch_permitted)
        self.assertEqual(len(dec_xid48.matched_rules), 3)

        dec_pcie, _ = self._eval(self.fleet / "node-03-pcie-downgrade", execute=True)
        self.assertEqual(dec_pcie.execution_mode, ExecutionMode.LIVE_GATED)
        self.assertFalse(dec_pcie.auto_dispatch_permitted)

        dec_conflict, _ = self._eval(self.fleet / "node-06-multi-fault-conflict", execute=True)
        self.assertEqual(dec_conflict.verdict, Verdict.ESCALATE_HUMAN)
        self.assertFalse(dec_conflict.auto_dispatch_permitted)
        self.assertGreaterEqual(len(dec_conflict.matched_rules), 3)

    def test_gpu_die_overtemp_with_normal_inlet_caught(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            nd = Path(tmp) / "node-gpu-overtemp"
            shutil.copytree(self.fleet / "node-01-healthy", nd)
            smi = (nd / "nvidia_smi.txt").read_text(encoding="utf-8")
            smi = smi.replace("0, 0000:1b:00.0, 36,", "0, 0000:1b:00.0, 91.5,")
            (nd / "nvidia_smi.txt").write_text(smi, encoding="utf-8")

            dec, _ = self._eval(nd, execute=True)
            self.assertEqual(dec.verdict, Verdict.ACTION_RECOMMENDED)
            self.assertEqual(dec.recommended_action, "QUARANTINE_GPU_THERMAL_CHECK")
            self.assertFalse(dec.auto_dispatch_permitted)

    def test_optical_module_temp_high_alarm_caught(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            nd = Path(tmp) / "node-optic-overtemp"
            shutil.copytree(self.fleet / "node-01-healthy", nd)
            opt = (nd / "ethtool_optics.txt").read_text(encoding="utf-8")
            opt = opt.replace(
                "Module temperature high alarm             : Off",
                "Module temperature high alarm             : On",
                1,
            )
            (nd / "ethtool_optics.txt").write_text(opt, encoding="utf-8")

            dec, _ = self._eval(nd, execute=False)
            self.assertEqual(dec.verdict, Verdict.ACTION_RECOMMENDED)
            self.assertEqual(dec.recommended_action, "CLEAN_OR_REPLACE_OPTIC_AND_LINK_RETEST")

    def test_unhandled_known_xid_not_masked_by_other_subsystem_match(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            nd = Path(tmp) / "node-xid13-plus-pcie"
            shutil.copytree(self.fleet / "node-03-pcie-downgrade", nd)
            dmesg = (nd / "dmesg_xid.log").read_text(encoding="utf-8")
            dmesg += "[ 420.000000] NVRM: Xid (PCI:0000:1b:00): 13, Graphics Engine Exception\n"
            (nd / "dmesg_xid.log").write_text(dmesg, encoding="utf-8")

            dec, _ = self._eval(nd, execute=True)
            self.assertEqual(dec.verdict, Verdict.ESCALATE_HUMAN)
            self.assertEqual(dec.recommended_action, "ESCALATE_UNKNOWN_FAULT")
            self.assertFalse(dec.auto_dispatch_permitted)
            self.assertTrue(any("13" in ev for ev in dec.evidence))


if __name__ == "__main__":
    unittest.main()

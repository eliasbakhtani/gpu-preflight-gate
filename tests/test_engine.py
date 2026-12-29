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
        cls.edge_cases = REPO_ROOT / "fixtures" / "edge_cases"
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

    def test_edge_case_pcie_rev_ff_fails_closed(self) -> None:
        dec, _ = self._eval(
            self.edge_cases / "node-10-pcie-revff-inaccessible", execute=True
        )
        self.assertEqual(dec.verdict, Verdict.ESCALATE_HUMAN)
        self.assertEqual(dec.recommended_action, "ESCALATE_INACCESSIBLE_PCIE_FUNCTION")
        self.assertFalse(dec.auto_dispatch_permitted)
        self.assertEqual(dec.confidence, 0.0)
        self.assertTrue(any("0000:5b:00.0" in ev and "rev ff" in ev for ev in dec.evidence))

    def test_edge_case_ib_dark_links_filters_ethernet(self) -> None:
        dec, _ = self._eval(
            self.edge_cases / "node-11-ib-dark-links-eth-filter", execute=False
        )
        self.assertEqual(dec.verdict, Verdict.ACTION_RECOMMENDED)
        self.assertEqual(
            dec.recommended_action, "RESEAT_DARK_FABRIC_LINKS_AND_SWAP_LOOPBACK"
        )
        self.assertFalse(dec.auto_dispatch_permitted)
        self.assertTrue(any("mlx5_6" in ev for ev in dec.evidence))
        self.assertTrue(any("mlx5_11" in ev for ev in dec.evidence))
        self.assertTrue(any("filtered 2 non-InfiniBand" in ev for ev in dec.evidence))

    def test_edge_case_ib_missing_enumeration(self) -> None:
        dec, _ = self._eval(
            self.edge_cases / "node-12-ib-missing-enumeration", execute=False
        )
        self.assertEqual(dec.verdict, Verdict.ACTION_RECOMMENDED)
        self.assertEqual(dec.recommended_action, "INSPECT_HCA_PCIE_AND_OSFP_PATH")
        self.assertFalse(dec.auto_dispatch_permitted)
        self.assertTrue(any("14/16" in ev for ev in dec.evidence))

    def test_nvidia_smi_no_devices_found_fires_enumeration_shortfall(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            nd = Path(tmp) / "node-zero-gpus"
            shutil.copytree(self.fleet / "node-01-healthy", nd)
            (nd / "nvidia_smi.txt").write_text("No devices were found\n", encoding="utf-8")

            dec, _ = self._eval(nd, execute=False)
            self.assertEqual(dec.verdict, Verdict.ACTION_RECOMMENDED)
            self.assertEqual(
                dec.recommended_action, "QUARANTINE_NODE_AND_INSPECT_POWER_PCIE"
            )
            self.assertTrue(any("0/8 GPUs" in ev for ev in dec.evidence))

    def test_pcie_downgrade_evidence_mentions_passive_retimer_path(self) -> None:
        dec, _ = self._eval(self.fleet / "node-03-pcie-downgrade", execute=False)
        self.assertTrue(
            any("passive retimers/expansion cables have no BDF" in ev for ev in dec.evidence)
        )

    def test_healthy_ib_fabric_bundle_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            nd = Path(tmp) / "node-healthy-ib"
            shutil.copytree(
                self.edge_cases / "node-11-ib-dark-links-eth-filter", nd
            )
            ib_txt = (nd / "ib_fabric.txt").read_text(encoding="utf-8")
            ib_txt = ib_txt.replace("State: Down\n\t\tPhysical state: Polling", "State: Active\n\t\tPhysical state: LinkUp")
            (nd / "ib_fabric.txt").write_text(ib_txt, encoding="utf-8")

            dec, _ = self._eval(nd, execute=False)
            self.assertEqual(dec.verdict, Verdict.PASS)
            self.assertEqual(dec.recommended_action, "READY_FOR_WORKLOAD")

    def test_fault_identities_and_stage_refusal_flags(self) -> None:
        dec_xid48, _ = self._eval(self.fleet / "node-02-xid48-dbe")
        self.assertIn("gpu.xid:48:0000:5b:00", dec_xid48.fault_identities)
        self.assertTrue(any(f.startswith("gpu.ecc:gpu2:") for f in dec_xid48.fault_identities))
        self.assertTrue(any(f.startswith("gpu.remap:gpu2:") for f in dec_xid48.fault_identities))
        self.assertFalse(dec_xid48.is_stage_refusal)

        dec_pcie, _ = self._eval(self.fleet / "node-03-pcie-downgrade")
        self.assertEqual(dec_pcie.fault_identities, ("pcie.downgrade:0000:3b:00.0",))
        self.assertEqual(dec_pcie.to_dict()["fault_identities"], ["pcie.downgrade:0000:3b:00.0"])

        dec_opt, _ = self._eval(self.fleet / "node-04-optical-dom-ber")
        self.assertIn("optics.rx_low:eth_fab2", dec_opt.fault_identities)
        self.assertIn("optics.ber_down:eth_fab2", dec_opt.fault_identities)

        dec_bmc, _ = self._eval(self.fleet / "node-05-ipmi-psu-thermal")
        self.assertTrue(any(f.startswith("bmc.psu:") for f in dec_bmc.fault_identities))
        self.assertTrue(any(f.startswith("bmc.thermal:") for f in dec_bmc.fault_identities))

        dec_corrupt, _ = self._eval(self.fleet / "node-08-corrupt-telemetry")
        self.assertTrue(dec_corrupt.is_stage_refusal)
        self.assertEqual(dec_corrupt.fault_identities, ())

        dec_revff, _ = self._eval(self.edge_cases / "node-10-pcie-revff-inaccessible")
        self.assertIn("pcie.rev_ff:0000:5b:00.0", dec_revff.fault_identities)
        self.assertIn("gpu.shortfall:7/8", dec_revff.fault_identities)
        self.assertFalse(dec_revff.is_stage_refusal)

        dec_ib_down, _ = self._eval(self.edge_cases / "node-11-ib-dark-links-eth-filter")
        self.assertIn("ib.down:mlx5_6:1", dec_ib_down.fault_identities)
        self.assertIn("ib.down:mlx5_11:1", dec_ib_down.fault_identities)

        dec_ib_miss, _ = self._eval(self.edge_cases / "node-12-ib-missing-enumeration")
        self.assertEqual(dec_ib_miss.fault_identities, ("ib.shortfall:14/16",))

    def test_edge_case_full_host_lspci_clean_and_downgrade(self) -> None:
        dec_clean, _ = self._eval(self.edge_cases / "node-13-full-host-lspci-clean")
        self.assertEqual(dec_clean.verdict, Verdict.PASS)
        self.assertEqual(dec_clean.recommended_action, "READY_FOR_WORKLOAD")

        dec_deg, _ = self._eval(self.edge_cases / "node-14-full-host-lspci-downgrade")
        self.assertEqual(dec_deg.verdict, Verdict.ACTION_RECOMMENDED)
        self.assertEqual(dec_deg.recommended_action, "RESEAT_AND_RETEST_PCIE_SLOT")
        self.assertEqual(dec_deg.fault_identities, ("pcie.downgrade:0000:5b:00.0",))


if __name__ == "__main__":
    unittest.main()

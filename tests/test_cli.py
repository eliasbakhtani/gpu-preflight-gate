"""End-to-end CLI integration tests."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gpu_preflight_gate.cli import (
    EXIT_ACTION_RECOMMENDED,
    EXIT_CONFIG_ERROR,
    EXIT_ESCALATE_HUMAN,
    EXIT_PASS,
    EXIT_REPLAY_FAILURE,
    main,
)


class TestCli(unittest.TestCase):
    def _run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        out = io.StringIO()
        err = io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_validate_rules_succeeds(self) -> None:
        code, out, err = self._run_cli(
            ["validate-rules", "--rules", str(REPO_ROOT / "rulebook.toml")]
        )
        self.assertEqual(code, EXIT_PASS)
        self.assertIn("OK: rulebook valid", out)
        self.assertEqual(err, "")

    def test_evaluate_healthy_returns_zero(self) -> None:
        code, out, _ = self._run_cli(
            [
                "evaluate",
                str(REPO_ROOT / "fixtures" / "fleet" / "node-01-healthy"),
                "--rules",
                str(REPO_ROOT / "rulebook.toml"),
                "--format",
                "json",
            ]
        )
        self.assertEqual(code, EXIT_PASS)
        data = json.loads(out)
        self.assertEqual(data["summary"]["PASS"], 1)

    def test_evaluate_known_fault_returns_10(self) -> None:
        code, out, _ = self._run_cli(
            [
                "evaluate",
                str(REPO_ROOT / "fixtures" / "fleet" / "node-03-pcie-downgrade"),
                "--rules",
                str(REPO_ROOT / "rulebook.toml"),
            ]
        )
        self.assertEqual(code, EXIT_ACTION_RECOMMENDED)
        self.assertIn("RESEAT_AND_RETEST_PCIE_SLOT", out)

    def test_demo_with_cooldown_and_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "demo.db")
            code, out, _ = self._run_cli(
                [
                    "demo",
                    "--rules",
                    str(REPO_ROOT / "rulebook.toml"),
                    "--db",
                    db,
                    "--show-cooldown",
                    "--format",
                    "json",
                ]
            )
            self.assertEqual(code, EXIT_ESCALATE_HUMAN)
            payload = json.loads(out)
            self.assertEqual(payload["pass_1_initial"]["summary"]["total_nodes"], 9)
            self.assertEqual(payload["pass_1_initial"]["summary"]["SUPPRESSED_BY_COOLDOWN"], 0)
            self.assertEqual(
                payload["pass_2_plus_60s_cooldown"]["summary"]["SUPPRESSED_BY_COOLDOWN"], 8
            )

            h_code, h_out, _ = self._run_cli(["history", "--db", db, "--limit", "5"])
            self.assertEqual(h_code, EXIT_PASS)
            self.assertIn("TIMESTAMP_UTC", h_out)

    def test_missing_node_dir_returns_config_error(self) -> None:
        code, _, err = self._run_cli(["evaluate", str(REPO_ROOT / "fixtures" / "does-not-exist")])
        self.assertEqual(code, EXIT_CONFIG_ERROR)
        self.assertIn("ERROR:", err)

    def test_history_missing_db_returns_config_error_without_creating_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing_db = Path(tmp) / "does_not_exist.db"
            code, _, err = self._run_cli(["history", "--db", str(missing_db)])
            self.assertEqual(code, EXIT_CONFIG_ERROR)
            self.assertIn("ERROR:", err)
            self.assertFalse(missing_db.exists())

    def test_evaluate_edge_case_bundles(self) -> None:
        edge_dir = REPO_ROOT / "fixtures" / "edge_cases"
        expected = (
            ("node-10-pcie-revff-inaccessible", EXIT_ESCALATE_HUMAN, "ESCALATE_INACCESSIBLE_PCIE_FUNCTION"),
            ("node-11-ib-dark-links-eth-filter", EXIT_ACTION_RECOMMENDED, "RESEAT_DARK_FABRIC_LINKS_AND_SWAP_LOOPBACK"),
            ("node-12-ib-missing-enumeration", EXIT_ACTION_RECOMMENDED, "INSPECT_HCA_PCIE_AND_OSFP_PATH"),
            ("node-13-full-host-lspci-clean", EXIT_PASS, "READY_FOR_WORKLOAD"),
            ("node-14-full-host-lspci-downgrade", EXIT_ACTION_RECOMMENDED, "RESEAT_AND_RETEST_PCIE_SLOT"),
        )
        for name, exp_rc, exp_action in expected:
            with self.subTest(node=name):
                code, out, err = self._run_cli(
                    [
                        "evaluate",
                        str(edge_dir / name),
                        "--rules",
                        str(REPO_ROOT / "rulebook.toml"),
                    ]
                )
                self.assertEqual(code, exp_rc)
                self.assertEqual(err, "")
                self.assertIn(exp_action, out)

    def test_cli_repeat_reseat_escalates_with_repeat_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "repeat.db")
            node = str(REPO_ROOT / "fixtures" / "fleet" / "node-03-pcie-downgrade")
            rules = str(REPO_ROOT / "rulebook.toml")

            rc1, out1, _ = self._run_cli(
                ["evaluate", node, "--rules", rules, "--db", db, "--now", "2026-12-24T18:00:00Z"]
            )
            self.assertEqual(rc1, EXIT_ACTION_RECOMMENDED)
            self.assertIn("RESEAT_AND_RETEST_PCIE_SLOT", out1)

            rc2, out2, _ = self._run_cli(
                ["evaluate", node, "--rules", rules, "--db", db, "--now", "2026-12-24T18:30:01Z"]
            )
            self.assertEqual(rc2, EXIT_ESCALATE_HUMAN)
            self.assertIn("ESCALATE_REPEAT_HARDWARE_DEBUG", out2)
            self.assertIn("REPEAT(2)", out2)

    def test_cli_replay_passes_on_bundled_manifest(self) -> None:
        manifest = str(REPO_ROOT / "fixtures" / "corpus" / "manifest.json")
        rules = str(REPO_ROOT / "rulebook.toml")

        code_tbl, out_tbl, err_tbl = self._run_cli(["replay", manifest, "--rules", rules])
        self.assertEqual(code_tbl, EXIT_PASS)
        self.assertEqual(err_tbl, "")
        self.assertIn("EXACT_MATCH: 14", out_tbl)
        self.assertIn("STATUS: PASS", out_tbl)

        code_json, out_json, _ = self._run_cli(
            ["replay", manifest, "--rules", rules, "--format", "json"]
        )
        self.assertEqual(code_json, EXIT_PASS)
        payload = json.loads(out_json)
        self.assertEqual(payload["summary"]["exact_match"], 14)
        self.assertTrue(payload["summary"]["passed"])

    def test_cli_replay_exits_1_on_missed_fault_and_2_on_missing_manifest(self) -> None:
        code_err, _, err_msg = self._run_cli(
            ["replay", str(REPO_ROOT / "fixtures" / "corpus" / "missing.json")]
        )
        self.assertEqual(code_err, EXIT_CONFIG_ERROR)
        self.assertIn("ERROR:", err_msg)

        base_text = (REPO_ROOT / "rulebook.toml").read_text(encoding="utf-8")
        mutated = base_text.replace(
            'metric = "pcie.downgraded_device_count"\nop = "gt"\nvalue = 0',
            'metric = "pcie.downgraded_device_count"\nop = "gt"\nvalue = 99',
        )
        with tempfile.TemporaryDirectory() as tmp:
            bad_rules = Path(tmp) / "bad.toml"
            bad_rules.write_text(mutated, encoding="utf-8")
            code_fail, out_fail, _ = self._run_cli(
                [
                    "replay",
                    str(REPO_ROOT / "fixtures" / "corpus" / "manifest.json"),
                    "--rules",
                    str(bad_rules),
                ]
            )
            self.assertEqual(code_fail, EXIT_REPLAY_FAILURE)
            self.assertIn("MISSED_FAULT: 2", out_fail)

    def test_cli_diff_rules_passes_and_fails_appropriately(self) -> None:
        manifest = str(REPO_ROOT / "fixtures" / "corpus" / "manifest.json")
        base_path = REPO_ROOT / "rulebook.toml"
        base_text = base_path.read_text(encoding="utf-8")

        # Identical base/candidate -> exit 0
        rc_same, out_same, _ = self._run_cli(
            [
                "diff-rules",
                manifest,
                "--base",
                str(base_path),
                "--candidate",
                str(base_path),
                "--format",
                "json",
            ]
        )
        self.assertEqual(rc_same, EXIT_PASS)
        same_data = json.loads(out_same)
        self.assertEqual(same_data["summary"]["unchanged"], 14)
        self.assertEqual(same_data["summary"]["regressed"], 0)

        with tempfile.TemporaryDirectory() as tmp:
            # Candidate that safely abstains on Xid 31 -> exit 0
            abstain_rules = Path(tmp) / "abstain.toml"
            abstain_rules.write_text(
                base_text.split('[[rules]]\nid = "gpu-xid31-transient-mmu-fault"', 1)[0],
                encoding="utf-8",
            )
            rc_abs, out_abs, _ = self._run_cli(
                [
                    "diff-rules",
                    manifest,
                    "--base",
                    str(base_path),
                    "--candidate",
                    str(abstain_rules),
                ]
            )
            self.assertEqual(rc_abs, EXIT_PASS)
            self.assertIn("newly_abstained: 1", out_abs)

            # Candidate that misses PCIe downgrades -> exit 1
            reg_rules = Path(tmp) / "regressed.toml"
            reg_rules.write_text(
                base_text.replace(
                    'metric = "pcie.downgraded_device_count"\nop = "gt"\nvalue = 0',
                    'metric = "pcie.downgraded_device_count"\nop = "gt"\nvalue = 99',
                ),
                encoding="utf-8",
            )
            rc_reg, out_reg, _ = self._run_cli(
                [
                    "diff-rules",
                    manifest,
                    "--base",
                    str(base_path),
                    "--candidate",
                    str(reg_rules),
                ]
            )
            self.assertEqual(rc_reg, EXIT_REPLAY_FAILURE)
            self.assertIn("regressed: 2", out_reg)
            self.assertIn("STATUS: FAIL", out_reg)


if __name__ == "__main__":
    unittest.main()

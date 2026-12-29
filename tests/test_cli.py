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


if __name__ == "__main__":
    unittest.main()

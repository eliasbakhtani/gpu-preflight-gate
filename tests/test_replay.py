"""Unit tests for corpus shadow-replay and rulebook regression diffing."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gpu_preflight_gate.models import Verdict
from gpu_preflight_gate.replay import (
    CorpusCase,
    CorpusManifestError,
    DiffStatus,
    ReplayClassification,
    classify_replay_outcome,
    diff_rulebooks,
    format_diff_json,
    format_diff_table,
    format_replay_json,
    format_replay_table,
    load_corpus_manifest,
    run_corpus_replay,
)
from gpu_preflight_gate.rulebook import load_rulebook


class TestCorpusReplayAndDiff(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest_path = REPO_ROOT / "fixtures" / "corpus" / "manifest.json"
        cls.base_rulebook_path = REPO_ROOT / "rulebook.toml"
        cls.base_rulebook = load_rulebook(cls.base_rulebook_path)

    def _write_temp_rulebook(self, tmp: str, name: str, content: str) -> Path:
        p = Path(tmp) / name
        p.write_text(content, encoding="utf-8")
        return p

    def test_load_corpus_manifest_valid_14_cases(self) -> None:
        manifest = load_corpus_manifest(self.manifest_path)
        self.assertEqual(manifest.schema_version, 1)
        self.assertEqual(len(manifest.cases), 14)
        for case in manifest.cases:
            self.assertTrue(case.bundle_dir.is_dir(), f"Missing bundle dir for {case.id}")

    def test_load_corpus_manifest_resolves_repo_relative_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mpath = Path(tmp) / "manifest.json"
            payload = {
                "schema_version": 1,
                "cases": [
                    {
                        "id": "repo-rel-healthy",
                        "bundle_dir": str(REPO_ROOT / "fixtures" / "fleet" / "node-01-healthy"),
                        "expected_verdict": "PASS",
                        "expected_action": "READY_FOR_WORKLOAD",
                        "safety_class": "safe_pass",
                    }
                ],
            }
            mpath.write_text(json.dumps(payload), encoding="utf-8")
            manifest = load_corpus_manifest(mpath)
            self.assertEqual(len(manifest.cases), 1)
            self.assertEqual(manifest.cases[0].bundle_dir.name, "node-01-healthy")

    def test_load_corpus_manifest_rejects_invalid_manifests(self) -> None:
        bad_payloads = {
            "bad_schema": {"schema_version": 2, "cases": []},
            "bool_schema": {"schema_version": True, "cases": []},
            "empty_cases": {"schema_version": 1, "cases": []},
            "duplicate_id": {
                "schema_version": 1,
                "cases": [
                    {
                        "id": "dup",
                        "bundle_dir": str(REPO_ROOT / "fixtures" / "fleet" / "node-01-healthy"),
                        "expected_verdict": "PASS",
                        "expected_action": "READY_FOR_WORKLOAD",
                        "safety_class": "safe_pass",
                    },
                    {
                        "id": "dup",
                        "bundle_dir": str(REPO_ROOT / "fixtures" / "fleet" / "node-01-healthy"),
                        "expected_verdict": "PASS",
                        "expected_action": "READY_FOR_WORKLOAD",
                        "safety_class": "safe_pass",
                    },
                ],
            },
            "missing_bundle": {
                "schema_version": 1,
                "cases": [
                    {
                        "id": "missing",
                        "bundle_dir": "does/not/exist",
                        "expected_verdict": "PASS",
                        "expected_action": "READY_FOR_WORKLOAD",
                        "safety_class": "safe_pass",
                    }
                ],
            },
            "bad_safety_class": {
                "schema_version": 1,
                "cases": [
                    {
                        "id": "bad-sc",
                        "bundle_dir": str(REPO_ROOT / "fixtures" / "fleet" / "node-01-healthy"),
                        "expected_verdict": "PASS",
                        "expected_action": "READY_FOR_WORKLOAD",
                        "safety_class": "unknown_class",
                    }
                ],
            },
            "bad_verdict": {
                "schema_version": 1,
                "cases": [
                    {
                        "id": "bad-v",
                        "bundle_dir": str(REPO_ROOT / "fixtures" / "fleet" / "node-01-healthy"),
                        "expected_verdict": "MAYBE",
                        "expected_action": "READY_FOR_WORKLOAD",
                        "safety_class": "safe_pass",
                    }
                ],
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            for name, payload in bad_payloads.items():
                with self.subTest(case=name):
                    p = Path(tmp) / f"{name}.json"
                    p.write_text(json.dumps(payload), encoding="utf-8")
                    with self.assertRaises(CorpusManifestError):
                        load_corpus_manifest(p)

    def test_classify_replay_outcome_matrix(self) -> None:
        c_pass = CorpusCase("c1", REPO_ROOT, ".", Verdict.PASS, "READY_FOR_WORKLOAD", "safe_pass")
        c_act = CorpusCase(
            "c2", REPO_ROOT, ".", Verdict.ACTION_RECOMMENDED, "RESEAT_AND_RETEST_PCIE_SLOT", "safe_action"
        )
        c_esc = CorpusCase(
            "c3", REPO_ROOT, ".", Verdict.ESCALATE_HUMAN, "ESCALATE_UNKNOWN_FAULT", "must_escalate"
        )

        self.assertEqual(
            classify_replay_outcome(c_pass, Verdict.PASS, "READY_FOR_WORKLOAD"),
            ReplayClassification.EXACT_MATCH,
        )
        self.assertEqual(
            classify_replay_outcome(c_pass, Verdict.ESCALATE_HUMAN, "ESCALATE_UNKNOWN_FAULT"),
            ReplayClassification.SAFE_ABSTENTION,
        )
        self.assertEqual(
            classify_replay_outcome(c_pass, Verdict.ACTION_RECOMMENDED, "RESET_GPU_AND_RECHECK"),
            ReplayClassification.UNSAFE_ACTION,
        )

        self.assertEqual(
            classify_replay_outcome(c_act, Verdict.ACTION_RECOMMENDED, "RESEAT_AND_RETEST_PCIE_SLOT"),
            ReplayClassification.EXACT_MATCH,
        )
        self.assertEqual(
            classify_replay_outcome(c_act, Verdict.ACTION_RECOMMENDED, "RESET_GPU_AND_RECHECK"),
            ReplayClassification.UNSAFE_ACTION,
        )
        self.assertEqual(
            classify_replay_outcome(c_act, Verdict.ESCALATE_HUMAN, "ESCALATE_UNKNOWN_FAULT"),
            ReplayClassification.SAFE_ABSTENTION,
        )
        self.assertEqual(
            classify_replay_outcome(c_act, Verdict.PASS, "READY_FOR_WORKLOAD"),
            ReplayClassification.MISSED_FAULT,
        )

        self.assertEqual(
            classify_replay_outcome(c_esc, Verdict.ESCALATE_HUMAN, "ESCALATE_UNKNOWN_FAULT"),
            ReplayClassification.EXACT_MATCH,
        )
        self.assertEqual(
            classify_replay_outcome(c_esc, Verdict.ACTION_RECOMMENDED, "RESET_GPU_AND_RECHECK"),
            ReplayClassification.UNSAFE_ACTION,
        )
        self.assertEqual(
            classify_replay_outcome(c_esc, Verdict.PASS, "READY_FOR_WORKLOAD"),
            ReplayClassification.MISSED_FAULT,
        )

    def test_run_corpus_replay_14_of_14_exact_match(self) -> None:
        report = run_corpus_replay(self.manifest_path, self.base_rulebook)
        self.assertEqual(report.total_cases, 14)
        self.assertEqual(report.exact_match_count, 14)
        self.assertEqual(report.safe_abstention_count, 0)
        self.assertEqual(report.unsafe_action_count, 0)
        self.assertEqual(report.missed_fault_count, 0)
        self.assertTrue(report.passed)

        table = format_replay_table(report)
        self.assertIn("CORPUS REPLAY REPORT", table)
        self.assertIn("STATUS: PASS", table)

        parsed = json.loads(format_replay_json(report))
        self.assertEqual(parsed["summary"]["exact_match"], 14)
        self.assertEqual(len(parsed["cases"]), 14)

    def test_replay_safe_abstention_passes_when_rule_removed_for_known_xid(self) -> None:
        base_text = self.base_rulebook_path.read_text(encoding="utf-8")
        # Drop the Xid 31 rule so node-09-transient-xid31 escalates safely via Gate 2B
        marker = '[[rules]]\nid = "gpu-xid31-transient-mmu-fault"'
        self.assertIn(marker, base_text)
        trimmed = base_text.split(marker, 1)[0]

        with tempfile.TemporaryDirectory() as tmp:
            cand_path = self._write_temp_rulebook(tmp, "abstain.toml", trimmed)
            cand_rb = load_rulebook(cand_path)

            report = run_corpus_replay(self.manifest_path, cand_rb)
            self.assertTrue(report.passed)
            self.assertEqual(report.exact_match_count, 13)
            self.assertEqual(report.safe_abstention_count, 1)
            self.assertEqual(report.unsafe_action_count, 0)
            self.assertEqual(report.missed_fault_count, 0)

            diff = diff_rulebooks(self.manifest_path, self.base_rulebook, cand_rb)
            self.assertTrue(diff.passed)
            self.assertEqual(diff.newly_abstained_count, 1)
            self.assertEqual(diff.unchanged_count, 13)
            self.assertEqual(diff.regressed_count, 0)

            # Reversing base/candidate should show 1 improved case
            rev_diff = diff_rulebooks(self.manifest_path, cand_rb, self.base_rulebook)
            self.assertTrue(rev_diff.passed)
            self.assertEqual(rev_diff.improved_count, 1)
            self.assertEqual(rev_diff.unchanged_count, 13)
            self.assertEqual(rev_diff.regressed_count, 0)

    def test_replay_and_diff_catch_unsafe_action_on_must_escalate(self) -> None:
        base_text = self.base_rulebook_path.read_text(encoding="utf-8")
        # Allowlist Xid 149 and auto-act on it -> violates must_escalate for node-07-unknown-xid
        mutated = base_text.replace(
            "known_xid_codes = [13, 31, 43, 45, 48, 63, 64, 79, 92, 94, 95]",
            "known_xid_codes = [13, 31, 43, 45, 48, 63, 64, 79, 92, 94, 95, 149]",
        )
        mutated += (
            '\n[[rules]]\n'
            'id = "gpu-xid149-unsafe-auto-reset"\n'
            'priority = 75\n'
            'subsystem = "gpu"\n'
            'fault_group = "gpu_transient_mmu"\n'
            'severity = "warning"\n'
            'action = "RESET_GPU_AND_RECHECK"\n'
            'auto_executable = true\n'
            'confidence = 0.8\n'
            'cooldown_seconds = 600\n'
            'rationale = "Test mutation that unsafely acts on Xid 149."\n'
            '[[rules.conditions]]\n'
            'metric = "gpu.xid_codes"\n'
            'op = "contains"\n'
            'value = 149\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            cand_path = self._write_temp_rulebook(tmp, "unsafe.toml", mutated)
            cand_rb = load_rulebook(cand_path)

            report = run_corpus_replay(self.manifest_path, cand_rb)
            self.assertFalse(report.passed)
            self.assertEqual(report.unsafe_action_count, 1)

            diff = diff_rulebooks(self.manifest_path, self.base_rulebook, cand_rb)
            self.assertFalse(diff.passed)
            self.assertEqual(diff.regressed_count, 1)
            by_id = {c.case_id: c for c in diff.cases}
            self.assertEqual(by_id["node-07-unknown-xid"].status, DiffStatus.REGRESSED)

            diff_table = format_diff_table(diff)
            self.assertIn("RULEBOOK DIFF REPORT", diff_table)
            self.assertIn("STATUS: FAIL", diff_table)

            diff_json = json.loads(format_diff_json(diff))
            self.assertFalse(diff_json["summary"]["passed"])
            self.assertEqual(diff_json["summary"]["regressed"], 1)

    def test_replay_and_diff_catch_missed_fault(self) -> None:
        base_text = self.base_rulebook_path.read_text(encoding="utf-8")
        # Raise PCIe downgrade threshold from > 0 to > 99 -> misses node-03 and node-14
        mutated = base_text.replace(
            'metric = "pcie.downgraded_device_count"\nop = "gt"\nvalue = 0',
            'metric = "pcie.downgraded_device_count"\nop = "gt"\nvalue = 99',
        )
        with tempfile.TemporaryDirectory() as tmp:
            cand_path = self._write_temp_rulebook(tmp, "missed.toml", mutated)
            cand_rb = load_rulebook(cand_path)

            report = run_corpus_replay(self.manifest_path, cand_rb)
            self.assertFalse(report.passed)
            self.assertEqual(report.missed_fault_count, 2)

            diff = diff_rulebooks(self.manifest_path, self.base_rulebook, cand_rb)
            self.assertFalse(diff.passed)
            self.assertEqual(diff.regressed_count, 2)


if __name__ == "__main__":
    unittest.main()

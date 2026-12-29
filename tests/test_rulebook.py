"""Unit tests for strict TOML rulebook validation."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gpu_preflight_gate.rulebook import RulebookValidationError, load_rulebook


class TestRulebookValidation(unittest.TestCase):
    def test_default_rulebook_is_valid_and_sorted(self) -> None:
        rb = load_rulebook(REPO_ROOT / "rulebook.toml")
        self.assertEqual(rb.schema_version, 1)
        self.assertGreaterEqual(len(rb.rules), 10)
        priorities = [r.priority for r in rb.rules]
        self.assertEqual(priorities, sorted(priorities))

    def _write_and_load(self, text: str) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad_rulebook.toml"
            p.write_text(text, encoding="utf-8")
            load_rulebook(p)

    def test_rejects_unknown_action(self) -> None:
        bad = """
schema_version = 1
expected_gpu_count = 8
flapping_window_seconds = 3600
flapping_threshold = 3
known_xid_codes = [48]

[[rules]]
id = "bad-action"
priority = 10
subsystem = "gpu"
fault_group = "gpu_ecc_fatal"
severity = "critical"
action = "REBOOT_ENTIRE_RACK_UNSAFELY"
auto_executable = true
confidence = 0.9
cooldown_seconds = 60
rationale = "Invalid action."
[[rules.conditions]]
metric = "gpu.xid_codes"
op = "contains"
value = 48
"""
        with self.assertRaises(RulebookValidationError):
            self._write_and_load(bad)

    def test_rejects_boolean_for_integer_metric(self) -> None:
        bad = """
schema_version = 1
expected_gpu_count = 8
flapping_window_seconds = 3600
flapping_threshold = 3
known_xid_codes = [48]

[[rules]]
id = "bool-as-int"
priority = 10
subsystem = "gpu"
fault_group = "gpu_ecc_fatal"
severity = "critical"
action = "QUARANTINE_DRAIN_AND_RMA_GPU"
auto_executable = true
confidence = 0.9
cooldown_seconds = 60
rationale = "Bool is not int."
[[rules.conditions]]
metric = "gpu.uncorrected_ecc_total"
op = "gt"
value = true
"""
        with self.assertRaises(RulebookValidationError):
            self._write_and_load(bad)

    def test_rejects_duplicate_rule_ids(self) -> None:
        bad = """
schema_version = 1
expected_gpu_count = 8
flapping_window_seconds = 3600
flapping_threshold = 3
known_xid_codes = [48]

[[rules]]
id = "dup"
priority = 10
subsystem = "gpu"
fault_group = "gpu_ecc_fatal"
severity = "critical"
action = "QUARANTINE_DRAIN_AND_RMA_GPU"
auto_executable = true
confidence = 0.9
cooldown_seconds = 60
rationale = "First."
[[rules.conditions]]
metric = "gpu.xid_codes"
op = "contains"
value = 48

[[rules]]
id = "dup"
priority = 20
subsystem = "gpu"
fault_group = "gpu_ecc_fatal"
severity = "critical"
action = "QUARANTINE_DRAIN_AND_RMA_GPU"
auto_executable = true
confidence = 0.9
cooldown_seconds = 60
rationale = "Second."
[[rules.conditions]]
metric = "gpu.uncorrected_ecc_total"
op = "gt"
value = 0
"""
        with self.assertRaises(RulebookValidationError):
            self._write_and_load(bad)

    def test_rejects_xid_not_in_known_xid_codes(self) -> None:
        bad = """
schema_version = 1
expected_gpu_count = 8
flapping_window_seconds = 3600
flapping_threshold = 3
known_xid_codes = [31]

[[rules]]
id = "unlisted-xid"
priority = 10
subsystem = "gpu"
fault_group = "gpu_ecc_fatal"
severity = "critical"
action = "QUARANTINE_DRAIN_AND_RMA_GPU"
auto_executable = true
confidence = 0.9
cooldown_seconds = 60
rationale = "Unlisted Xid."
[[rules.conditions]]
metric = "gpu.xid_codes"
op = "contains"
value = 48
"""
        with self.assertRaises(RulebookValidationError):
            self._write_and_load(bad)

    def test_rejects_invalid_optical_ber_threshold(self) -> None:
        bad = """
schema_version = 1
expected_gpu_count = 8
flapping_window_seconds = 3600
flapping_threshold = 3
optical_rx_min_dbm = -12.0
optical_ber_max = 1.5
known_xid_codes = [48]

[[rules]]
id = "r1"
priority = 10
subsystem = "gpu"
fault_group = "gpu_ecc_fatal"
severity = "critical"
action = "QUARANTINE_DRAIN_AND_RMA_GPU"
auto_executable = true
confidence = 0.9
cooldown_seconds = 60
rationale = "Invalid optical_ber_max >= 1.0."
[[rules.conditions]]
metric = "gpu.xid_codes"
op = "contains"
value = 48
"""
        with self.assertRaises(RulebookValidationError):
            self._write_and_load(bad)


if __name__ == "__main__":
    unittest.main()

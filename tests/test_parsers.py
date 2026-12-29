"""Unit tests for hardware diagnostic telemetry parsers, including adversarial edge cases."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gpu_preflight_gate.models import TelemetryParseIssue
from gpu_preflight_gate.parsers import (
    load_node_snapshot,
    parse_dmesg_xid,
    parse_ethtool_optics,
    parse_ipmi_sel_sdr,
    parse_lspci_vv,
    parse_nvidia_smi,
)


class TestParsers(unittest.TestCase):
    def test_nvidia_smi_valid_and_duplicate_index_rejected(self) -> None:
        issues: list[TelemetryParseIssue] = []
        raw = (
            "0, 0000:1b:00.0, 40, 75.5, 0, 1, 0, P0\n"
            "0, 0000:3b:00.0, 41, 76.0, 0, 0, 0, P0\n"
        )
        rows = parse_nvidia_smi(raw, issues)
        self.assertEqual(len(rows), 1)
        self.assertEqual(len(issues), 1)
        self.assertIn("duplicate GPU index", issues[0].message)

    def test_nvidia_smi_rejects_nan_inf_and_not_supported(self) -> None:
        issues: list[TelemetryParseIssue] = []
        raw = (
            "0, 0000:1b:00.0, nan, 75.0, 0, 0, 0, P0\n"
            "1, 0000:3b:00.0, 42.0, inf, 0, 0, 0, P0\n"
            "2, 0000:5b:00.0, 42.0, 75.0, [N/A], 0, [Not Supported], P0\n"
        )
        rows = parse_nvidia_smi(raw, issues)
        self.assertEqual(rows, ())
        self.assertGreaterEqual(len(issues), 3)
        self.assertTrue(any("non-finite" in i.message for i in issues))
        self.assertTrue(any("[N/A]" in i.message for i in issues))

    def test_nvidia_smi_empty_emits_issue(self) -> None:
        issues: list[TelemetryParseIssue] = []
        rows = parse_nvidia_smi("# comment only\n", issues)
        self.assertEqual(rows, ())
        self.assertEqual(len(issues), 1)

    def test_dmesg_xid_detects_valid_and_truncated(self) -> None:
        issues: list[TelemetryParseIssue] = []
        raw = (
            "[ 10.0] NVRM: Xid (PCI:0000:1b:00): 48, pid=123, DBE error\n"
            "[ 11.0] NVRM: Xid (PCI:0000:3b:00): CORRUPT\n"
        )
        events = parse_dmesg_xid(raw, issues)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].xid_code, 48)
        self.assertEqual(len(issues), 1)
        self.assertIn("malformed or truncated", issues[0].message)

    def test_lspci_detects_downgrade_without_parenthetical_tag(self) -> None:
        issues: list[TelemetryParseIssue] = []
        raw = (
            "0000:1b:00.0 3D controller: Synthetic GPU\n"
            "\tLnkCap:\tPort #0, Speed 32GT/s, Width x16\n"
            "\tLnkSta:\tSpeed 16GT/s, Width x16\n"
            "\tUESta:\tDLP- CmpltTO+\n"
            "\tCESta:\tRxErr+\n"
        )
        pcie = parse_lspci_vv(raw, issues)
        self.assertEqual(issues, [])
        self.assertEqual(len(pcie.downgraded_devices), 1)
        self.assertEqual(len(pcie.aer_uncorrectable_devices), 1)
        self.assertEqual(pcie.devices[0].aer_uncorrectable_flags, ("CmpltTO",))

    def test_ipmi_clears_deasserted_and_does_not_misclassify_non_critical(self) -> None:
        issues: list[TelemetryParseIssue] = []
        raw = (
            "[SEL]\n"
            " 1 | 12/24/2026 | 08:00:00 | Power Supply PSU1 | Power Supply Failure | Asserted\n"
            " 2 | 12/24/2026 | 08:01:00 | Power Supply PSU1 | Power Supply Failure | Deasserted\n"
            " 3 | 12/24/2026 | 08:02:00 | Temperature Inlet_Temp | Upper Non-critical going high | Asserted\n"
            "[SDR]\n"
            "Inlet_Temp | 32 degrees C | nc\n"
        )
        bmc = parse_ipmi_sel_sdr(raw, issues)
        self.assertEqual(issues, [])
        self.assertEqual(len(bmc.active_psu_faults), 0)
        # Critical regression test: active "Non-critical" MUST NOT trigger critical thermal fault
        self.assertEqual(len(bmc.active_critical_thermals), 0)
        self.assertEqual(len(bmc.unrecognized_critical_events), 0)

    def test_ethtool_optics_low_rx_high_ber_temp_alarm_and_nan_rejection(self) -> None:
        issues: list[TelemetryParseIssue] = []
        raw = (
            "=== Interface: eth_fab0 ===\n"
            "Link detected: yes\n"
            "Module temperature : 78.0 degrees C\n"
            "Laser rx power (Channel 1) : -13.50 dBm\n"
            "Laser rx power low alarm : Off\n"
            "Module temperature high alarm : On\n"
            "BER: 5.0e-5\n"
            "Link flaps (24h): 4\n"
        )
        optics = parse_ethtool_optics(raw, issues)
        self.assertEqual(issues, [])
        self.assertEqual(len(optics.low_rx_alarm_ports(-12.0)), 1)
        self.assertEqual(len(optics.high_ber_or_down_ports(1e-6)), 1)
        self.assertEqual(len(optics.temp_high_alarm_ports), 1)

        bad_issues: list[TelemetryParseIssue] = []
        bad_raw = (
            "=== Interface: eth_fab0 ===\n"
            "Link detected: yes\n"
            "Laser rx power (Channel 1) : -2.50 dBm\n"
            "BER: nan\n"
        )
        parse_ethtool_optics(bad_raw, bad_issues)
        self.assertEqual(len(bad_issues), 1)
        self.assertIn("invalid BER", bad_issues[0].message)

        dom_bad_issues: list[TelemetryParseIssue] = []
        dom_bad_raw = (
            "=== Interface: eth_fab0 ===\n"
            "Link detected: yes\n"
            "Module temperature : [N/A]\n"
            "Laser tx power (Channel 1) : inf dBm\n"
            "Laser rx power (Channel 1) : nan dBm\n"
            "Laser rx power (Channel 2) : -2.50 dBm\n"
        )
        parse_ethtool_optics(dom_bad_raw, dom_bad_issues)
        self.assertEqual(len(dom_bad_issues), 3)
        self.assertTrue(any("module temperature" in i.message for i in dom_bad_issues))
        self.assertTrue(any("Tx optical power" in i.message for i in dom_bad_issues))
        self.assertTrue(any("Rx optical power" in i.message for i in dom_bad_issues))

    def test_ipmi_vin_word_boundary_does_not_match_substrings(self) -> None:
        issues: list[TelemetryParseIssue] = []
        raw = (
            "[SEL]\n"
            " 1 | 12/24/2026 | 08:00:00 | Sensor Moving_Air | Critical fault | Asserted\n"
            "[SDR]\n"
            "Serving_Zone | 99 C | cr\n"
        )
        bmc = parse_ipmi_sel_sdr(raw, issues)
        self.assertEqual(issues, [])
        self.assertEqual(len(bmc.active_psu_faults), 0)
        self.assertEqual(len(bmc.unrecognized_critical_events), 2)

    def test_empty_file_and_missing_file_have_distinct_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d_missing = Path(tmp) / "missing"
            d_empty = Path(tmp) / "empty"
            d_missing.mkdir()
            d_empty.mkdir()
            (d_empty / "dmesg_xid.log").write_text("", encoding="utf-8")
            s_missing = load_node_snapshot(d_missing)
            s_empty = load_node_snapshot(d_empty)
            self.assertNotEqual(s_missing.input_sha256, s_empty.input_sha256)

    def test_load_node_snapshot_healthy_fixture(self) -> None:
        snap = load_node_snapshot(REPO_ROOT / "fixtures" / "fleet" / "node-01-healthy")
        self.assertEqual(snap.parse_issues, ())
        self.assertEqual(snap.gpu.detected_count, 8)
        self.assertEqual(snap.gpu.missing_count, 0)
        self.assertEqual(len(snap.pcie.downgraded_devices), 0)
        self.assertEqual(len(snap.bmc.active_psu_faults), 0)
        self.assertEqual(len(snap.optics.low_rx_alarm_ports()), 0)

    def test_oversized_file_fails_closed(self) -> None:
        from gpu_preflight_gate import parsers as parsers_mod

        orig_limit = parsers_mod.MAX_TELEMETRY_BYTES
        try:
            parsers_mod.MAX_TELEMETRY_BYTES = 64
            with tempfile.TemporaryDirectory() as tmp:
                nd = Path(tmp) / "oversized-node"
                nd.mkdir()
                (nd / "nvidia_smi.txt").write_text("0" * 128, encoding="utf-8")
                snap = load_node_snapshot(nd)
                self.assertTrue(
                    any("safety limit" in i.message for i in snap.parse_issues),
                    f"Expected size-limit parse issue, got: {snap.parse_issues}",
                )
        finally:
            parsers_mod.MAX_TELEMETRY_BYTES = orig_limit


if __name__ == "__main__":
    unittest.main()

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
    parse_ib_fabric,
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

    def test_nvidia_smi_no_devices_found_does_not_emit_parse_issue(self) -> None:
        issues: list[TelemetryParseIssue] = []
        rows = parse_nvidia_smi("# header\nNo devices were found\n", issues)
        self.assertEqual(rows, ())
        self.assertEqual(issues, [])

        issues_ci: list[TelemetryParseIssue] = []
        rows_ci = parse_nvidia_smi("  NO DEVICES WERE FOUND  \n", issues_ci)
        self.assertEqual(rows_ci, ())
        self.assertEqual(issues_ci, [])

    def test_dmesg_xid_flags_truncation_and_packaging_markers(self) -> None:
        for marker in (
            "[INCOMPLETE OUTPUT: buffer clipped]",
            "PACKAGING IN PROGRESS - partial bundle",
            "COMMAND TIMED OUT after 30s",
            "TRUNCATED stream",
            "CORRUPT log tail",
        ):
            with self.subTest(marker=marker):
                issues: list[TelemetryParseIssue] = []
                events = parse_dmesg_xid(f"{marker}\n", issues)
                self.assertEqual(events, ())
                self.assertEqual(len(issues), 1)

    def test_lspci_rev_ff_and_width_x0_and_width_downgrade(self) -> None:
        issues: list[TelemetryParseIssue] = []
        raw = (
            "0000:5b:00.0 3D controller: Generic Synthetic GPU Accelerator (rev ff)\n"
            "\t!!! Unknown header type 7f\n"
            "0000:3b:00.0 3D controller: Generic Synthetic GPU Accelerator (rev a1)\n"
            "\tLnkCap:\tPort #0, Speed 32GT/s, Width x16\n"
            "\tLnkSta:\tSpeed 2.5GT/s, Width x0\n"
            "0000:7b:00.0 3D controller: Generic Synthetic GPU Accelerator (rev a1)\n"
            "\tLnkCap:\tPort #0, Speed 32GT/s, Width x16\n"
            "\tLnkSta:\tSpeed 32GT/s, Width x8\n"
            "0000:9b:00.0 3D controller: Generic Synthetic GPU Accelerator (rev a1)\n"
            "\tLnkCap:\tPort #0, Speed 32GT/s, Width x16\n"
            "\tLnkSta:\tSpeed unknown, Width x0\n"
        )
        pcie = parse_lspci_vv(raw, issues)
        self.assertEqual(issues, [])
        self.assertEqual(len(pcie.rev_ff_devices), 1)
        rev_ff_dev = pcie.rev_ff_devices[0]
        self.assertEqual(rev_ff_dev.bdf, "0000:5b:00.0")
        self.assertFalse(rev_ff_dev.is_downgraded)
        self.assertFalse(rev_ff_dev.is_width_downgraded)

        by_bdf = {d.bdf: d for d in pcie.devices}
        self.assertEqual(by_bdf["0000:3b:00.0"].sta_width, 0)
        self.assertTrue(by_bdf["0000:3b:00.0"].is_downgraded)
        self.assertFalse(by_bdf["0000:3b:00.0"].is_width_downgraded)

        self.assertTrue(by_bdf["0000:7b:00.0"].is_downgraded)
        self.assertTrue(by_bdf["0000:7b:00.0"].is_width_downgraded)

        self.assertEqual(by_bdf["0000:9b:00.0"].sta_speed_gts, 0.0)
        self.assertEqual(by_bdf["0000:9b:00.0"].sta_width, 0)
        self.assertTrue(by_bdf["0000:9b:00.0"].is_downgraded)

    def test_parse_ib_fabric_filters_ethernet_and_tracks_down_and_missing(self) -> None:
        issues: list[TelemetryParseIssue] = []
        raw = (
            "# expected_ib_ports: 4\n"
            "# pci_hca_count: 3\n"
            "CA 'mlx5_0'\n"
            "\tCA type: MT4131\n"
            "\tPort 1:\n"
            "\t\tState: Active\n"
            "\t\tPhysical state: LinkUp\n"
            "\t\tRate: 400\n"
            "\t\tLink layer: InfiniBand\n"
            "\t\tPort GUID: 0x0011223344550001\n"
            "CA 'mlx5_1'\n"
            "\tCA type: MT4131\n"
            "\tPort 1:\n"
            "\t\tState: Down\n"
            "\t\tPhysical state: Polling\n"
            "\t\tRate: 10\n"
            "\t\tLink layer: InfiniBand\n"
            "\t\tPort GUID: 0x0011223344550002\n"
            "CA 'mlx5_2'\n"
            "\tCA type: MT4131\n"
            "\tPort 1:\n"
            "\t\tState: Active\n"
            "\t\tPhysical state: LinkUp\n"
            "\t\tRate: 400\n"
            "\t\tLink layer: InfiniBand\n"
            "\t\tPort GUID: 0x0011223344550003\n"
            "CA 'mlx5_eth0'\n"
            "\tCA type: MT4129\n"
            "\tPort 1:\n"
            "\t\tState: Active\n"
            "\t\tPhysical state: LinkUp\n"
            "\t\tRate: 400\n"
            "\t\tLink layer: Ethernet\n"
            "\t\tPort GUID: 0x001122334455ee01\n"
        )
        ib = parse_ib_fabric(raw, issues)
        self.assertEqual(issues, [])
        self.assertEqual(ib.present_ib_ports, 3)
        self.assertEqual(ib.non_ib_filtered_count, 1)
        self.assertEqual(ib.missing_enumeration_count, 1)
        self.assertEqual(len(ib.down_ports), 1)
        self.assertEqual(ib.down_ports[0].ca_name, "mlx5_1")

    def test_parse_ib_fabric_fails_closed_on_invalid_inputs(self) -> None:
        cases = {
            "empty_no_ca": "# expected_ib_ports: 8\n",
            "bad_header_count": (
                "# expected_ib_ports: nope\n"
                "CA 'mlx5_0'\n\tCA type: MT4131\n\tPort 1:\n\t\tState: Active\n"
                "\t\tPhysical state: LinkUp\n\t\tRate: 400\n"
                "\t\tLink layer: InfiniBand\n\t\tPort GUID: 0x1\n"
            ),
            "truncation_marker": (
                "CA 'mlx5_0'\n\tCA type: MT4131\n\tPort 1:\n\t\tState: Active\n"
                "\t\tPhysical state: LinkUp\n\t\tRate: 400\n"
                "\t\tLink layer: InfiniBand\n\t\tPort GUID: 0x1\n"
                "[INCOMPLETE OUTPUT]\n"
            ),
            "duplicate_nonzero_guid": (
                "CA 'mlx5_0'\n\tCA type: MT4131\n\tPort 1:\n\t\tState: Active\n"
                "\t\tPhysical state: LinkUp\n\t\tRate: 400\n"
                "\t\tLink layer: InfiniBand\n\t\tPort GUID: 0x0011223344550001\n"
                "CA 'mlx5_1'\n\tCA type: MT4131\n\tPort 1:\n\t\tState: Active\n"
                "\t\tPhysical state: LinkUp\n\t\tRate: 400\n"
                "\t\tLink layer: InfiniBand\n\t\tPort GUID: 0x0011223344550001\n"
            ),
            "pci_hca_count_below_ib_ports": (
                "# expected_ib_ports: 2\n# pci_hca_count: 1\n"
                "CA 'mlx5_0'\n\tCA type: MT4131\n\tPort 1:\n\t\tState: Active\n"
                "\t\tPhysical state: LinkUp\n\t\tRate: 400\n"
                "\t\tLink layer: InfiniBand\n\t\tPort GUID: 0x0011223344550001\n"
                "CA 'mlx5_1'\n\tCA type: MT4131\n\tPort 1:\n\t\tState: Active\n"
                "\t\tPhysical state: LinkUp\n\t\tRate: 400\n"
                "\t\tLink layer: InfiniBand\n\t\tPort GUID: 0x0011223344550002\n"
            ),
        }
        for name, raw in cases.items():
            with self.subTest(case=name):
                issues: list[TelemetryParseIssue] = []
                parse_ib_fabric(raw, issues)
                self.assertGreaterEqual(len(issues), 1, f"Expected parse issue for {name}")

    def test_optional_ib_fabric_updates_input_sha256(self) -> None:
        snap_5 = load_node_snapshot(REPO_ROOT / "fixtures" / "fleet" / "node-01-healthy")
        snap_6 = load_node_snapshot(
            REPO_ROOT / "fixtures" / "edge_cases" / "node-11-ib-dark-links-eth-filter"
        )
        self.assertEqual(snap_5.ib_fabric.present_ib_ports, 0)
        self.assertEqual(snap_6.parse_issues, ())
        self.assertEqual(snap_6.ib_fabric.present_ib_ports, 16)
        self.assertEqual(snap_6.ib_fabric.non_ib_filtered_count, 2)
        self.assertNotEqual(snap_5.input_sha256, snap_6.input_sha256)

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

    def test_lspci_full_host_filters_platform_classes_and_keeps_targets(self) -> None:
        issues: list[TelemetryParseIssue] = []
        raw = (
            "0000:00:00.0 Host bridge: Generic Host Bridge (rev 01)\n"
            "\tControl: Mem+\n"
            "0000:00:01.0 PCI bridge: Generic Root Port (rev 01)\n"
            "\tLnkCap:\tPort #1, Speed 16GT/s, Width x16\n"
            "\tLnkSta:\tSpeed 8GT/s, Width x16\n"
            "0000:00:08.0 System peripheral: Generic DMA Engine (rev 01)\n"
            "\tControl: Mem+\n"
            "0000:00:10.0 PIC: Generic Interrupt Controller (rev 01)\n"
            "\tControl: Mem+\n"
            "0000:00:14.0 USB controller: Generic xHCI Controller (rev 01)\n"
            "\tControl: Mem+\n"
            "0000:00:16.0 Communication controller: Generic MEI Controller (rev 01)\n"
            "\tControl: Mem+\n"
            "0000:00:17.0 SATA controller: Generic AHCI Controller (rev 01)\n"
            "\tControl: Mem+\n"
            "0000:00:1b.0 Audio device: Generic HD Audio (rev 01)\n"
            "\tControl: Mem+\n"
            "0000:00:1c.0 Signal processing controller: Generic Thermal Sensor (rev 01)\n"
            "\tControl: Mem+\n"
            "0000:00:1d.0 RAM memory: Generic Shared SRAM (rev 01)\n"
            "\tControl: Mem+\n"
            "0000:00:1e.0 Serial controller: Generic UART (rev 01)\n"
            "\tControl: I/O+\n"
            "0000:00:1e.1 IDE interface: Generic Legacy IDE (rev 01)\n"
            "\tControl: I/O+\n"
            "0000:00:1e.2 Non-Essential Instrumentation: Generic Telemetry Block (rev 01)\n"
            "\tControl: Mem+\n"
            "0000:00:1f.0 ISA bridge: Generic LPC Bridge (rev 01)\n"
            "\tControl: I/O+\n"
            "0000:00:1f.4 SMBus: Generic SMBus Controller (rev 01)\n"
            "\tControl: I/O+\n"
            "0000:02:00.0 VGA compatible controller: Generic BMC VGA (rev 41)\n"
            "\tControl: Mem+\n"
            "0000:03:00.0 Ethernet controller: Generic 1GbE Management NIC (rev 03)\n"
            "\tLnkCap:\tPort #0, Speed 2.5GT/s, Width x1\n"
            "\tLnkSta:\tSpeed 2.5GT/s, Width x1\n"
            "0000:1b:00.0 3D controller: NVIDIA Corporation Synthetic GPU (rev a1)\n"
            "\tLnkCap:\tPort #0, Speed 32GT/s, Width x16\n"
            "\tLnkSta:\tSpeed 32GT/s, Width x16\n"
            "0000:41:00.0 Infiniband controller: Mellanox Technologies ConnectX-7 (rev 00)\n"
            "\tLnkCap:\tPort #0, Speed 32GT/s, Width x16\n"
            "\tLnkSta:\tSpeed 32GT/s, Width x16\n"
            "0000:61:00.0 Ethernet controller: Generic 400G Fabric Adapter (rev 00)\n"
            "\tLnkCap:\tPort #0, Speed 32GT/s, Width x16\n"
            "\tLnkSta:\tSpeed 16GT/s, Width x16\n"
        )
        pcie = parse_lspci_vv(raw, issues)
        self.assertEqual(issues, [])
        self.assertEqual(pcie.skipped_non_target_count, 17)
        self.assertEqual(len(pcie.devices), 3)
        self.assertEqual(len(pcie.downgraded_devices), 1)
        self.assertEqual(pcie.downgraded_devices[0].bdf, "0000:61:00.0")

    def test_lspci_full_host_never_skips_rev_ff_even_on_bridge(self) -> None:
        issues: list[TelemetryParseIssue] = []
        raw = (
            "0000:00:00.0 Host bridge: Generic Host Bridge (rev 01)\n"
            "\tControl: Mem+\n"
            "0000:08:00.0 PCI bridge: Generic PCIe Switch Port (rev ff)\n"
            "\t!!! Unknown header type 7f\n"
            "0000:1b:00.0 3D controller: Generic Synthetic GPU Accelerator (rev a1)\n"
            "\tLnkCap:\tPort #0, Speed 32GT/s, Width x16\n"
            "\tLnkSta:\tSpeed 32GT/s, Width x16\n"
        )
        pcie = parse_lspci_vv(raw, issues)
        self.assertEqual(issues, [])
        self.assertEqual(pcie.skipped_non_target_count, 1)
        self.assertEqual(len(pcie.rev_ff_devices), 1)
        self.assertEqual(pcie.rev_ff_devices[0].bdf, "0000:08:00.0")

    def test_lspci_all_non_target_devices_fails_closed(self) -> None:
        issues: list[TelemetryParseIssue] = []
        raw = (
            "0000:00:00.0 Host bridge: Generic Host Bridge (rev 01)\n"
            "\tControl: Mem+\n"
            "0000:00:1f.4 SMBus: Generic SMBus Controller (rev 01)\n"
            "\tControl: I/O+\n"
            "0000:02:00.0 VGA compatible controller: Generic BMC VGA (rev 41)\n"
            "\tControl: Mem+\n"
        )
        pcie = parse_lspci_vv(raw, issues)
        self.assertEqual(pcie.devices, ())
        self.assertEqual(pcie.skipped_non_target_count, 3)
        self.assertEqual(len(issues), 1)
        self.assertIn("zero target GPU/fabric endpoints", issues[0].message)

    def test_lspci_full_host_still_strict_on_corrupt_target_gpu(self) -> None:
        issues: list[TelemetryParseIssue] = []
        raw = (
            "0000:00:00.0 Host bridge: Generic Host Bridge (rev 01)\n"
            "\tControl: Mem+\n"
            "0000:1b:00.0 3D controller: Generic Synthetic GPU Accelerator (rev a1)\n"
            "\tLnkCap:\tPort #0, Speed 32GT/s, Width x16\n"
        )
        pcie = parse_lspci_vv(raw, issues)
        self.assertEqual(pcie.skipped_non_target_count, 1)
        self.assertEqual(len(issues), 1)
        self.assertIn("missing LnkCap or LnkSta", issues[0].message)

    def test_load_full_host_lspci_edge_case_fixtures(self) -> None:
        clean = load_node_snapshot(
            REPO_ROOT / "fixtures" / "edge_cases" / "node-13-full-host-lspci-clean"
        )
        self.assertEqual(clean.parse_issues, ())
        self.assertEqual(len(clean.pcie.devices), 8)
        self.assertGreaterEqual(clean.pcie.skipped_non_target_count, 8)
        self.assertEqual(len(clean.pcie.downgraded_devices), 0)

        deg = load_node_snapshot(
            REPO_ROOT / "fixtures" / "edge_cases" / "node-14-full-host-lspci-downgrade"
        )
        self.assertEqual(deg.parse_issues, ())
        self.assertEqual(len(deg.pcie.devices), 8)
        self.assertGreaterEqual(deg.pcie.skipped_non_target_count, 7)
        self.assertEqual(len(deg.pcie.downgraded_devices), 1)
        self.assertEqual(deg.pcie.downgraded_devices[0].bdf, "0000:5b:00.0")


if __name__ == "__main__":
    unittest.main()

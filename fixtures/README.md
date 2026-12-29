# Synthetic Telemetry Fixtures

Every file under `fixtures/fleet/` and `fixtures/edge_cases/` is synthetic test data written using publicly documented CLI and specification formats:

| File | Public Format Reference |
| --- | --- |
| `nvidia_smi.txt` | `nvidia-smi --query-gpu=... --format=csv,noheader,nounits` |
| `dmesg_xid.log` | NVIDIA Xid Errors documentation (`NVRM: Xid (PCI:...): <code>`) |
| `lspci_vv.txt` | Linux `pciutils` (`lspci -vv`) PCIe `LnkCap`/`LnkSta` and AER `UESta`/`CESta` output |
| `ipmi_sel_sdr.txt` | IPMI 2.0 / `ipmitool sel list` and `ipmitool sdr list` output format |
| `ethtool_optics.txt` | Linux `ethtool -m` (SFF-8636 / CMIS DOM power, alarms, temperature) and link/BER summary format |
| `ib_fabric.txt` (optional) | Linux RDMA `ibstat` HCA/port status output with optional `# expected_ib_ports:` / `# pci_hca_count:` directives |

No production logs, hostnames, serial numbers, or customer topologies appear in these fixtures.

## Fleet Scenario Matrix (`fixtures/fleet/`)

| Node | Synthetic Condition | Expected Verdict | Expected Action |
| --- | --- | --- | --- |
| `node-01-healthy` | Clean 8-GPU node with a deasserted (cleared) historical SEL entry | `PASS` | `READY_FOR_WORKLOAD` |
| `node-02-xid48-dbe` | Xid 48 DBE, 2 uncorrected ECC errors, and row-remap failure on GPU 2 | `ACTION_RECOMMENDED` | `QUARANTINE_DRAIN_AND_RMA_GPU` |
| `node-03-pcie-downgrade` | PCIe Gen5 `32GT/s x16` downgraded to `16GT/s x8` with AER CE flags | `ACTION_RECOMMENDED` | `RESEAT_AND_RETEST_PCIE_SLOT` |
| `node-04-optical-dom-ber` | `eth_fab2` Rx `-14.82 dBm` low alarm, BER `4.2e-4`, and 11 flaps | `ACTION_RECOMMENDED` | `CLEAN_OR_REPLACE_OPTIC_AND_LINK_RETEST` |
| `node-05-ipmi-psu-thermal` | Active IPMI SEL PSU2 redundancy loss and inlet `47°C` `cr` | `ACTION_RECOMMENDED` | `ESCALATE_FACILITY_AND_POWER_CHECK` |
| `node-06-multi-fault-conflict` | Xid 79 (7/8 GPUs), PCIe downgrade/AER UE, and optical link down | `ESCALATE_HUMAN` | `ESCALATE_MULTI_FAULT_CONFLICT` |
| `node-07-unknown-xid` | Valid newer NVLink Xid `149` (`NETIR_LINK_EVT`), intentionally omitted from `rulebook.toml` to verify allowlist gating when driver releases outpace rulebooks | `ESCALATE_HUMAN` | `ESCALATE_UNKNOWN_FAULT` |
| `node-08-corrupt-telemetry` | Truncated CSV, truncated Xid line, missing `LnkSta`, EEPROM I/O error | `ESCALATE_HUMAN` | `ESCALATE_INCOMPLETE_TELEMETRY` |
| `node-09-transient-xid31` | Single Xid 31 MMU fault with 0 uncorrected ECC | `ACTION_RECOMMENDED` | `RESET_GPU_AND_RECHECK` |

## Edge-Case Scenario Matrix (`fixtures/edge_cases/`)

| Node | Synthetic Condition | Expected Verdict | Expected Action |
| --- | --- | --- | --- |
| `node-10-pcie-revff-inaccessible` | `0000:5b:00.0` returns `(rev ff)` (`!!! Unknown header type 7f`) in `lspci -vv`; unreadable config space fails closed instead of blaming the card | `ESCALATE_HUMAN` | `ESCALATE_INACCESSIBLE_PCIE_FUNCTION` |
| `node-11-ib-dark-links-eth-filter` | 16/16 IB ports enumerated with 2 ports `Down`/`Polling`, plus 2 `Link layer: Ethernet` 400G adapters filtered out | `ACTION_RECOMMENDED` | `RESEAT_DARK_FABRIC_LINKS_AND_SWAP_LOOPBACK` |
| `node-12-ib-missing-enumeration` | 14/16 expected InfiniBand HCA ports enumerated (`pci_hca_count: 14`), all present links `Active`/`LinkUp` | `ACTION_RECOMMENDED` | `INSPECT_HCA_PCIE_AND_OSFP_PATH` |
| `node-13-full-host-lspci-clean` | Full-host `lspci -vv` dump with Host/ISA/PCI bridges, USB, SATA, SMBus, VGA, 1GbE management NIC, and 8 healthy GPUs | `PASS` | `READY_FOR_WORKLOAD` |
| `node-14-full-host-lspci-downgrade` | Full-host `lspci -vv` dump with host platform bridges cleanly skipped and 1 GPU (`0000:5b:00.0`) downgraded to `16GT/s x8` | `ACTION_RECOMMENDED` | `RESEAT_AND_RETEST_PCIE_SLOT` |

## Shadow-Replay Corpus Manifest (`fixtures/corpus/manifest.json`)

`fixtures/corpus/manifest.json` labels all 14 fleet and edge-case bundles with `expected_verdict`, `expected_action`, and `safety_class` (`safe_pass`, `safe_action`, `must_escalate`) for offline regression gating via `gpu-preflight-gate replay` and `gpu-preflight-gate diff-rules`.

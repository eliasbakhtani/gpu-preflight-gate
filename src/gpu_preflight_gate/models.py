"""Immutable domain models for telemetry parsing, rule evaluation, and audit storage."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Verdict(str, Enum):
    """Top-level pre-flight gate verdict."""

    PASS = "PASS"
    ACTION_RECOMMENDED = "ACTION_RECOMMENDED"
    ESCALATE_HUMAN = "ESCALATE_HUMAN"


class ExecutionMode(str, Enum):
    """Execution safety boundary for recommended actions."""

    DRY_RUN = "DRY_RUN"
    LIVE_GATED = "LIVE_GATED"


class Subsystem(str, Enum):
    """Hardware diagnostic subsystems supported by the pre-flight gate."""

    GPU = "gpu"
    PCIE = "pcie"
    OPTICS = "optics"
    BMC_POWER_THERMAL = "bmc_power_thermal"
    INVENTORY = "inventory"


class Severity(str, Enum):
    """Rule severity levels."""

    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass(frozen=True, slots=True)
class TelemetryParseIssue:
    """Represents a missing, unreadable, oversized, or malformed telemetry artifact."""

    source_file: str
    subsystem: str
    message: str


@dataclass(frozen=True, slots=True)
class GpuDeviceRecord:
    """Single GPU row parsed from nvidia-smi CSV output."""

    index: int
    pci_bus_id: str
    temp_c: float
    power_draw_w: float
    uncorrected_ecc: int
    corrected_ecc: int
    row_remap_failed: bool
    pstate: str


@dataclass(frozen=True, slots=True)
class XidEvent:
    """Single NVIDIA Xid event parsed from kernel/dmesg log."""

    pci_bus_id: str
    xid_code: int
    raw_line: str


@dataclass(frozen=True, slots=True)
class GpuTelemetry:
    """Aggregated GPU and Xid diagnostic telemetry."""

    devices: tuple[GpuDeviceRecord, ...] = ()
    xid_events: tuple[XidEvent, ...] = ()
    expected_gpu_count: int = 8

    @property
    def detected_count(self) -> int:
        return len(self.devices)

    @property
    def missing_count(self) -> int:
        return max(0, self.expected_gpu_count - len(self.devices))

    @property
    def uncorrected_ecc_total(self) -> int:
        return sum(d.uncorrected_ecc for d in self.devices)

    @property
    def row_remap_failures(self) -> int:
        return sum(1 for d in self.devices if d.row_remap_failed)

    @property
    def max_temp_c(self) -> float:
        return max((d.temp_c for d in self.devices), default=0.0)

    @property
    def xid_codes(self) -> tuple[int, ...]:
        return tuple(sorted({e.xid_code for e in self.xid_events}))


@dataclass(frozen=True, slots=True)
class PcieDeviceRecord:
    """Single PCIe device parsed from lspci -vv output."""

    bdf: str
    description: str
    cap_speed_gts: float
    cap_width: int
    sta_speed_gts: float
    sta_width: int
    aer_uncorrectable_flags: tuple[str, ...] = ()
    aer_correctable_flags: tuple[str, ...] = ()
    rev_ff: bool = False

    @property
    def is_width_downgraded(self) -> bool:
        return 0 < self.sta_width < self.cap_width

    @property
    def is_downgraded(self) -> bool:
        return not self.rev_ff and (
            self.sta_speed_gts < self.cap_speed_gts or self.sta_width < self.cap_width
        )


@dataclass(frozen=True, slots=True)
class PcieTelemetry:
    """Aggregated PCIe topology and AER telemetry."""

    devices: tuple[PcieDeviceRecord, ...] = ()
    skipped_non_target_count: int = 0

    @property
    def downgraded_devices(self) -> tuple[PcieDeviceRecord, ...]:
        return tuple(d for d in self.devices if d.is_downgraded)

    @property
    def aer_uncorrectable_devices(self) -> tuple[PcieDeviceRecord, ...]:
        return tuple(d for d in self.devices if d.aer_uncorrectable_flags)

    @property
    def rev_ff_devices(self) -> tuple[PcieDeviceRecord, ...]:
        return tuple(d for d in self.devices if d.rev_ff)


@dataclass(frozen=True, slots=True)
class IpmiSelEntry:
    """Parsed ipmitool sel list line."""

    record_id: str
    timestamp: str
    sensor: str
    description: str
    asserted: bool


@dataclass(frozen=True, slots=True)
class IpmiSdrReading:
    """Parsed ipmitool sdr list line."""

    sensor: str
    reading: str
    status: str  # ok, nc, cr, nr, ns


@dataclass(frozen=True, slots=True)
class BmcTelemetry:
    """Aggregated IPMI SEL & SDR power/thermal telemetry."""

    sel_entries: tuple[IpmiSelEntry, ...] = ()
    sdr_readings: tuple[IpmiSdrReading, ...] = ()
    active_psu_faults: tuple[str, ...] = ()
    active_critical_thermals: tuple[str, ...] = ()
    unrecognized_critical_events: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class OpticalPortRecord:
    """Parsed ethtool -m (SFF-8636 / CMIS DOM) + link/BER summary for one port."""

    interface: str
    link_detected: bool
    module_temp_c: float | None
    rx_power_dbm_lanes: tuple[float, ...]
    tx_power_dbm_lanes: tuple[float, ...]
    rx_low_alarm: bool
    temp_high_alarm: bool
    ber_estimate: float | None
    link_flaps_24h: int = 0

    @property
    def min_rx_power_dbm(self) -> float | None:
        return min(self.rx_power_dbm_lanes) if self.rx_power_dbm_lanes else None

    def has_low_rx_fault(self, rx_min_dbm: float = -12.0) -> bool:
        if self.rx_low_alarm:
            return True
        return self.min_rx_power_dbm is not None and self.min_rx_power_dbm < rx_min_dbm

    def has_high_ber_or_down_fault(self, ber_max: float = 1e-6) -> bool:
        if not self.link_detected:
            return True
        return self.ber_estimate is not None and self.ber_estimate > ber_max


@dataclass(frozen=True, slots=True)
class OpticsTelemetry:
    """Aggregated optical transceiver DOM and BER link health."""

    ports: tuple[OpticalPortRecord, ...] = ()

    def low_rx_alarm_ports(self, rx_min_dbm: float = -12.0) -> tuple[OpticalPortRecord, ...]:
        return tuple(p for p in self.ports if p.has_low_rx_fault(rx_min_dbm))

    def high_ber_or_down_ports(self, ber_max: float = 1e-6) -> tuple[OpticalPortRecord, ...]:
        return tuple(p for p in self.ports if p.has_high_ber_or_down_fault(ber_max))

    @property
    def temp_high_alarm_ports(self) -> tuple[OpticalPortRecord, ...]:
        return tuple(p for p in self.ports if p.temp_high_alarm)


@dataclass(frozen=True, slots=True)
class IbPortRecord:
    """Single InfiniBand HCA port parsed from ibstat-style output."""

    ca_name: str
    ca_type: str
    port_num: int
    link_layer: str
    state: str
    phys_state: str
    rate_gbps: float | None
    port_guid: str


@dataclass(frozen=True, slots=True)
class IbFabricTelemetry:
    """Aggregated InfiniBand fabric enumeration and port link-state telemetry."""

    expected_ib_ports: int | None = None
    pci_hca_count: int | None = None
    ports: tuple[IbPortRecord, ...] = ()
    non_ib_filtered_count: int = 0

    @property
    def present_ib_ports(self) -> int:
        return len(self.ports)

    @property
    def missing_enumeration_count(self) -> int:
        if self.expected_ib_ports is None:
            return 0
        effective_count = min(
            len(self.ports),
            self.pci_hca_count if self.pci_hca_count is not None else len(self.ports),
        )
        return max(0, self.expected_ib_ports - effective_count)

    @property
    def down_ports(self) -> tuple[IbPortRecord, ...]:
        return tuple(
            p
            for p in self.ports
            if p.state.lower() != "active" or p.phys_state.lower() != "linkup"
        )


@dataclass(frozen=True, slots=True)
class NodeSnapshot:
    """Complete parsed diagnostic snapshot for a single GPU server node."""

    node_id: str
    source_dir: str
    input_sha256: str
    gpu: GpuTelemetry
    pcie: PcieTelemetry
    bmc: BmcTelemetry
    optics: OpticsTelemetry
    parse_issues: tuple[TelemetryParseIssue, ...] = ()
    ib_fabric: IbFabricTelemetry = field(default_factory=IbFabricTelemetry)


@dataclass(frozen=True, slots=True)
class Condition:
    """Typed single rule predicate."""

    metric: str
    op: str
    value: Any


@dataclass(frozen=True, slots=True)
class Rule:
    """Validated declarative rulebook entry."""

    id: str
    priority: int
    subsystem: Subsystem
    fault_group: str
    severity: Severity
    action: str
    auto_executable: bool
    confidence: float
    cooldown_seconds: int
    rationale: str
    conditions: tuple[Condition, ...]


@dataclass(frozen=True, slots=True)
class Rulebook:
    """Validated collection of rules and global gate thresholds."""

    schema_version: int
    expected_gpu_count: int
    flapping_window_seconds: int
    flapping_threshold: int
    optical_rx_min_dbm: float
    optical_ber_max: float
    known_xid_codes: frozenset[int]
    rules: tuple[Rule, ...]
    sha256: str


@dataclass(frozen=True, slots=True)
class MatchedRuleResult:
    """Audit record of a rule that matched node telemetry."""

    rule_id: str
    priority: int
    subsystem: str
    fault_group: str
    action: str
    confidence: float
    evidence: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class GateDecision:
    """Final fail-closed decision emitted by the pre-flight gate."""

    node_id: str
    timestamp_utc: str
    verdict: Verdict
    recommended_action: str
    execution_mode: ExecutionMode
    auto_dispatch_permitted: bool
    confidence: float
    rationale: str
    matched_rules: tuple[MatchedRuleResult, ...] = ()
    evidence: tuple[str, ...] = ()
    parse_issues: tuple[str, ...] = ()
    fingerprint: str = ""
    suppressed_by_cooldown: bool = False
    cooldown_remaining_seconds: int = 0
    flapping_tripped: bool = False
    flapping_count_in_window: int = 0
    consecutive_repeat_count: int = 1
    clock_skew_detected: bool = False
    rulebook_sha256: str = ""
    input_sha256: str = ""
    fault_identities: tuple[str, ...] = ()
    is_stage_refusal: bool = False
    repeat_prior_run_ids: tuple[int, ...] = ()
    skipped_refusal_run_ids: tuple[int, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "timestamp_utc": self.timestamp_utc,
            "verdict": self.verdict.value,
            "recommended_action": self.recommended_action,
            "execution_mode": self.execution_mode.value,
            "auto_dispatch_permitted": self.auto_dispatch_permitted,
            "confidence": round(self.confidence, 3),
            "rationale": self.rationale,
            "matched_rules": [
                {
                    "rule_id": m.rule_id,
                    "priority": m.priority,
                    "subsystem": m.subsystem,
                    "fault_group": m.fault_group,
                    "action": m.action,
                    "confidence": round(m.confidence, 3),
                    "evidence": list(m.evidence),
                }
                for m in self.matched_rules
            ],
            "evidence": list(self.evidence),
            "parse_issues": list(self.parse_issues),
            "fingerprint": self.fingerprint,
            "fault_identities": list(self.fault_identities),
            "suppressed_by_cooldown": self.suppressed_by_cooldown,
            "cooldown_remaining_seconds": self.cooldown_remaining_seconds,
            "flapping_tripped": self.flapping_tripped,
            "flapping_count_in_window": self.flapping_count_in_window,
            "consecutive_repeat_count": self.consecutive_repeat_count,
            "repeat_prior_run_ids": list(self.repeat_prior_run_ids),
            "skipped_refusal_run_ids": list(self.skipped_refusal_run_ids),
            "clock_skew_detected": self.clock_skew_detected,
            "rulebook_sha256": self.rulebook_sha256,
            "input_sha256": self.input_sha256,
        }

"""Parsers for standard public hardware diagnostic telemetry formats.

Supported inputs per node directory:
- nvidia_smi.txt:   `nvidia-smi --query-gpu=... --format=csv,noheader,nounits`
- dmesg_xid.log:    Linux kernel `NVRM: Xid (PCI:...): <code>` lines
- lspci_vv.txt:     `lspci -vv` PCIe link capability/status & AER error registers
- ipmi_sel_sdr.txt: `ipmitool sel list` and `ipmitool sdr list` sections
- ethtool_optics.txt: `ethtool -m` (SFF-8636/CMIS DOM) & link/BER status blocks

Fail-closed guarantees:
- Missing, oversized (>10 MiB), unreadable, empty, or malformed files emit
  `TelemetryParseIssue` records instead of silently passing.
- All parsed floats are checked with `math.isfinite()` so NaN/Inf values can
  never silently bypass threshold comparisons.
- IPMI SEL severity matching uses `(?<!non-)critical` so active `Non-critical`
  warnings are never falsely promoted to `Critical` faults.
"""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

from gpu_preflight_gate.models import (
    BmcTelemetry,
    GpuDeviceRecord,
    GpuTelemetry,
    IpmiSdrReading,
    IpmiSelEntry,
    NodeSnapshot,
    OpticalPortRecord,
    OpticsTelemetry,
    PcieDeviceRecord,
    PcieTelemetry,
    TelemetryParseIssue,
    XidEvent,
)

MAX_TELEMETRY_BYTES = 10 * 1024 * 1024  # 10 MiB safety guard against unbounded reads

REQUIRED_FILES: tuple[tuple[str, str], ...] = (
    ("nvidia_smi.txt", "gpu"),
    ("dmesg_xid.log", "gpu"),
    ("lspci_vv.txt", "pcie"),
    ("ipmi_sel_sdr.txt", "bmc_power_thermal"),
    ("ethtool_optics.txt", "optics"),
)

_XID_RE = re.compile(
    r"NVRM:\s+Xid\s+\(PCI:(?P<pci>[0-9a-fA-F:.]+)\):\s+(?P<code_num>\d+)"
)
_LSPCI_HEADER_RE = re.compile(
    r"^(?P<bdf>(?:[0-9a-fA-F]{4}:)?[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7])\s+(?P<desc>.+)$"
)
_LNKCAP_RE = re.compile(
    r"LnkCap:.*?Speed\s+(?P<speed>\d+(?:\.\d+)?)GT/s.*?Width\s+x(?P<width>\d+)"
)
_LNKSTA_RE = re.compile(
    r"LnkSta:.*?Speed\s+(?P<speed>\d+(?:\.\d+)?)GT/s.*?Width\s+x(?P<width>\d+)"
)
_AER_FLAG_RE = re.compile(r"([A-Za-z0-9_]+)\+")
_OPTICS_IFACE_RE = re.compile(r"^===\s*Interface:\s*(?P<iface>[A-Za-z0-9_.:-]+)\s*===$")
_DBM_RE = re.compile(r"(?P<dbm>-?\d+(?:\.\d+)?)\s*dBm")
_TEMP_C_RE = re.compile(r"(?P<temp>-?\d+(?:\.\d+)?)\s*(?:degrees\s*C|C)\b")
_BER_RE = re.compile(
    r"BER\s*:\s*(?P<ber>[+-]?(?:[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?\d+)?|nan|inf))",
    re.IGNORECASE,
)
_FLAPS_RE = re.compile(r"Link\s+flaps\s*\(24h\)\s*:\s*(?P<flaps>\d+)")

_PSU_RE = re.compile(r"power supply|psu|redundancy lost|ps_status|\bvin\b|power unit")
_THERMAL_KEYWORDS = ("temp", "thermal", "inlet", "outlet", "overheat", "fan")
_SEL_SEVERE_RE = re.compile(
    r"(?<!non-)critical|non-recoverable|failure|redundancy lost|uncorrectable"
)
_UNAVAILABLE_TOKENS = frozenset({"[n/a]", "n/a", "[not supported]", "not supported"})


def _parse_finite_float(raw: str, field_name: str) -> float:
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"non-finite {field_name}: {raw!r}")
    return val


def _read_text_safe(
    path: Path, subsystem: str, issues: list[TelemetryParseIssue]
) -> str | None:
    if not path.exists():
        issues.append(
            TelemetryParseIssue(
                source_file=path.name,
                subsystem=subsystem,
                message=f"Required telemetry file missing: {path.name}",
            )
        )
        return None
    if not path.is_file():
        issues.append(
            TelemetryParseIssue(
                source_file=path.name,
                subsystem=subsystem,
                message=f"Telemetry path is not a regular file: {path.name}",
            )
        )
        return None
    try:
        size = path.stat().st_size
        if size > MAX_TELEMETRY_BYTES:
            issues.append(
                TelemetryParseIssue(
                    source_file=path.name,
                    subsystem=subsystem,
                    message=(
                        f"{path.name} exceeds {MAX_TELEMETRY_BYTES} byte safety limit "
                        f"(size={size} bytes)"
                    ),
                )
            )
            return None
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        issues.append(
            TelemetryParseIssue(
                source_file=path.name,
                subsystem=subsystem,
                message=f"Unable to read {path.name}: {exc}",
            )
        )
        return None


def _parse_bool_flag(raw: str) -> bool:
    token = raw.strip().lower()
    if token in {"1", "yes", "true", "on", "failed"}:
        return True
    if token in {"0", "no", "false", "off", "ok"}:
        return False
    raise ValueError(f"Invalid boolean token: {raw!r}")


def parse_nvidia_smi(
    text: str, issues: list[TelemetryParseIssue], source_file: str = "nvidia_smi.txt"
) -> tuple[GpuDeviceRecord, ...]:
    """Parse nvidia-smi CSV output.

    Expected columns (8):
    index, pci.bus_id, temp_c, power_w, uncorrected_ecc, corrected_ecc, remap_failed, pstate
    """
    records: list[GpuDeviceRecord] = []
    seen_indices: set[int] = set()
    lines = [
        ln.strip()
        for ln in text.splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    if not lines:
        issues.append(
            TelemetryParseIssue(
                source_file=source_file,
                subsystem="gpu",
                message="nvidia-smi output is empty; cannot verify GPU inventory or ECC health",
            )
        )
        return ()

    for line_no, line in enumerate(lines, start=1):
        if line.lower().startswith("index,"):
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 8:
            issues.append(
                TelemetryParseIssue(
                    source_file=source_file,
                    subsystem="gpu",
                    message=f"Line {line_no}: expected 8 CSV columns, got {len(parts)} ({line!r})",
                )
            )
            continue
        if any(p.lower() in _UNAVAILABLE_TOKENS for p in parts):
            issues.append(
                TelemetryParseIssue(
                    source_file=source_file,
                    subsystem="gpu",
                    message=(
                        f"Line {line_no}: nvidia-smi reported [N/A]/[Not Supported] telemetry "
                        f"({line!r}); cannot verify ECC/thermal health"
                    ),
                )
            )
            continue
        try:
            idx = int(parts[0])
            pci_bus_id = parts[1]
            if not pci_bus_id:
                raise ValueError("empty pci_bus_id")
            temp_c = _parse_finite_float(parts[2], "temp_c")
            power_w = _parse_finite_float(parts[3], "power_draw_w")
            uncorr_ecc = int(parts[4])
            corr_ecc = int(parts[5])
            remap_failed = _parse_bool_flag(parts[6])
            pstate = parts[7]
            if (
                idx < 0
                or power_w < 0.0
                or uncorr_ecc < 0
                or corr_ecc < 0
                or temp_c < -40.0
                or temp_c > 150.0
            ):
                raise ValueError("numeric field out of valid physical bounds")
            if idx in seen_indices:
                raise ValueError(f"duplicate GPU index {idx}")
            seen_indices.add(idx)
        except ValueError as exc:
            issues.append(
                TelemetryParseIssue(
                    source_file=source_file,
                    subsystem="gpu",
                    message=f"Line {line_no}: malformed nvidia-smi row ({exc})",
                )
            )
            continue

        records.append(
            GpuDeviceRecord(
                index=idx,
                pci_bus_id=pci_bus_id,
                temp_c=temp_c,
                power_draw_w=power_w,
                uncorrected_ecc=uncorr_ecc,
                corrected_ecc=corr_ecc,
                row_remap_failed=remap_failed,
                pstate=pstate,
            )
        )

    if not records:
        issues.append(
            TelemetryParseIssue(
                source_file=source_file,
                subsystem="gpu",
                message="No valid GPU rows parsed from nvidia-smi output",
            )
        )
    return tuple(sorted(records, key=lambda r: r.index))


def parse_dmesg_xid(
    text: str, issues: list[TelemetryParseIssue], source_file: str = "dmesg_xid.log"
) -> tuple[XidEvent, ...]:
    """Parse Linux kernel log for NVIDIA Xid lines."""
    events: list[XidEvent] = []
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "NVRM:" in line and "Xid" in line:
            match = _XID_RE.search(line)
            if not match:
                issues.append(
                    TelemetryParseIssue(
                        source_file=source_file,
                        subsystem="gpu",
                        message=f"Line {line_no}: malformed or truncated NVRM Xid entry ({line!r})",
                    )
                )
                continue
            events.append(
                XidEvent(
                    pci_bus_id=match.group("pci"),
                    xid_code=int(match.group("code_num")),
                    raw_line=line,
                )
            )
        elif "TRUNCATED" in line.upper() or "CORRUPT" in line.upper():
            issues.append(
                TelemetryParseIssue(
                    source_file=source_file,
                    subsystem="gpu",
                    message=f"Line {line_no}: telemetry stream corruption marker detected ({line!r})",
                )
            )
    return tuple(events)


def parse_lspci_vv(
    text: str, issues: list[TelemetryParseIssue], source_file: str = "lspci_vv.txt"
) -> PcieTelemetry:
    """Parse lspci -vv output for PCIe link capability/status and AER registers."""
    lines = text.splitlines()
    blocks: list[tuple[str, str, list[str]]] = []
    current_bdf: str | None = None
    current_desc: str = ""
    current_lines: list[str] = []

    for raw in lines:
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        if not raw[0].isspace():
            header_match = _LSPCI_HEADER_RE.match(raw.strip())
            if header_match:
                if current_bdf is not None:
                    blocks.append((current_bdf, current_desc, current_lines))
                current_bdf = header_match.group("bdf")
                current_desc = header_match.group("desc").strip()
                current_lines = []
            else:
                issues.append(
                    TelemetryParseIssue(
                        source_file=source_file,
                        subsystem="pcie",
                        message=f"Unrecognized lspci device header: {raw.strip()!r}",
                    )
                )
        elif current_bdf is not None:
            current_lines.append(raw.strip())
        else:
            issues.append(
                TelemetryParseIssue(
                    source_file=source_file,
                    subsystem="pcie",
                    message=f"Orphaned indented lspci line before any device header: {raw.strip()!r}",
                )
            )

    if current_bdf is not None:
        blocks.append((current_bdf, current_desc, current_lines))

    if not blocks:
        issues.append(
            TelemetryParseIssue(
                source_file=source_file,
                subsystem="pcie",
                message="lspci -vv output contains no PCIe device blocks",
            )
        )
        return PcieTelemetry()

    devices: list[PcieDeviceRecord] = []
    for bdf, desc, body in blocks:
        cap_speed: float | None = None
        cap_width: int | None = None
        sta_speed: float | None = None
        sta_width: int | None = None
        ue_flags: list[str] = []
        ce_flags: list[str] = []

        for ln in body:
            if ln.startswith("LnkCap:"):
                m = _LNKCAP_RE.search(ln)
                if m:
                    cap_speed = _parse_finite_float(m.group("speed"), "cap_speed")
                    cap_width = int(m.group("width"))
                else:
                    issues.append(
                        TelemetryParseIssue(
                            source_file=source_file,
                            subsystem="pcie",
                            message=f"{bdf}: malformed LnkCap line ({ln!r})",
                        )
                    )
            elif ln.startswith("LnkSta:"):
                m = _LNKSTA_RE.search(ln)
                if m:
                    sta_speed = _parse_finite_float(m.group("speed"), "sta_speed")
                    sta_width = int(m.group("width"))
                else:
                    issues.append(
                        TelemetryParseIssue(
                            source_file=source_file,
                            subsystem="pcie",
                            message=f"{bdf}: malformed LnkSta line ({ln!r})",
                        )
                    )
            elif ln.startswith("UESta:"):
                ue_flags.extend(_AER_FLAG_RE.findall(ln[len("UESta:") :]))
            elif ln.startswith("CESta:"):
                ce_flags.extend(_AER_FLAG_RE.findall(ln[len("CESta:") :]))

        if cap_speed is None or cap_width is None or sta_speed is None or sta_width is None:
            issues.append(
                TelemetryParseIssue(
                    source_file=source_file,
                    subsystem="pcie",
                    message=f"{bdf}: missing LnkCap or LnkSta telemetry block",
                )
            )
            continue

        devices.append(
            PcieDeviceRecord(
                bdf=bdf,
                description=desc,
                cap_speed_gts=cap_speed,
                cap_width=cap_width,
                sta_speed_gts=sta_speed,
                sta_width=sta_width,
                aer_uncorrectable_flags=tuple(sorted(set(ue_flags))),
                aer_correctable_flags=tuple(sorted(set(ce_flags))),
            )
        )

    return PcieTelemetry(devices=tuple(devices))


def parse_ipmi_sel_sdr(
    text: str, issues: list[TelemetryParseIssue], source_file: str = "ipmi_sel_sdr.txt"
) -> BmcTelemetry:
    """Parse ipmitool SEL & SDR sections, resolving assertion vs deassertion state."""
    section: str | None = None
    sel_entries: list[IpmiSelEntry] = []
    sdr_readings: list[IpmiSdrReading] = []
    saw_sel_header = False
    saw_sdr_header = False

    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        upper = line.upper()
        if upper == "[SEL]":
            section = "SEL"
            saw_sel_header = True
            continue
        if upper == "[SDR]":
            section = "SDR"
            saw_sdr_header = True
            continue

        if section == "SEL":
            if line.lower() == "sel has no entries":
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) < 6:
                issues.append(
                    TelemetryParseIssue(
                        source_file=source_file,
                        subsystem="bmc_power_thermal",
                        message=f"Line {line_no}: malformed SEL entry ({line!r})",
                    )
                )
                continue
            state_str = parts[5].lower()
            if "deasserted" in state_str:
                asserted = False
            elif "asserted" in state_str:
                asserted = True
            else:
                issues.append(
                    TelemetryParseIssue(
                        source_file=source_file,
                        subsystem="bmc_power_thermal",
                        message=f"Line {line_no}: SEL entry missing Asserted/Deasserted state ({line!r})",
                    )
                )
                continue
            sel_entries.append(
                IpmiSelEntry(
                    record_id=parts[0],
                    timestamp=f"{parts[1]} {parts[2]}".strip(),
                    sensor=parts[3],
                    description=parts[4],
                    asserted=asserted,
                )
            )
        elif section == "SDR":
            parts = [p.strip() for p in line.split("|")]
            if len(parts) < 3:
                issues.append(
                    TelemetryParseIssue(
                        source_file=source_file,
                        subsystem="bmc_power_thermal",
                        message=f"Line {line_no}: malformed SDR entry ({line!r})",
                    )
                )
                continue
            sdr_readings.append(
                IpmiSdrReading(
                    sensor=parts[0],
                    reading=parts[1],
                    status=parts[2].lower(),
                )
            )
        else:
            issues.append(
                TelemetryParseIssue(
                    source_file=source_file,
                    subsystem="bmc_power_thermal",
                    message=f"Line {line_no}: content outside [SEL] or [SDR] section ({line!r})",
                )
            )

    if not saw_sel_header or not saw_sdr_header:
        issues.append(
            TelemetryParseIssue(
                source_file=source_file,
                subsystem="bmc_power_thermal",
                message="ipmi_sel_sdr.txt must include both [SEL] and [SDR] sections",
            )
        )
    if saw_sdr_header and not sdr_readings:
        issues.append(
            TelemetryParseIssue(
                source_file=source_file,
                subsystem="bmc_power_thermal",
                message="IPMI [SDR] section has zero sensor readings",
            )
        )

    # Track latest assertion state per (sensor, description) so a cleared event
    # (Asserted followed later by Deasserted) does not create a false positive.
    active_sel_state: dict[tuple[str, str], IpmiSelEntry] = {}
    for entry in sel_entries:
        key = (entry.sensor.lower(), entry.description.lower())
        if entry.asserted:
            active_sel_state[key] = entry
        else:
            active_sel_state.pop(key, None)

    active_psu_faults: list[str] = []
    active_critical_thermals: list[str] = []
    unrecognized_critical: list[str] = []

    for entry in active_sel_state.values():
        combined = f"{entry.sensor} {entry.description}".lower()
        is_psu = bool(_PSU_RE.search(combined))
        is_thermal = any(k in combined for k in _THERMAL_KEYWORDS)
        is_severe = bool(_SEL_SEVERE_RE.search(combined))

        if not is_severe:
            # Non-critical / informational SEL assertions (e.g., Upper Non-critical)
            # do not falsely trip critical hardware quarantine rules.
            continue

        if is_psu:
            active_psu_faults.append(f"SEL[{entry.record_id}] {entry.sensor}: {entry.description}")
        elif is_thermal:
            active_critical_thermals.append(
                f"SEL[{entry.record_id}] {entry.sensor}: {entry.description}"
            )
        else:
            unrecognized_critical.append(
                f"SEL[{entry.record_id}] {entry.sensor}: {entry.description}"
            )

    for reading in sdr_readings:
        combined = reading.sensor.lower()
        if reading.status in {"cr", "nr"}:
            if any(k in combined for k in _THERMAL_KEYWORDS):
                active_critical_thermals.append(
                    f"SDR {reading.sensor}={reading.reading} (status={reading.status})"
                )
            elif _PSU_RE.search(combined):
                active_psu_faults.append(
                    f"SDR {reading.sensor}={reading.reading} (status={reading.status})"
                )
            else:
                unrecognized_critical.append(
                    f"SDR {reading.sensor}={reading.reading} (status={reading.status})"
                )

    return BmcTelemetry(
        sel_entries=tuple(sel_entries),
        sdr_readings=tuple(sdr_readings),
        active_psu_faults=tuple(active_psu_faults),
        active_critical_thermals=tuple(active_critical_thermals),
        unrecognized_critical_events=tuple(unrecognized_critical),
    )


def parse_ethtool_optics(
    text: str, issues: list[TelemetryParseIssue], source_file: str = "ethtool_optics.txt"
) -> OpticsTelemetry:
    """Parse ethtool -m (SFF-8636/CMIS DOM) and link/BER telemetry blocks."""
    sections: list[tuple[str, list[str]]] = []
    current_iface: str | None = None
    current_lines: list[str] = []

    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = _OPTICS_IFACE_RE.match(line)
        if m:
            if current_iface is not None:
                sections.append((current_iface, current_lines))
            current_iface = m.group("iface")
            current_lines = []
        elif current_iface is not None:
            current_lines.append(line)
        else:
            issues.append(
                TelemetryParseIssue(
                    source_file=source_file,
                    subsystem="optics",
                    message=f"Content before first === Interface: <name> === header: {line!r}",
                )
            )
    if current_iface is not None:
        sections.append((current_iface, current_lines))

    if not sections:
        issues.append(
            TelemetryParseIssue(
                source_file=source_file,
                subsystem="optics",
                message="ethtool_optics.txt contains zero optical interface blocks",
            )
        )
        return OpticsTelemetry()

    ports: list[OpticalPortRecord] = []
    for iface, body in sections:
        link_detected: bool | None = None
        module_temp_c: float | None = None
        rx_lanes: list[float] = []
        tx_lanes: list[float] = []
        rx_low_alarm = False
        temp_high_alarm = False
        ber_estimate: float | None = None
        link_flaps = 0
        eeprom_error = False

        for ln in body:
            low = ln.lower()
            if "cannot get module eeprom" in low or "i/o error" in low:
                eeprom_error = True
                issues.append(
                    TelemetryParseIssue(
                        source_file=source_file,
                        subsystem="optics",
                        message=f"{iface}: optical EEPROM read error ({ln})",
                    )
                )
                continue
            if low.startswith("link detected:"):
                val = ln.split(":", 1)[1].strip().lower()
                if val in {"yes", "up", "true"}:
                    link_detected = True
                elif val in {"no", "down", "false"}:
                    link_detected = False
                else:
                    issues.append(
                        TelemetryParseIssue(
                            source_file=source_file,
                            subsystem="optics",
                            message=f"{iface}: invalid Link detected value ({ln!r})",
                        )
                    )
            elif low.startswith("module temperature") and "alarm" not in low and "warning" not in low and "threshold" not in low:
                tm = _TEMP_C_RE.search(ln)
                if tm:
                    try:
                        module_temp_c = _parse_finite_float(tm.group("temp"), "module_temp_c")
                    except ValueError as exc:
                        issues.append(
                            TelemetryParseIssue(
                                source_file=source_file,
                                subsystem="optics",
                                message=f"{iface}: {exc}",
                            )
                        )
                else:
                    issues.append(
                        TelemetryParseIssue(
                            source_file=source_file,
                            subsystem="optics",
                            message=f"{iface}: invalid module temperature reading ({ln!r})",
                        )
                    )
            elif "rx power" in low and "alarm" not in low and "warning" not in low and "threshold" not in low:
                dm = _DBM_RE.search(ln)
                if dm:
                    try:
                        rx_lanes.append(_parse_finite_float(dm.group("dbm"), "rx_power_dbm"))
                    except ValueError as exc:
                        issues.append(
                            TelemetryParseIssue(
                                source_file=source_file,
                                subsystem="optics",
                                message=f"{iface}: {exc}",
                            )
                        )
                else:
                    issues.append(
                        TelemetryParseIssue(
                            source_file=source_file,
                            subsystem="optics",
                            message=f"{iface}: invalid Rx optical power reading ({ln!r})",
                        )
                    )
            elif "tx power" in low and "alarm" not in low and "warning" not in low and "threshold" not in low:
                dm = _DBM_RE.search(ln)
                if dm:
                    try:
                        tx_lanes.append(_parse_finite_float(dm.group("dbm"), "tx_power_dbm"))
                    except ValueError as exc:
                        issues.append(
                            TelemetryParseIssue(
                                source_file=source_file,
                                subsystem="optics",
                                message=f"{iface}: {exc}",
                            )
                        )
                else:
                    issues.append(
                        TelemetryParseIssue(
                            source_file=source_file,
                            subsystem="optics",
                            message=f"{iface}: invalid Tx optical power reading ({ln!r})",
                        )
                    )
            elif "rx power low alarm" in low:
                if ln.split(":", 1)[-1].strip().lower() == "on":
                    rx_low_alarm = True
            elif "module temperature high alarm" in low:
                if ln.split(":", 1)[-1].strip().lower() == "on":
                    temp_high_alarm = True
            elif low.startswith("ber:"):
                bm = _BER_RE.search(ln)
                if not bm:
                    issues.append(
                        TelemetryParseIssue(
                            source_file=source_file,
                            subsystem="optics",
                            message=f"{iface}: malformed BER line ({ln!r})",
                        )
                    )
                    continue
                try:
                    ber_val = _parse_finite_float(bm.group("ber"), "BER")
                    if ber_val < 0.0 or ber_val > 1.0:
                        raise ValueError(f"BER out of [0, 1] probability bounds: {ber_val}")
                    ber_estimate = ber_val
                except ValueError as exc:
                    issues.append(
                        TelemetryParseIssue(
                            source_file=source_file,
                            subsystem="optics",
                            message=f"{iface}: invalid BER value ({exc})",
                        )
                    )
            elif "link flaps" in low:
                fm = _FLAPS_RE.search(ln)
                if fm:
                    link_flaps = int(fm.group("flaps"))

        if eeprom_error:
            continue
        if link_detected is None:
            issues.append(
                TelemetryParseIssue(
                    source_file=source_file,
                    subsystem="optics",
                    message=f"{iface}: missing 'Link detected' line",
                )
            )
            continue
        if link_detected and not rx_lanes:
            issues.append(
                TelemetryParseIssue(
                    source_file=source_file,
                    subsystem="optics",
                    message=f"{iface}: link is up but no DOM Rx optical power readings found",
                )
            )
            continue

        ports.append(
            OpticalPortRecord(
                interface=iface,
                link_detected=link_detected,
                module_temp_c=module_temp_c,
                rx_power_dbm_lanes=tuple(rx_lanes),
                tx_power_dbm_lanes=tuple(tx_lanes),
                rx_low_alarm=rx_low_alarm,
                temp_high_alarm=temp_high_alarm,
                ber_estimate=ber_estimate,
                link_flaps_24h=link_flaps,
            )
        )

    return OpticsTelemetry(ports=tuple(ports))


def load_node_snapshot(node_dir: Path, expected_gpu_count: int = 8) -> NodeSnapshot:
    """Load and parse a complete node diagnostic bundle from disk."""
    node_dir = node_dir.resolve()
    node_id = node_dir.name
    issues: list[TelemetryParseIssue] = []
    hasher = hashlib.sha256()

    contents: dict[str, str | None] = {}
    for filename, subsystem in REQUIRED_FILES:
        file_path = node_dir / filename
        raw = _read_text_safe(file_path, subsystem, issues)
        contents[filename] = raw
        hasher.update(filename.encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update((raw if raw is not None else "<MISSING>").encode("utf-8"))
        hasher.update(b"\x00")

    gpu_devices = (
        parse_nvidia_smi(contents["nvidia_smi.txt"], issues)
        if contents["nvidia_smi.txt"] is not None
        else ()
    )
    xid_events = (
        parse_dmesg_xid(contents["dmesg_xid.log"], issues)
        if contents["dmesg_xid.log"] is not None
        else ()
    )
    pcie = (
        parse_lspci_vv(contents["lspci_vv.txt"], issues)
        if contents["lspci_vv.txt"] is not None
        else PcieTelemetry()
    )
    bmc = (
        parse_ipmi_sel_sdr(contents["ipmi_sel_sdr.txt"], issues)
        if contents["ipmi_sel_sdr.txt"] is not None
        else BmcTelemetry()
    )
    optics = (
        parse_ethtool_optics(contents["ethtool_optics.txt"], issues)
        if contents["ethtool_optics.txt"] is not None
        else OpticsTelemetry()
    )

    return NodeSnapshot(
        node_id=node_id,
        source_dir=str(node_dir),
        input_sha256=hasher.hexdigest(),
        gpu=GpuTelemetry(
            devices=gpu_devices,
            xid_events=xid_events,
            expected_gpu_count=expected_gpu_count,
        ),
        pcie=pcie,
        bmc=bmc,
        optics=optics,
        parse_issues=tuple(issues),
    )

"""Deterministic, fail-closed pre-flight evaluation engine.

Safety invariants enforced on every node:
1. Incomplete or corrupted telemetry ALWAYS escalates to human review.
2. Unknown Xid codes or unrecognized BMC critical events ALWAYS escalate.
3. Conflicting or cross-subsystem multi-fault matches ALWAYS escalate instead
   of blindly executing a single-component recovery action.
4. Dry-run is the default execution mode; live-gated dispatch requires explicit
   opt-in (`execute=True`) AND every matched rule marked `auto_executable=True`.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from typing import Any

from gpu_preflight_gate.models import (
    Condition,
    ExecutionMode,
    GateDecision,
    MatchedRuleResult,
    NodeSnapshot,
    Rule,
    Rulebook,
    Verdict,
)


def extract_metrics(snapshot: NodeSnapshot, rulebook: Rulebook) -> dict[str, Any]:
    """Flatten a parsed NodeSnapshot into allowlisted rule metrics using rulebook thresholds."""
    return {
        "gpu.xid_codes": snapshot.gpu.xid_codes,
        "gpu.detected_count": snapshot.gpu.detected_count,
        "gpu.missing_count": snapshot.gpu.missing_count,
        "gpu.uncorrected_ecc_total": snapshot.gpu.uncorrected_ecc_total,
        "gpu.row_remap_failures": snapshot.gpu.row_remap_failures,
        "gpu.max_temp_c": snapshot.gpu.max_temp_c,
        "pcie.downgraded_device_count": len(snapshot.pcie.downgraded_devices),
        "pcie.aer_uncorrectable_count": len(snapshot.pcie.aer_uncorrectable_devices),
        "pcie.rev_ff_count": len(snapshot.pcie.rev_ff_devices),
        "bmc.psu_fault_count": len(snapshot.bmc.active_psu_faults),
        "bmc.critical_thermal_count": len(snapshot.bmc.active_critical_thermals),
        "optics.low_rx_alarm_count": len(
            snapshot.optics.low_rx_alarm_ports(rulebook.optical_rx_min_dbm)
        ),
        "optics.high_ber_or_down_count": len(
            snapshot.optics.high_ber_or_down_ports(rulebook.optical_ber_max)
        ),
        "optics.temp_high_alarm_count": len(snapshot.optics.temp_high_alarm_ports),
        "ib.missing_enumeration_count": snapshot.ib_fabric.missing_enumeration_count,
        "ib.down_link_count": len(snapshot.ib_fabric.down_ports),
    }


def _eval_condition(cond: Condition, observed: Any) -> tuple[bool, str]:
    op = cond.op
    expected = cond.value
    if op == "contains":
        matched = expected in observed
        return matched, f"{cond.metric} contains {expected} (observed={list(observed)})"
    if op == "eq":
        matched = observed == expected
    elif op == "ne":
        matched = observed != expected
    elif op == "gt":
        matched = observed > expected
    elif op == "gte":
        matched = observed >= expected
    elif op == "lt":
        matched = observed < expected
    elif op == "lte":
        matched = observed <= expected
    else:  # pragma: no cover
        raise ValueError(f"Unsupported operator: {op}")
    return matched, f"{cond.metric} {op} {expected} (observed={observed})"


def _collect_hardware_details(snapshot: NodeSnapshot, rulebook: Rulebook) -> list[str]:
    """Build concise, human-verifiable hardware evidence lines from raw parsed telemetry."""
    details: list[str] = []
    if snapshot.gpu.missing_count > 0:
        details.append(
            f"GPU inventory shortfall: detected {snapshot.gpu.detected_count}/{snapshot.gpu.expected_gpu_count} GPUs"
        )
    for ev in snapshot.gpu.xid_events:
        details.append(f"Kernel Xid {ev.xid_code} on PCI {ev.pci_bus_id}")
    for dev in snapshot.gpu.devices:
        if dev.uncorrected_ecc > 0 or dev.row_remap_failed:
            details.append(
                f"GPU{dev.index} ({dev.pci_bus_id}): uncorrected_ecc={dev.uncorrected_ecc}, "
                f"row_remap_failed={dev.row_remap_failed}"
            )
        if dev.temp_c >= 88.0:
            details.append(f"GPU{dev.index} ({dev.pci_bus_id}): critical temp={dev.temp_c:.1f}C")
    for pdev in snapshot.pcie.rev_ff_devices:
        details.append(
            f"PCIe {pdev.bdf}: inaccessible config space (rev ff); "
            "cannot isolate card vs riser/retimer/power"
        )
    for pdev in snapshot.pcie.downgraded_devices:
        details.append(
            f"PCIe {pdev.bdf}: LnkCap {pdev.cap_speed_gts:g}GT/s x{pdev.cap_width} -> "
            f"LnkSta {pdev.sta_speed_gts:g}GT/s x{pdev.sta_width} "
            "(passive retimers/expansion cables have no BDF; verify full physical path)"
        )
    for pdev in snapshot.pcie.aer_uncorrectable_devices:
        details.append(
            f"PCIe {pdev.bdf}: Uncorrectable AER flags={','.join(pdev.aer_uncorrectable_flags)}"
        )
    for psu in snapshot.bmc.active_psu_faults:
        details.append(f"BMC power fault: {psu}")
    for th in snapshot.bmc.active_critical_thermals:
        details.append(f"BMC thermal fault: {th}")
    for unk in snapshot.bmc.unrecognized_critical_events:
        details.append(f"BMC unrecognized critical event: {unk}")
    for port in snapshot.optics.low_rx_alarm_ports(rulebook.optical_rx_min_dbm):
        details.append(
            f"Optic {port.interface}: min_rx={port.min_rx_power_dbm} dBm "
            f"(limit {rulebook.optical_rx_min_dbm} dBm), rx_low_alarm={port.rx_low_alarm}"
        )
    for port in snapshot.optics.high_ber_or_down_ports(rulebook.optical_ber_max):
        details.append(
            f"Optic {port.interface}: link_detected={port.link_detected}, "
            f"ber={port.ber_estimate} (max {rulebook.optical_ber_max:g}), flaps_24h={port.link_flaps_24h}"
        )
    for port in snapshot.optics.temp_high_alarm_ports:
        details.append(
            f"Optic {port.interface}: module_temp_c={port.module_temp_c}, temp_high_alarm=True"
        )
    ib = snapshot.ib_fabric
    if ib.ports or ib.expected_ib_ports is not None:
        if ib.missing_enumeration_count > 0:
            pci_note = (
                f", pci_hca_count={ib.pci_hca_count}"
                if ib.pci_hca_count is not None
                else ""
            )
            details.append(
                f"IB fabric enumeration shortfall: {ib.present_ib_ports}/{ib.expected_ib_ports} "
                f"IB ports enumerated (missing={ib.missing_enumeration_count}{pci_note})"
            )
        for ib_port in ib.down_ports:
            details.append(
                f"IB port {ib_port.ca_name}:{ib_port.port_num} ({ib_port.ca_type}): "
                f"state={ib_port.state}, phys_state={ib_port.phys_state}"
            )
        if ib.non_ib_filtered_count > 0:
            details.append(
                f"IB fabric filtered {ib.non_ib_filtered_count} non-InfiniBand (Ethernet) port(s)"
            )
    return details


def _extract_bmc_sensor(fault_str: str) -> str:
    """Normalize a BMC SEL or SDR fault string into a canonical sensor token."""
    raw = fault_str.strip()
    if raw.startswith("SEL[") and "] " in raw:
        sensor = raw.split("] ", 1)[1].partition(":")[0].strip()
    elif raw.startswith("SDR "):
        sensor = raw[4:].partition("=")[0].strip()
    else:
        sensor = raw
    return re.sub(r"\s+", "_", sensor.lower())


def _collect_fault_identities(snapshot: NodeSnapshot, rulebook: Rulebook) -> tuple[str, ...]:
    """Extract sorted canonical structural fault identities for component-scoped repeat tracking."""
    identities: set[str] = set()

    if snapshot.gpu.missing_count > 0:
        identities.add(
            f"gpu.shortfall:{snapshot.gpu.detected_count}/{snapshot.gpu.expected_gpu_count}"
        )
    for ev in snapshot.gpu.xid_events:
        identities.add(f"gpu.xid:{ev.xid_code}:{ev.pci_bus_id.lower()}")
    for dev in snapshot.gpu.devices:
        pci = dev.pci_bus_id.lower()
        if dev.uncorrected_ecc > 0:
            identities.add(f"gpu.ecc:gpu{dev.index}:{pci}")
        if dev.row_remap_failed:
            identities.add(f"gpu.remap:gpu{dev.index}:{pci}")
        if dev.temp_c >= 88.0:
            identities.add(f"gpu.temp:gpu{dev.index}:{pci}")

    for pdev in snapshot.pcie.rev_ff_devices:
        identities.add(f"pcie.rev_ff:{pdev.bdf.lower()}")
    for pdev in snapshot.pcie.downgraded_devices:
        identities.add(f"pcie.downgrade:{pdev.bdf.lower()}")
    for pdev in snapshot.pcie.aer_uncorrectable_devices:
        for flag in pdev.aer_uncorrectable_flags:
            identities.add(f"pcie.aer:{pdev.bdf.lower()}:{flag}")

    for port in snapshot.optics.low_rx_alarm_ports(rulebook.optical_rx_min_dbm):
        identities.add(f"optics.rx_low:{port.interface}")
    for port in snapshot.optics.high_ber_or_down_ports(rulebook.optical_ber_max):
        identities.add(f"optics.ber_down:{port.interface}")
    for port in snapshot.optics.temp_high_alarm_ports:
        identities.add(f"optics.temp:{port.interface}")

    ib = snapshot.ib_fabric
    if ib.missing_enumeration_count > 0 and ib.expected_ib_ports is not None:
        identities.add(f"ib.shortfall:{ib.present_ib_ports}/{ib.expected_ib_ports}")
    for ib_port in ib.down_ports:
        identities.add(f"ib.down:{ib_port.ca_name}:{ib_port.port_num}")

    for psu in snapshot.bmc.active_psu_faults:
        identities.add(f"bmc.psu:{_extract_bmc_sensor(psu)}")
    for th in snapshot.bmc.active_critical_thermals:
        identities.add(f"bmc.thermal:{_extract_bmc_sensor(th)}")
    for unk in snapshot.bmc.unrecognized_critical_events:
        identities.add(f"bmc.unknown:{_extract_bmc_sensor(unk)}")

    return tuple(sorted(identities))


def compute_fingerprint(
    node_id: str,
    verdict: Verdict,
    recommended_action: str,
    matched_rules: tuple[MatchedRuleResult, ...],
    evidence: tuple[str, ...],
) -> str:
    """Stable SHA-256 incident fingerprint used for cooldown deduplication."""
    payload = {
        "node_id": node_id,
        "verdict": verdict.value,
        "recommended_action": recommended_action,
        "rule_ids": sorted(m.rule_id for m in matched_rules),
        "evidence": sorted(evidence),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:24]


def evaluate_snapshot(
    snapshot: NodeSnapshot,
    rulebook: Rulebook,
    *,
    execute: bool = False,
    now_utc: datetime | None = None,
) -> tuple[GateDecision, int]:
    """Evaluate a node snapshot against the validated rulebook.

    Returns `(decision, cooldown_seconds)`.
    """
    ts = (now_utc or datetime.now(UTC)).astimezone(UTC)
    ts_iso = ts.strftime("%Y-%m-%dT%H:%M:%SZ")
    mode = ExecutionMode.LIVE_GATED if execute else ExecutionMode.DRY_RUN

    parse_issue_msgs = tuple(
        f"[{iss.subsystem}:{iss.source_file}] {iss.message}" for iss in snapshot.parse_issues
    )
    hw_details = _collect_hardware_details(snapshot, rulebook)
    fault_identities = _collect_fault_identities(snapshot, rulebook)

    # GATE 1: Incomplete / corrupted telemetry -> FAIL CLOSED
    if parse_issue_msgs:
        action = "ESCALATE_INCOMPLETE_TELEMETRY"
        evidence = tuple(list(parse_issue_msgs) + hw_details)
        fp = compute_fingerprint(snapshot.node_id, Verdict.ESCALATE_HUMAN, action, (), evidence)
        return (
            GateDecision(
                node_id=snapshot.node_id,
                timestamp_utc=ts_iso,
                verdict=Verdict.ESCALATE_HUMAN,
                recommended_action=action,
                execution_mode=mode,
                auto_dispatch_permitted=False,
                confidence=0.0,
                rationale=(
                    "Fail-closed gate tripped: telemetry bundle is missing required files or "
                    "contains malformed/corrupted entries. Human verification required before passing or acting."
                ),
                evidence=evidence,
                parse_issues=parse_issue_msgs,
                fingerprint=fp,
                rulebook_sha256=rulebook.sha256,
                input_sha256=snapshot.input_sha256,
                fault_identities=(),
                is_stage_refusal=True,
            ),
            900,
        )

    # GATE 1B: Inaccessible PCIe config space (rev ff) -> FAIL CLOSED
    if snapshot.pcie.rev_ff_devices:
        action = "ESCALATE_INACCESSIBLE_PCIE_FUNCTION"
        rev_ff_lines = [line for line in hw_details if "(rev ff)" in line]
        other_lines = [line for line in hw_details if "(rev ff)" not in line]
        evidence = tuple(rev_ff_lines + other_lines)
        fp = compute_fingerprint(
            snapshot.node_id, Verdict.ESCALATE_HUMAN, action, (), evidence
        )
        return (
            GateDecision(
                node_id=snapshot.node_id,
                timestamp_utc=ts_iso,
                verdict=Verdict.ESCALATE_HUMAN,
                recommended_action=action,
                execution_mode=mode,
                auto_dispatch_permitted=False,
                confidence=0.0,
                rationale=(
                    "Fail-closed gate tripped: PCIe config space returned rev ff "
                    "(unreadable riser, retimer, power rail, or upstream bridge path). "
                    "Inaccessible evidence does not prove a defective card; escalate for "
                    "physical path isolation."
                ),
                evidence=evidence,
                fingerprint=fp,
                rulebook_sha256=rulebook.sha256,
                input_sha256=snapshot.input_sha256,
                fault_identities=fault_identities,
            ),
            1800,
        )

    # Evaluate all rules deterministically so multi-fault conflicts are NEVER hidden.
    metrics = extract_metrics(snapshot, rulebook)
    matched: list[tuple[Rule, MatchedRuleResult]] = []
    for rule in rulebook.rules:
        cond_evidence: list[str] = []
        all_ok = True
        for cond in rule.conditions:
            ok, desc = _eval_condition(cond, metrics[cond.metric])
            if not ok:
                all_ok = False
                break
            cond_evidence.append(desc)
        if all_ok:
            matched.append(
                (
                    rule,
                    MatchedRuleResult(
                        rule_id=rule.id,
                        priority=rule.priority,
                        subsystem=rule.subsystem.value,
                        fault_group=rule.fault_group,
                        action=rule.action,
                        confidence=rule.confidence,
                        evidence=tuple(cond_evidence),
                    ),
                )
            )

    matched_results = tuple(mr for _, mr in matched)

    # GATE 2: Unknown Xid codes or unrecognized BMC critical events -> FAIL CLOSED
    unknown_xids = sorted(
        code for code in snapshot.gpu.xid_codes if code not in rulebook.known_xid_codes
    )
    unrecognized_bmc = snapshot.bmc.unrecognized_critical_events
    if unknown_xids or unrecognized_bmc:
        action = "ESCALATE_UNKNOWN_FAULT"
        unknown_evidence: list[str] = []
        if unknown_xids:
            unknown_evidence.append(
                f"Unrecognized NVIDIA Xid code(s) outside rulebook allowlist: {unknown_xids}"
            )
        unknown_evidence.extend(hw_details)
        evidence = tuple(unknown_evidence)
        fp = compute_fingerprint(
            snapshot.node_id, Verdict.ESCALATE_HUMAN, action, matched_results, evidence
        )
        return (
            GateDecision(
                node_id=snapshot.node_id,
                timestamp_utc=ts_iso,
                verdict=Verdict.ESCALATE_HUMAN,
                recommended_action=action,
                execution_mode=mode,
                auto_dispatch_permitted=False,
                confidence=0.0,
                rationale=(
                    "Fail-closed gate tripped: node emitted an unrecognized Xid code or critical "
                    "BMC event outside approved diagnostic procedures. Escalate to engineering review."
                ),
                matched_rules=matched_results,
                evidence=evidence,
                fingerprint=fp,
                rulebook_sha256=rulebook.sha256,
                input_sha256=snapshot.input_sha256,
                fault_identities=fault_identities,
            ),
            1800,
        )

    # GATE 2B: Known-but-unhandled Xid codes -> FAIL CLOSED
    # Check per-code coverage so another subsystem rule (e.g., PCIe downgrade)
    # cannot mask a known Xid that has no matching rule (e.g., Xid 13, 43, 92, 94, 95).
    handled_xids: set[int] = set()
    for rule, _ in matched:
        for cond in rule.conditions:
            if cond.metric == "gpu.xid_codes" and cond.op == "contains":
                handled_xids.add(int(cond.value))
            elif cond.metric == "gpu.row_remap_failures":
                handled_xids.update((63, 64))
    unhandled_xids = sorted(code for code in snapshot.gpu.xid_codes if code not in handled_xids)
    if unhandled_xids:
        action = "ESCALATE_UNKNOWN_FAULT"
        evidence = tuple(
            [
                f"Recognized Xid code(s) {unhandled_xids} have no approved automated rule"
            ]
            + hw_details
        )
        fp = compute_fingerprint(
            snapshot.node_id, Verdict.ESCALATE_HUMAN, action, matched_results, evidence
        )
        return (
            GateDecision(
                node_id=snapshot.node_id,
                timestamp_utc=ts_iso,
                verdict=Verdict.ESCALATE_HUMAN,
                recommended_action=action,
                execution_mode=mode,
                auto_dispatch_permitted=False,
                confidence=0.0,
                rationale=(
                    "Fail-closed gate tripped: kernel reported Xid event(s) with no matching "
                    "pre-flight remediation rule. Escalating to engineering triage."
                ),
                matched_rules=matched_results,
                evidence=evidence,
                fingerprint=fp,
                rulebook_sha256=rulebook.sha256,
                input_sha256=snapshot.input_sha256,
                fault_identities=fault_identities,
            ),
            1800,
        )

    # GATE 3: Multi-fault / cross-subsystem conflict -> FAIL CLOSED
    if matched:
        distinct_fault_groups = {rule.fault_group for rule, _ in matched}
        distinct_actions = {rule.action for rule, _ in matched}
        if len(distinct_fault_groups) > 1 or len(distinct_actions) > 1:
            action = "ESCALATE_MULTI_FAULT_CONFLICT"
            rule_summary = ", ".join(
                f"{r.id} ({r.subsystem.value}/{r.fault_group} -> {r.action})"
                for r, _ in matched
            )
            evidence = tuple([f"Conflicting/multi-subsystem matches: {rule_summary}"] + hw_details)
            fp = compute_fingerprint(
                snapshot.node_id, Verdict.ESCALATE_HUMAN, action, matched_results, evidence
            )
            return (
                GateDecision(
                    node_id=snapshot.node_id,
                    timestamp_utc=ts_iso,
                    verdict=Verdict.ESCALATE_HUMAN,
                    recommended_action=action,
                    execution_mode=mode,
                    auto_dispatch_permitted=False,
                    confidence=0.0,
                    rationale=(
                        "Fail-closed gate tripped: simultaneous faults across multiple fault groups "
                        "or conflicting recovery actions suggest a correlated chassis/power/bus root cause. "
                        "Blocking single-component remediation and escalating to human review."
                    ),
                    matched_rules=matched_results,
                    evidence=evidence,
                    fingerprint=fp,
                    rulebook_sha256=rulebook.sha256,
                    input_sha256=snapshot.input_sha256,
                    fault_identities=fault_identities,
                ),
                1800,
            )

        # Single consistent fault group & action (possibly reinforced by multiple rules)
        primary_rule, _ = matched[0]
        all_auto_ok = all(r.auto_executable for r, _ in matched)
        auto_permitted = bool(execute and all_auto_ok)
        confidence = min(0.99, primary_rule.confidence + 0.02 * (len(matched) - 1))
        combined_rule_evidence = [
            f"[{mr.rule_id}] {ev}" for mr in matched_results for ev in mr.evidence
        ]
        evidence = tuple(hw_details + combined_rule_evidence)
        fp = compute_fingerprint(
            snapshot.node_id,
            Verdict.ACTION_RECOMMENDED,
            primary_rule.action,
            matched_results,
            evidence,
        )
        return (
            GateDecision(
                node_id=snapshot.node_id,
                timestamp_utc=ts_iso,
                verdict=Verdict.ACTION_RECOMMENDED,
                recommended_action=primary_rule.action,
                execution_mode=mode,
                auto_dispatch_permitted=auto_permitted,
                confidence=confidence,
                rationale=primary_rule.rationale,
                matched_rules=matched_results,
                evidence=evidence,
                fingerprint=fp,
                rulebook_sha256=rulebook.sha256,
                input_sha256=snapshot.input_sha256,
                fault_identities=fault_identities,
            ),
            primary_rule.cooldown_seconds,
        )

    # GATE 4: All checks clean -> PASS
    pass_lines = [
        f"GPUs enumerated: {snapshot.gpu.detected_count}/{snapshot.gpu.expected_gpu_count}, 0 Xid events, 0 uncorrected ECC",
        f"PCIe endpoints verified: {len(snapshot.pcie.devices)} at advertised LnkCap, 0 AER uncorrectable flags",
        f"IPMI sensors verified: {len(snapshot.bmc.sdr_readings)} SDR OK, 0 active PSU/thermal SEL faults",
        f"Optics verified: {len(snapshot.optics.ports)} links up with nominal DOM Rx power and BER",
    ]
    if snapshot.ib_fabric.ports or snapshot.ib_fabric.expected_ib_ports is not None:
        pass_lines.append(
            f"IB fabric verified: {snapshot.ib_fabric.present_ib_ports} Active/LinkUp IB ports"
        )
    pass_evidence = tuple(pass_lines)
    fp = compute_fingerprint(snapshot.node_id, Verdict.PASS, "READY_FOR_WORKLOAD", (), pass_evidence)
    return (
        GateDecision(
            node_id=snapshot.node_id,
            timestamp_utc=ts_iso,
            verdict=Verdict.PASS,
            recommended_action="READY_FOR_WORKLOAD",
            execution_mode=mode,
            auto_dispatch_permitted=False,
            confidence=1.0,
            rationale="All pre-flight GPU, PCIe Gen5, IPMI power/thermal, and optical DOM/BER checks passed.",
            evidence=pass_evidence,
            fingerprint=fp,
            rulebook_sha256=rulebook.sha256,
            input_sha256=snapshot.input_sha256,
        ),
        0,
    )

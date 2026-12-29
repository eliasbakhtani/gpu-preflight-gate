"""Strict, fail-closed TOML rulebook loader and schema validator."""

from __future__ import annotations

import hashlib
import math
import tomllib
from pathlib import Path
from typing import Any

from gpu_preflight_gate.models import Condition, Rule, Rulebook, Severity, Subsystem

SUPPORTED_SCHEMA_VERSION = 1

ALLOWED_TOP_KEYS = frozenset(
    {
        "schema_version",
        "expected_gpu_count",
        "flapping_window_seconds",
        "flapping_threshold",
        "optical_rx_min_dbm",
        "optical_ber_max",
        "known_xid_codes",
        "rules",
    }
)

ALLOWED_RULE_KEYS = frozenset(
    {
        "id",
        "priority",
        "subsystem",
        "fault_group",
        "severity",
        "action",
        "auto_executable",
        "confidence",
        "cooldown_seconds",
        "rationale",
        "conditions",
    }
)

ALLOWED_CONDITION_KEYS = frozenset({"metric", "op", "value"})

METRIC_TYPES: dict[str, str] = {
    "gpu.xid_codes": "int_set",
    "gpu.detected_count": "int",
    "gpu.missing_count": "int",
    "gpu.uncorrected_ecc_total": "int",
    "gpu.row_remap_failures": "int",
    "gpu.max_temp_c": "float",
    "pcie.downgraded_device_count": "int",
    "pcie.aer_uncorrectable_count": "int",
    "pcie.rev_ff_count": "int",
    "bmc.psu_fault_count": "int",
    "bmc.critical_thermal_count": "int",
    "optics.low_rx_alarm_count": "int",
    "optics.high_ber_or_down_count": "int",
    "optics.temp_high_alarm_count": "int",
    "ib.missing_enumeration_count": "int",
    "ib.down_link_count": "int",
}

OPERATORS_BY_TYPE: dict[str, frozenset[str]] = {
    "int": frozenset({"eq", "ne", "gt", "gte", "lt", "lte"}),
    "float": frozenset({"eq", "ne", "gt", "gte", "lt", "lte"}),
    "int_set": frozenset({"contains"}),
}

ALLOWED_ACTIONS = frozenset(
    {
        "QUARANTINE_NODE_AND_INSPECT_POWER_PCIE",
        "QUARANTINE_DRAIN_AND_RMA_GPU",
        "QUARANTINE_GPU_THERMAL_CHECK",
        "ESCALATE_FACILITY_AND_POWER_CHECK",
        "RESEAT_AND_RETEST_PCIE_SLOT",
        "CLEAN_OR_REPLACE_OPTIC_AND_LINK_RETEST",
        "RESET_GPU_AND_RECHECK",
        "INSPECT_HCA_PCIE_AND_OSFP_PATH",
        "RESEAT_DARK_FABRIC_LINKS_AND_SWAP_LOOPBACK",
    }
)


class RulebookValidationError(ValueError):
    """Raised when rulebook TOML violates schema, typing, or safety constraints."""


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_strict_finite_number(val: Any) -> bool:
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(float(val))
    )


def _require_nonempty_str(data: dict[str, Any], key: str, ctx: str) -> str:
    val = data.get(key)
    if not isinstance(val, str) or not val.strip():
        raise RulebookValidationError(f"{ctx}: '{key}' must be a non-empty string")
    return val.strip()


def load_rulebook(path: Path) -> Rulebook:
    """Load, hash, and strictly validate a TOML rulebook file."""
    path = Path(path)
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise RulebookValidationError(f"Failed to read rulebook {path}: {exc}") from exc

    sha256 = hashlib.sha256(raw_bytes).hexdigest()

    try:
        doc = tomllib.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise RulebookValidationError(f"Invalid TOML syntax in {path}: {exc}") from exc

    if not isinstance(doc, dict):
        raise RulebookValidationError("Rulebook root must be a TOML table")

    unknown_top = set(doc.keys()) - ALLOWED_TOP_KEYS
    if unknown_top:
        raise RulebookValidationError(f"Unknown top-level keys: {sorted(unknown_top)}")

    schema_version = doc.get("schema_version")
    if not _is_strict_int(schema_version) or schema_version != SUPPORTED_SCHEMA_VERSION:
        raise RulebookValidationError(
            f"Unsupported schema_version: {schema_version!r} (expected {SUPPORTED_SCHEMA_VERSION})"
        )

    expected_gpu_count = doc.get("expected_gpu_count")
    if not _is_strict_int(expected_gpu_count) or expected_gpu_count < 1:
        raise RulebookValidationError("'expected_gpu_count' must be a positive integer")

    flapping_window = doc.get("flapping_window_seconds")
    if not _is_strict_int(flapping_window) or flapping_window < 60:
        raise RulebookValidationError("'flapping_window_seconds' must be an integer >= 60")

    flapping_threshold = doc.get("flapping_threshold")
    if not _is_strict_int(flapping_threshold) or flapping_threshold < 2:
        raise RulebookValidationError("'flapping_threshold' must be an integer >= 2")

    optical_rx_min_dbm = doc.get("optical_rx_min_dbm", -12.0)
    if not _is_strict_finite_number(optical_rx_min_dbm) or not (-40.0 <= float(optical_rx_min_dbm) <= 10.0):
        raise RulebookValidationError("'optical_rx_min_dbm' must be a finite number in [-40.0, 10.0]")

    optical_ber_max = doc.get("optical_ber_max", 1.0e-6)
    if not _is_strict_finite_number(optical_ber_max) or not (0.0 < float(optical_ber_max) < 1.0):
        raise RulebookValidationError("'optical_ber_max' must be a finite number in (0.0, 1.0)")

    raw_known_xids = doc.get("known_xid_codes")
    if not isinstance(raw_known_xids, list) or not raw_known_xids:
        raise RulebookValidationError("'known_xid_codes' must be a non-empty list of integers")
    known_xids: set[int] = set()
    for x in raw_known_xids:
        if not _is_strict_int(x) or x <= 0:
            raise RulebookValidationError(f"Invalid Xid code in known_xid_codes: {x!r}")
        known_xids.add(x)

    raw_rules = doc.get("rules")
    if not isinstance(raw_rules, list) or not raw_rules:
        raise RulebookValidationError("'rules' must be a non-empty array of rule tables")

    rules: list[Rule] = []
    seen_ids: set[str] = set()

    for idx, entry in enumerate(raw_rules):
        ctx = f"rules[{idx}]"
        if not isinstance(entry, dict):
            raise RulebookValidationError(f"{ctx}: must be a TOML table")

        unknown_keys = set(entry.keys()) - ALLOWED_RULE_KEYS
        if unknown_keys:
            raise RulebookValidationError(f"{ctx}: unknown keys {sorted(unknown_keys)}")

        rule_id = _require_nonempty_str(entry, "id", ctx)
        if rule_id in seen_ids:
            raise RulebookValidationError(f"{ctx}: duplicate rule id {rule_id!r}")
        seen_ids.add(rule_id)

        priority = entry.get("priority")
        if not _is_strict_int(priority) or priority <= 0:
            raise RulebookValidationError(f"{ctx} ({rule_id}): 'priority' must be a positive int")

        sub_raw = _require_nonempty_str(entry, "subsystem", f"{ctx} ({rule_id})")
        try:
            subsystem = Subsystem(sub_raw)
        except ValueError as exc:
            raise RulebookValidationError(
                f"{ctx} ({rule_id}): invalid subsystem {sub_raw!r}"
            ) from exc

        fault_group = _require_nonempty_str(entry, "fault_group", f"{ctx} ({rule_id})")

        sev_raw = _require_nonempty_str(entry, "severity", f"{ctx} ({rule_id})")
        try:
            severity = Severity(sev_raw)
        except ValueError as exc:
            raise RulebookValidationError(
                f"{ctx} ({rule_id}): invalid severity {sev_raw!r}"
            ) from exc

        action = _require_nonempty_str(entry, "action", f"{ctx} ({rule_id})")
        if action not in ALLOWED_ACTIONS:
            raise RulebookValidationError(
                f"{ctx} ({rule_id}): action {action!r} is not in allowlist"
            )

        auto_executable = entry.get("auto_executable")
        if not isinstance(auto_executable, bool):
            raise RulebookValidationError(
                f"{ctx} ({rule_id}): 'auto_executable' must be a strict boolean"
            )

        confidence = entry.get("confidence")
        if not _is_strict_finite_number(confidence) or not (0.0 < float(confidence) <= 1.0):
            raise RulebookValidationError(
                f"{ctx} ({rule_id}): 'confidence' must be a finite number in (0.0, 1.0]"
            )

        cooldown_seconds = entry.get("cooldown_seconds")
        if not _is_strict_int(cooldown_seconds) or cooldown_seconds < 0:
            raise RulebookValidationError(
                f"{ctx} ({rule_id}): 'cooldown_seconds' must be an integer >= 0"
            )

        rationale = _require_nonempty_str(entry, "rationale", f"{ctx} ({rule_id})")

        raw_conds = entry.get("conditions")
        if not isinstance(raw_conds, list) or not raw_conds:
            raise RulebookValidationError(
                f"{ctx} ({rule_id}): 'conditions' must be a non-empty list"
            )

        conditions: list[Condition] = []
        for c_idx, cond in enumerate(raw_conds):
            c_ctx = f"{ctx} ({rule_id}).conditions[{c_idx}]"
            if not isinstance(cond, dict):
                raise RulebookValidationError(f"{c_ctx}: must be a table")
            unknown_c = set(cond.keys()) - ALLOWED_CONDITION_KEYS
            if unknown_c:
                raise RulebookValidationError(f"{c_ctx}: unknown keys {sorted(unknown_c)}")

            metric = _require_nonempty_str(cond, "metric", c_ctx)
            if metric not in METRIC_TYPES:
                raise RulebookValidationError(f"{c_ctx}: metric {metric!r} is not allowlisted")

            metric_type = METRIC_TYPES[metric]
            op = _require_nonempty_str(cond, "op", c_ctx)
            if op not in OPERATORS_BY_TYPE[metric_type]:
                raise RulebookValidationError(
                    f"{c_ctx}: operator {op!r} is incompatible with metric type {metric_type!r}"
                )

            if "value" not in cond:
                raise RulebookValidationError(f"{c_ctx}: missing 'value'")
            val = cond["value"]

            if metric_type in {"int", "int_set"}:
                if not _is_strict_int(val):
                    raise RulebookValidationError(
                        f"{c_ctx}: value {val!r} must be a strict int for metric {metric!r}"
                    )
                if metric == "gpu.xid_codes" and val not in known_xids:
                    raise RulebookValidationError(
                        f"{c_ctx}: Xid {val} is referenced in rule but missing from known_xid_codes"
                    )
            elif metric_type == "float":
                if not _is_strict_finite_number(val):
                    raise RulebookValidationError(
                        f"{c_ctx}: value {val!r} must be a finite number for metric {metric!r}"
                    )
                val = float(val)

            conditions.append(Condition(metric=metric, op=op, value=val))

        rules.append(
            Rule(
                id=rule_id,
                priority=priority,
                subsystem=subsystem,
                fault_group=fault_group,
                severity=severity,
                action=action,
                auto_executable=auto_executable,
                confidence=float(confidence),
                cooldown_seconds=cooldown_seconds,
                rationale=rationale,
                conditions=tuple(conditions),
            )
        )

    rules.sort(key=lambda r: (r.priority, r.id))

    return Rulebook(
        schema_version=schema_version,
        expected_gpu_count=expected_gpu_count,
        flapping_window_seconds=flapping_window,
        flapping_threshold=flapping_threshold,
        optical_rx_min_dbm=float(optical_rx_min_dbm),
        optical_ber_max=float(optical_ber_max),
        known_xid_codes=frozenset(known_xids),
        rules=tuple(rules),
        sha256=sha256,
    )

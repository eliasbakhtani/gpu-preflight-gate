"""Structured JSON and human-readable terminal table formatters."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from gpu_preflight_gate.models import GateDecision, Verdict


def _pad_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt_row(cells: Sequence[str]) -> str:
        return " | ".join(cells[i].ljust(widths[i]) for i in range(len(headers)))

    sep = "-+-".join("-" * w for w in widths)
    lines = [fmt_row(headers), sep]
    for row in rows:
        lines.append(fmt_row(row))
    return "\n".join(lines)


def format_decisions_json(decisions: Sequence[GateDecision]) -> str:
    """Serialize gate decisions and summary counts as stable pretty JSON."""
    counts = {
        Verdict.PASS.value: sum(1 for d in decisions if d.verdict == Verdict.PASS),
        Verdict.ACTION_RECOMMENDED.value: sum(
            1 for d in decisions if d.verdict == Verdict.ACTION_RECOMMENDED
        ),
        Verdict.ESCALATE_HUMAN.value: sum(
            1 for d in decisions if d.verdict == Verdict.ESCALATE_HUMAN
        ),
        "SUPPRESSED_BY_COOLDOWN": sum(1 for d in decisions if d.suppressed_by_cooldown),
        "FLAPPING_TRIPPED": sum(1 for d in decisions if d.flapping_tripped),
        "CLOCK_SKEW_DETECTED": sum(1 for d in decisions if d.clock_skew_detected),
    }
    payload = {
        "summary": {
            "total_nodes": len(decisions),
            **counts,
        },
        "decisions": [d.to_dict() for d in decisions],
    }
    return json.dumps(payload, indent=2)


def format_decisions_table(decisions: Sequence[GateDecision]) -> str:
    """Render concise terminal report with summary table and key evidence lines."""
    headers = ("NODE", "VERDICT", "RECOMMENDED ACTION", "CONF", "GATE FLAGS", "TOP SIGNAL")
    rows: list[tuple[str, str, str, str, str, str]] = []
    for d in decisions:
        flags: list[str] = [d.execution_mode.value]
        if d.auto_dispatch_permitted:
            flags.append("AUTO_OK")
        if d.suppressed_by_cooldown:
            flags.append(f"COOLDOWN({d.cooldown_remaining_seconds}s)")
        if d.flapping_tripped:
            flags.append(f"FLAP({d.flapping_count_in_window})")
        if d.consecutive_repeat_count >= 2:
            flags.append(f"REPEAT({d.consecutive_repeat_count})")
        if d.clock_skew_detected:
            flags.append("CLOCK_SKEW")
        top_sig = d.evidence[0] if d.evidence else "-"
        if len(top_sig) > 68:
            top_sig = top_sig[:65] + "..."
        rows.append(
            (
                d.node_id,
                d.verdict.value,
                d.recommended_action,
                f"{d.confidence:.2f}",
                ",".join(flags),
                top_sig,
            )
        )

    pass_n = sum(1 for d in decisions if d.verdict == Verdict.PASS)
    act_n = sum(1 for d in decisions if d.verdict == Verdict.ACTION_RECOMMENDED)
    esc_n = sum(1 for d in decisions if d.verdict == Verdict.ESCALATE_HUMAN)
    sup_n = sum(1 for d in decisions if d.suppressed_by_cooldown)

    banner = (
        f"GPU PRE-FLIGHT GATE REPORT | Nodes: {len(decisions)} | "
        f"PASS: {pass_n} | ACTION: {act_n} | ESCALATE_HUMAN: {esc_n} | "
        f"COOLDOWN_SUPPRESSED: {sup_n}"
    )
    return f"{banner}\n{'=' * len(banner)}\n{_pad_table(headers, rows)}"


def format_history_table(records: Sequence[dict[str, Any]]) -> str:
    """Render SQLite audit history rows as a compact table."""
    if not records:
        return "No evaluation records in audit store."
    headers = ("ID", "TIMESTAMP_UTC", "NODE", "MODE", "VERDICT", "ACTION", "SUPP", "FLAP")
    rows = [
        (
            str(r["id"]),
            str(r["timestamp_utc"]),
            str(r["node_id"]),
            str(r["execution_mode"]),
            str(r["verdict"]),
            str(r["recommended_action"]),
            "yes" if r["suppressed_by_cooldown"] else "no",
            "yes" if r["flapping_tripped"] else "no",
        )
        for r in records
    ]
    return _pad_table(headers, rows)

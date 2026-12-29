"""SQLite WAL cooldown, deduplication, flapping circuit-breaker, and audit log.

Concurrency & reliability guarantees:
- Configures WAL journal mode (`PRAGMA journal_mode=WAL`), `busy_timeout=5000`,
  `synchronous=NORMAL`, and `foreign_keys=ON`.
- Executes cooldown checks, clock-skew detection, flapping window counts, and
  audit-row inserts inside a single `BEGIN IMMEDIATE` transaction to eliminate
  TOCTOU check-then-act races across concurrent fleet workers.
- Partitions cooldown & flapping namespaces by `execution_mode` (`DRY_RUN` vs
  `LIVE_GATED`) so previewing a node in dry-run NEVER locks out an operator's
  subsequent `--execute` run, while still deduplicating repeated dry-run polls.
- Preserves escalated/flapping verdicts during cooldown suppression so a
  flapping node cannot silently downgrade back to `ACTION_RECOMMENDED`.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from gpu_preflight_gate.models import GateDecision, Verdict

_PHYSICAL_RESEAT_ACTIONS = frozenset(
    {
        "RESEAT_AND_RETEST_PCIE_SLOT",
        "CLEAN_OR_REPLACE_OPTIC_AND_LINK_RETEST",
        "RESEAT_DARK_FABRIC_LINKS_AND_SWAP_LOOPBACK",
    }
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS evaluations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    node_id TEXT NOT NULL,
    timestamp_utc TEXT NOT NULL,
    epoch_s INTEGER NOT NULL,
    verdict TEXT NOT NULL,
    recommended_action TEXT NOT NULL,
    execution_mode TEXT NOT NULL,
    auto_dispatch_permitted INTEGER NOT NULL,
    confidence REAL NOT NULL,
    fingerprint TEXT NOT NULL,
    suppressed_by_cooldown INTEGER NOT NULL DEFAULT 0,
    flapping_tripped INTEGER NOT NULL DEFAULT 0,
    consecutive_repeat_count INTEGER NOT NULL DEFAULT 1,
    clock_skew_detected INTEGER NOT NULL DEFAULT 0,
    rulebook_sha256 TEXT NOT NULL,
    input_sha256 TEXT NOT NULL,
    evidence_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_eval_node_mode_epoch
    ON evaluations (node_id, execution_mode, epoch_s DESC);

CREATE INDEX IF NOT EXISTS idx_eval_node_fp_epoch
    ON evaluations (node_id, fingerprint, epoch_s DESC);

CREATE TABLE IF NOT EXISTS cooldowns (
    node_id TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    execution_mode TEXT NOT NULL,
    last_action_epoch_s INTEGER NOT NULL,
    cooldown_until_epoch_s INTEGER NOT NULL,
    verdict TEXT NOT NULL,
    recommended_action TEXT NOT NULL,
    flapping_tripped INTEGER NOT NULL DEFAULT 0,
    consecutive_repeat_count INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (node_id, fingerprint, execution_mode)
);
"""


def _parse_iso_epoch(ts_iso: str) -> int:
    dt = datetime.fromisoformat(ts_iso)
    return int(dt.astimezone(UTC).timestamp())


class PreflightStateStore:
    """SQLite WAL state store for deduplication, cooldowns, and oscillation detection."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            self.db_path,
            timeout=5.0,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        self._configure_pragmas()
        self._init_schema()

    def _configure_pragmas(self) -> None:
        cur = self._conn.cursor()
        cur.execute("PRAGMA foreign_keys = ON;")
        cur.execute("PRAGMA busy_timeout = 5000;")
        if self.db_path != ":memory:":
            cur.execute("PRAGMA journal_mode = WAL;")
            cur.execute("PRAGMA synchronous = NORMAL;")
        cur.close()

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        cur.executescript(_SCHEMA_SQL)
        cur.close()

    @property
    def journal_mode(self) -> str:
        row = self._conn.execute("PRAGMA journal_mode;").fetchone()
        return str(row[0]).lower() if row else ""

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def apply_and_record(
        self,
        decision: GateDecision,
        *,
        cooldown_seconds: int,
        flapping_window_seconds: int,
        flapping_threshold: int,
    ) -> GateDecision:
        """Atomically apply clock-skew, cooldown dedup, and flapping checks, then log audit row."""
        epoch_s = _parse_iso_epoch(decision.timestamp_utc)
        mode_str = decision.execution_mode.value
        cur = self._conn.cursor()
        try:
            cur.execute("BEGIN IMMEDIATE;")

            final_decision = decision

            # 0. Guard against backward clock skew / out-of-order replay on the same node & mode
            latest_row = cur.execute(
                """
                SELECT MAX(epoch_s) AS max_epoch
                FROM evaluations
                WHERE node_id = ? AND execution_mode = ?
                """,
                (decision.node_id, mode_str),
            ).fetchone()
            max_seen = latest_row["max_epoch"] if latest_row else None
            if max_seen is not None and epoch_s < int(max_seen):
                skew_delta = int(max_seen) - epoch_s
                final_decision = replace(
                    decision,
                    verdict=Verdict.ESCALATE_HUMAN,
                    recommended_action="ESCALATE_CLOCK_SKEW_OR_STALE_TELEMETRY",
                    auto_dispatch_permitted=False,
                    confidence=0.0,
                    clock_skew_detected=True,
                    rationale=(
                        f"Fail-closed gate tripped: evaluation timestamp ({decision.timestamp_utc}) "
                        f"is {skew_delta}s older than the latest recorded event for {decision.node_id} "
                        f"in {mode_str} mode. Verify NTP sync or stale log replay before acting."
                    ),
                )
            elif decision.verdict != Verdict.PASS:
                # 1. Check exact-fingerprint cooldown suppression within same execution_mode
                row = cur.execute(
                    """
                    SELECT last_action_epoch_s, cooldown_until_epoch_s, verdict,
                           recommended_action, flapping_tripped, consecutive_repeat_count
                    FROM cooldowns
                    WHERE node_id = ? AND fingerprint = ? AND execution_mode = ?
                    """,
                    (decision.node_id, decision.fingerprint, mode_str),
                ).fetchone()

                if (
                    row is not None
                    and int(row["last_action_epoch_s"]) <= epoch_s < int(row["cooldown_until_epoch_s"])
                ):
                    remaining = int(row["cooldown_until_epoch_s"]) - epoch_s
                    stored_verdict = Verdict(str(row["verdict"]))
                    stored_action = str(row["recommended_action"])
                    stored_flapping = bool(row["flapping_tripped"])
                    stored_repeat = int(row["consecutive_repeat_count"])
                    final_decision = replace(
                        decision,
                        verdict=stored_verdict,
                        recommended_action=stored_action,
                        flapping_tripped=stored_flapping,
                        consecutive_repeat_count=stored_repeat,
                        suppressed_by_cooldown=True,
                        cooldown_remaining_seconds=remaining,
                        auto_dispatch_permitted=False,
                        confidence=0.0 if stored_verdict == Verdict.ESCALATE_HUMAN else decision.confidence,
                        rationale=(
                            f"[COOLDOWN SUPPRESSED: {remaining}s remaining] "
                            f"{decision.rationale}"
                        ),
                    )
                else:
                    # 2. Evaluate rolling flapping window scoped to same execution_mode
                    window_start = epoch_s - flapping_window_seconds
                    count_row = cur.execute(
                        """
                        SELECT COUNT(*) AS cnt
                        FROM evaluations
                        WHERE node_id = ?
                          AND execution_mode = ?
                          AND epoch_s >= ?
                          AND epoch_s <= ?
                          AND verdict != ?
                          AND suppressed_by_cooldown = 0
                          AND clock_skew_detected = 0
                        """,
                        (decision.node_id, mode_str, window_start, epoch_s, Verdict.PASS.value),
                    ).fetchone()
                    prior_faults = int(count_row["cnt"]) if count_row else 0
                    total_in_window = prior_faults + 1

                    if total_in_window >= flapping_threshold:
                        final_decision = replace(
                            decision,
                            verdict=Verdict.ESCALATE_HUMAN,
                            recommended_action="ESCALATE_FLAPPING_NODE",
                            auto_dispatch_permitted=False,
                            confidence=0.0,
                            flapping_tripped=True,
                            flapping_count_in_window=total_in_window,
                            rationale=(
                                f"Oscillation circuit breaker tripped: node recorded "
                                f"{total_in_window} non-suppressed fault gates within "
                                f"{flapping_window_seconds}s (threshold={flapping_threshold}). "
                                f"Halting automated loops and escalating to human engineering review. "
                                f"Latest underlying signal: {decision.recommended_action}."
                            ),
                        )
                    else:
                        same_fp_row = cur.execute(
                            """
                            SELECT COUNT(*) AS cnt
                            FROM evaluations
                            WHERE node_id = ?
                              AND fingerprint = ?
                              AND execution_mode = ?
                              AND epoch_s >= ?
                              AND epoch_s <= ?
                              AND verdict != ?
                              AND suppressed_by_cooldown = 0
                              AND clock_skew_detected = 0
                            """,
                            (
                                decision.node_id,
                                decision.fingerprint,
                                mode_str,
                                window_start,
                                epoch_s,
                                Verdict.PASS.value,
                            ),
                        ).fetchone()
                        prior_same_fp = int(same_fp_row["cnt"]) if same_fp_row else 0
                        consecutive_repeat_count = prior_same_fp + 1

                        if (
                            decision.verdict == Verdict.ACTION_RECOMMENDED
                            and decision.recommended_action in _PHYSICAL_RESEAT_ACTIONS
                            and consecutive_repeat_count >= 2
                        ):
                            final_decision = replace(
                                decision,
                                verdict=Verdict.ESCALATE_HUMAN,
                                recommended_action="ESCALATE_REPEAT_HARDWARE_DEBUG",
                                auto_dispatch_permitted=False,
                                confidence=0.0,
                                flapping_count_in_window=total_in_window,
                                consecutive_repeat_count=consecutive_repeat_count,
                                rationale=(
                                    f"Repeat #{consecutive_repeat_count} on identical fault "
                                    f"fingerprint ({decision.fingerprint}): prior reseat "
                                    f"({decision.recommended_action}) did not clear the fault. "
                                    f"Check repair history and move to component swap/debug "
                                    f"instead of repeating the reseat."
                                ),
                            )
                        else:
                            final_decision = replace(
                                decision,
                                flapping_count_in_window=total_in_window,
                                consecutive_repeat_count=consecutive_repeat_count,
                            )

                    if cooldown_seconds > 0:
                        cur.execute(
                            """
                            INSERT INTO cooldowns (
                                node_id, fingerprint, execution_mode, last_action_epoch_s,
                                cooldown_until_epoch_s, verdict, recommended_action,
                                flapping_tripped, consecutive_repeat_count
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                            ON CONFLICT(node_id, fingerprint, execution_mode) DO UPDATE SET
                                last_action_epoch_s = excluded.last_action_epoch_s,
                                cooldown_until_epoch_s = excluded.cooldown_until_epoch_s,
                                verdict = excluded.verdict,
                                recommended_action = excluded.recommended_action,
                                flapping_tripped = excluded.flapping_tripped,
                                consecutive_repeat_count = excluded.consecutive_repeat_count
                            """,
                            (
                                final_decision.node_id,
                                final_decision.fingerprint,
                                mode_str,
                                epoch_s,
                                epoch_s + cooldown_seconds,
                                final_decision.verdict.value,
                                final_decision.recommended_action,
                                int(final_decision.flapping_tripped),
                                final_decision.consecutive_repeat_count,
                            ),
                        )

            # 3. Append immutable audit log entry
            cur.execute(
                """
                INSERT INTO evaluations (
                    node_id, timestamp_utc, epoch_s, verdict, recommended_action,
                    execution_mode, auto_dispatch_permitted, confidence, fingerprint,
                    suppressed_by_cooldown, flapping_tripped, consecutive_repeat_count,
                    clock_skew_detected, rulebook_sha256, input_sha256, evidence_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    final_decision.node_id,
                    final_decision.timestamp_utc,
                    epoch_s,
                    final_decision.verdict.value,
                    final_decision.recommended_action,
                    mode_str,
                    int(final_decision.auto_dispatch_permitted),
                    final_decision.confidence,
                    final_decision.fingerprint,
                    int(final_decision.suppressed_by_cooldown),
                    int(final_decision.flapping_tripped),
                    final_decision.consecutive_repeat_count,
                    int(final_decision.clock_skew_detected),
                    final_decision.rulebook_sha256,
                    final_decision.input_sha256,
                    json.dumps(list(final_decision.evidence)),
                ),
            )
            cur.execute("COMMIT;")
            return final_decision
        except Exception:
            if self._conn.in_transaction:
                cur.execute("ROLLBACK;")
            raise
        finally:
            cur.close()

    def recent_evaluations(
        self, *, node_id: str | None = None, limit: int = 20
    ) -> list[dict[str, Any]]:
        """Query the append-only evaluation history."""
        if node_id:
            rows = self._conn.execute(
                """
                SELECT * FROM evaluations
                WHERE node_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (node_id, limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT * FROM evaluations
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        result: list[dict[str, Any]] = []
        for r in rows:
            result.append(
                {
                    "id": int(r["id"]),
                    "node_id": str(r["node_id"]),
                    "timestamp_utc": str(r["timestamp_utc"]),
                    "verdict": str(r["verdict"]),
                    "recommended_action": str(r["recommended_action"]),
                    "execution_mode": str(r["execution_mode"]),
                    "auto_dispatch_permitted": bool(r["auto_dispatch_permitted"]),
                    "confidence": float(r["confidence"]),
                    "fingerprint": str(r["fingerprint"]),
                    "suppressed_by_cooldown": bool(r["suppressed_by_cooldown"]),
                    "flapping_tripped": bool(r["flapping_tripped"]),
                    "consecutive_repeat_count": int(r["consecutive_repeat_count"]),
                    "clock_skew_detected": bool(r["clock_skew_detected"]),
                    "rulebook_sha256": str(r["rulebook_sha256"]),
                    "input_sha256": str(r["input_sha256"]),
                    "evidence": json.loads(str(r["evidence_json"])),
                }
            )
        return result

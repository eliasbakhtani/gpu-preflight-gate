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
_MAX_CONSECUTIVE_SKIPPED_REFUSALS = 8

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
    evidence_json TEXT NOT NULL,
    fault_identities_json TEXT NOT NULL DEFAULT '[]',
    is_stage_refusal INTEGER NOT NULL DEFAULT 0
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
    repeat_prior_run_ids_json TEXT NOT NULL DEFAULT '[]',
    skipped_refusal_run_ids_json TEXT NOT NULL DEFAULT '[]',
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
        eval_cols = {
            str(row["name"])
            for row in cur.execute("PRAGMA table_info(evaluations);").fetchall()
        }
        if "fault_identities_json" not in eval_cols:
            cur.execute(
                "ALTER TABLE evaluations "
                "ADD COLUMN fault_identities_json TEXT NOT NULL DEFAULT '[]';"
            )
        if "is_stage_refusal" not in eval_cols:
            cur.execute(
                "ALTER TABLE evaluations "
                "ADD COLUMN is_stage_refusal INTEGER NOT NULL DEFAULT 0;"
            )

        cd_cols = {
            str(row["name"])
            for row in cur.execute("PRAGMA table_info(cooldowns);").fetchall()
        }
        if "repeat_prior_run_ids_json" not in cd_cols:
            cur.execute(
                "ALTER TABLE cooldowns "
                "ADD COLUMN repeat_prior_run_ids_json TEXT NOT NULL DEFAULT '[]';"
            )
        if "skipped_refusal_run_ids_json" not in cd_cols:
            cur.execute(
                "ALTER TABLE cooldowns "
                "ADD COLUMN skipped_refusal_run_ids_json TEXT NOT NULL DEFAULT '[]';"
            )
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
                    is_stage_refusal=True,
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
                           recommended_action, flapping_tripped, consecutive_repeat_count,
                           repeat_prior_run_ids_json, skipped_refusal_run_ids_json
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
                    stored_prior_ids = tuple(
                        int(x) for x in json.loads(str(row["repeat_prior_run_ids_json"]))
                    )
                    stored_skipped_ids = tuple(
                        int(x) for x in json.loads(str(row["skipped_refusal_run_ids_json"]))
                    )
                    final_decision = replace(
                        decision,
                        verdict=stored_verdict,
                        recommended_action=stored_action,
                        flapping_tripped=stored_flapping,
                        consecutive_repeat_count=stored_repeat,
                        repeat_prior_run_ids=stored_prior_ids,
                        skipped_refusal_run_ids=stored_skipped_ids,
                        suppressed_by_cooldown=True,
                        cooldown_remaining_seconds=remaining,
                        auto_dispatch_permitted=False,
                        confidence=0.0 if stored_verdict == Verdict.ESCALATE_HUMAN else decision.confidence,
                        rationale=(
                            f"[COOLDOWN SUPPRESSED: {remaining}s remaining] "
                            f"{decision.rationale}"
                        ),
                    )
                elif decision.is_stage_refusal:
                    # Blocked/incomplete precheck starts do not count as flapping or repeat reseats,
                    # but still record cooldown so repeated broken polls deduplicate cleanly.
                    if cooldown_seconds > 0:
                        self._upsert_cooldown(cur, final_decision, mode_str, epoch_s, cooldown_seconds)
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
                          AND is_stage_refusal = 0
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
                        (
                            consecutive_repeat_count,
                            repeat_prior_run_ids,
                            skipped_refusal_run_ids,
                            overlapping_identities,
                        ) = self._walkback_structural_repeats(
                            cur,
                            decision=decision,
                            mode_str=mode_str,
                            window_start=window_start,
                            epoch_s=epoch_s,
                        )

                        if (
                            decision.verdict == Verdict.ACTION_RECOMMENDED
                            and decision.recommended_action in _PHYSICAL_RESEAT_ACTIONS
                            and consecutive_repeat_count >= 2
                        ):
                            overlap_desc = (
                                ", ".join(overlapping_identities)
                                if overlapping_identities
                                else f"fingerprint={decision.fingerprint}"
                            )
                            prior_ids_desc = ", ".join(f"#{rid}" for rid in repeat_prior_run_ids)
                            skipped_note = (
                                f" (skipped stage refusal run(s): "
                                f"{', '.join(f'#{rid}' for rid in skipped_refusal_run_ids)})"
                                if skipped_refusal_run_ids
                                else ""
                            )
                            final_decision = replace(
                                decision,
                                verdict=Verdict.ESCALATE_HUMAN,
                                recommended_action="ESCALATE_REPEAT_HARDWARE_DEBUG",
                                auto_dispatch_permitted=False,
                                confidence=0.0,
                                flapping_count_in_window=total_in_window,
                                consecutive_repeat_count=consecutive_repeat_count,
                                repeat_prior_run_ids=repeat_prior_run_ids,
                                skipped_refusal_run_ids=skipped_refusal_run_ids,
                                rationale=(
                                    f"Repeat #{consecutive_repeat_count} on overlapping fault "
                                    f"identity ({overlap_desc}) matching prior run(s) "
                                    f"{prior_ids_desc}{skipped_note}: prior reseat "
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
                                repeat_prior_run_ids=repeat_prior_run_ids,
                                skipped_refusal_run_ids=skipped_refusal_run_ids,
                            )

                    if cooldown_seconds > 0:
                        self._upsert_cooldown(cur, final_decision, mode_str, epoch_s, cooldown_seconds)

            # 3. Append immutable audit log entry
            cur.execute(
                """
                INSERT INTO evaluations (
                    node_id, timestamp_utc, epoch_s, verdict, recommended_action,
                    execution_mode, auto_dispatch_permitted, confidence, fingerprint,
                    suppressed_by_cooldown, flapping_tripped, consecutive_repeat_count,
                    clock_skew_detected, rulebook_sha256, input_sha256, evidence_json,
                    fault_identities_json, is_stage_refusal
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    json.dumps(list(final_decision.fault_identities)),
                    int(final_decision.is_stage_refusal),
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

    def _upsert_cooldown(
        self,
        cur: sqlite3.Cursor,
        final_decision: GateDecision,
        mode_str: str,
        epoch_s: int,
        cooldown_seconds: int,
    ) -> None:
        cur.execute(
            """
            INSERT INTO cooldowns (
                node_id, fingerprint, execution_mode, last_action_epoch_s,
                cooldown_until_epoch_s, verdict, recommended_action,
                flapping_tripped, consecutive_repeat_count,
                repeat_prior_run_ids_json, skipped_refusal_run_ids_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(node_id, fingerprint, execution_mode) DO UPDATE SET
                last_action_epoch_s = excluded.last_action_epoch_s,
                cooldown_until_epoch_s = excluded.cooldown_until_epoch_s,
                verdict = excluded.verdict,
                recommended_action = excluded.recommended_action,
                flapping_tripped = excluded.flapping_tripped,
                consecutive_repeat_count = excluded.consecutive_repeat_count,
                repeat_prior_run_ids_json = excluded.repeat_prior_run_ids_json,
                skipped_refusal_run_ids_json = excluded.skipped_refusal_run_ids_json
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
                json.dumps(list(final_decision.repeat_prior_run_ids)),
                json.dumps(list(final_decision.skipped_refusal_run_ids)),
            ),
        )

    def _walkback_structural_repeats(
        self,
        cur: sqlite3.Cursor,
        *,
        decision: GateDecision,
        mode_str: str,
        window_start: int,
        epoch_s: int,
    ) -> tuple[int, tuple[int, ...], tuple[int, ...], tuple[str, ...]]:
        """Walk back recent non-suppressed runs to count structural fault-identity repeats.

        Skips up to `_MAX_CONSECUTIVE_SKIPPED_REFUSALS` consecutive stage refusals
        (`is_stage_refusal = 1`) without resetting a hardware repeat streak, stops on
        PASS or disjoint fault identities, and increments repeat count when fault
        identities overlap (or identical fingerprint if both lack structural identities)
        for physical reseat actions.
        """
        if decision.recommended_action not in _PHYSICAL_RESEAT_ACTIONS:
            return 1, (), (), ()

        rows = cur.execute(
            """
            SELECT id, epoch_s, verdict, fingerprint, fault_identities_json, is_stage_refusal
            FROM evaluations
            WHERE node_id = ?
              AND execution_mode = ?
              AND suppressed_by_cooldown = 0
              AND (is_stage_refusal = 1 OR (epoch_s >= ? AND epoch_s <= ?))
            ORDER BY id DESC
            LIMIT 64
            """,
            (decision.node_id, mode_str, window_start, epoch_s),
        ).fetchall()

        current_identities = set(decision.fault_identities)
        consecutive_repeat_count = 1
        prior_run_ids: list[int] = []
        skipped_refusal_ids: list[int] = []
        pending_refusal_ids: list[int] = []
        overlapping_identities: set[str] = set()
        consecutive_refusals = 0

        for r in rows:
            row_id = int(r["id"])
            if bool(r["is_stage_refusal"]):
                if consecutive_refusals >= _MAX_CONSECUTIVE_SKIPPED_REFUSALS:
                    break
                consecutive_refusals += 1
                pending_refusal_ids.append(row_id)
                continue

            row_epoch = int(r["epoch_s"])
            if row_epoch < window_start or row_epoch > epoch_s:
                break

            if str(r["verdict"]) == Verdict.PASS.value:
                break

            raw_ids = json.loads(str(r["fault_identities_json"]))
            prior_identities = {str(x) for x in raw_ids}

            if current_identities and prior_identities:
                overlap = current_identities & prior_identities
                if not overlap:
                    break
                overlapping_identities.update(overlap)
            elif not prior_identities and str(r["fingerprint"]) == decision.fingerprint:
                # Fallback for empty structural identities or pre-migration legacy rows
                pass
            else:
                break

            if pending_refusal_ids:
                skipped_refusal_ids.extend(pending_refusal_ids)
                pending_refusal_ids.clear()
            consecutive_refusals = 0
            prior_run_ids.append(row_id)
            consecutive_repeat_count += 1

        return (
            consecutive_repeat_count,
            tuple(prior_run_ids),
            tuple(skipped_refusal_ids),
            tuple(sorted(overlapping_identities)),
        )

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
                    "fault_identities": json.loads(str(r["fault_identities_json"])),
                    "is_stage_refusal": bool(r["is_stage_refusal"]),
                }
            )
        return result

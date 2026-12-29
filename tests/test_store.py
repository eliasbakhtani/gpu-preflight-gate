"""Tests for SQLite WAL cooldown deduplication, mode isolation, clock-skew, flapping, and concurrency."""

from __future__ import annotations

import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gpu_preflight_gate.engine import evaluate_snapshot
from gpu_preflight_gate.models import Verdict
from gpu_preflight_gate.parsers import load_node_snapshot
from gpu_preflight_gate.report import format_decisions_table
from gpu_preflight_gate.rulebook import load_rulebook
from gpu_preflight_gate.store import PreflightStateStore


class TestPreflightStateStore(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rulebook = load_rulebook(REPO_ROOT / "rulebook.toml")
        cls.fleet = REPO_ROOT / "fixtures" / "fleet"

    def test_wal_mode_cooldown_flapping_and_escalated_echo_preservation(self) -> None:
        snap = load_node_snapshot(self.fleet / "node-09-transient-xid31")
        t0 = datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC)

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "preflight.db"
            with PreflightStateStore(db_path) as store:
                self.assertEqual(store.journal_mode, "wal")

                # T+0s: first LIVE_GATED evaluation dispatches
                raw0, cd0 = evaluate_snapshot(snap, self.rulebook, execute=True, now_utc=t0)
                d0 = store.apply_and_record(
                    raw0,
                    cooldown_seconds=cd0,
                    flapping_window_seconds=self.rulebook.flapping_window_seconds,
                    flapping_threshold=self.rulebook.flapping_threshold,
                )
                self.assertFalse(d0.suppressed_by_cooldown)
                self.assertTrue(d0.auto_dispatch_permitted)

                # T+60s: duplicate within 900s cooldown -> suppressed
                raw1, cd1 = evaluate_snapshot(
                    snap, self.rulebook, execute=True, now_utc=t0 + timedelta(seconds=60)
                )
                d1 = store.apply_and_record(
                    raw1,
                    cooldown_seconds=cd1,
                    flapping_window_seconds=self.rulebook.flapping_window_seconds,
                    flapping_threshold=self.rulebook.flapping_threshold,
                )
                self.assertTrue(d1.suppressed_by_cooldown)
                self.assertEqual(d1.cooldown_remaining_seconds, 840)
                self.assertFalse(d1.auto_dispatch_permitted)

                # T+901s: cooldown expired -> 2nd non-suppressed trip
                raw2, cd2 = evaluate_snapshot(
                    snap, self.rulebook, execute=True, now_utc=t0 + timedelta(seconds=901)
                )
                d2 = store.apply_and_record(
                    raw2,
                    cooldown_seconds=cd2,
                    flapping_window_seconds=self.rulebook.flapping_window_seconds,
                    flapping_threshold=self.rulebook.flapping_threshold,
                )
                self.assertFalse(d2.suppressed_by_cooldown)
                self.assertEqual(d2.flapping_count_in_window, 2)

                # T+1802s: 3rd non-suppressed fault within 3600s -> FLAPPING CIRCUIT BREAKER TRIPS!
                raw3, cd3 = evaluate_snapshot(
                    snap, self.rulebook, execute=True, now_utc=t0 + timedelta(seconds=1802)
                )
                d3 = store.apply_and_record(
                    raw3,
                    cooldown_seconds=cd3,
                    flapping_window_seconds=self.rulebook.flapping_window_seconds,
                    flapping_threshold=self.rulebook.flapping_threshold,
                )
                self.assertTrue(d3.flapping_tripped)
                self.assertEqual(d3.verdict, Verdict.ESCALATE_HUMAN)
                self.assertEqual(d3.recommended_action, "ESCALATE_FLAPPING_NODE")
                self.assertFalse(d3.auto_dispatch_permitted)

                # T+1830s: suppressed echo MUST retain ESCALATE_HUMAN / ESCALATE_FLAPPING_NODE
                raw4, cd4 = evaluate_snapshot(
                    snap, self.rulebook, execute=True, now_utc=t0 + timedelta(seconds=1830)
                )
                d4 = store.apply_and_record(
                    raw4,
                    cooldown_seconds=cd4,
                    flapping_window_seconds=self.rulebook.flapping_window_seconds,
                    flapping_threshold=self.rulebook.flapping_threshold,
                )
                self.assertTrue(d4.suppressed_by_cooldown)
                self.assertTrue(d4.flapping_tripped)
                self.assertEqual(d4.verdict, Verdict.ESCALATE_HUMAN)
                self.assertEqual(d4.recommended_action, "ESCALATE_FLAPPING_NODE")

                history = store.recent_evaluations(node_id="node-09-transient-xid31", limit=10)
                self.assertEqual(len(history), 5)

    def test_dry_run_preview_does_not_lock_out_execute(self) -> None:
        snap = load_node_snapshot(self.fleet / "node-02-xid48-dbe")
        t0 = datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC)

        with PreflightStateStore(":memory:") as store:
            # Preview in DRY_RUN
            raw_dry, cd = evaluate_snapshot(snap, self.rulebook, execute=False, now_utc=t0)
            d_dry = store.apply_and_record(
                raw_dry,
                cooldown_seconds=cd,
                flapping_window_seconds=self.rulebook.flapping_window_seconds,
                flapping_threshold=self.rulebook.flapping_threshold,
            )
            self.assertFalse(d_dry.auto_dispatch_permitted)

            # Promote to --execute 15s later -> MUST NOT be suppressed by prior DRY_RUN!
            raw_live, cd2 = evaluate_snapshot(
                snap, self.rulebook, execute=True, now_utc=t0 + timedelta(seconds=15)
            )
            d_live = store.apply_and_record(
                raw_live,
                cooldown_seconds=cd2,
                flapping_window_seconds=self.rulebook.flapping_window_seconds,
                flapping_threshold=self.rulebook.flapping_threshold,
            )
            self.assertFalse(d_live.suppressed_by_cooldown)
            self.assertTrue(d_live.auto_dispatch_permitted)

    def test_backward_clock_skew_escalates_fail_closed(self) -> None:
        snap = load_node_snapshot(self.fleet / "node-01-healthy")
        t1 = datetime(2026, 12, 24, 18, 10, 0, tzinfo=UTC)
        t0 = datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC)

        with PreflightStateStore(":memory:") as store:
            raw1, cd1 = evaluate_snapshot(snap, self.rulebook, execute=False, now_utc=t1)
            d1 = store.apply_and_record(
                raw1,
                cooldown_seconds=cd1,
                flapping_window_seconds=self.rulebook.flapping_window_seconds,
                flapping_threshold=self.rulebook.flapping_threshold,
            )
            self.assertEqual(d1.verdict, Verdict.PASS)

            # Older timestamp replayed -> fails closed on clock skew
            raw0, cd0 = evaluate_snapshot(snap, self.rulebook, execute=False, now_utc=t0)
            d0 = store.apply_and_record(
                raw0,
                cooldown_seconds=cd0,
                flapping_window_seconds=self.rulebook.flapping_window_seconds,
                flapping_threshold=self.rulebook.flapping_threshold,
            )
            self.assertTrue(d0.clock_skew_detected)
            self.assertEqual(d0.verdict, Verdict.ESCALATE_HUMAN)
            self.assertEqual(d0.recommended_action, "ESCALATE_CLOCK_SKEW_OR_STALE_TELEMETRY")

    def test_concurrent_workers_only_dispatch_once_in_cooldown(self) -> None:
        snap = load_node_snapshot(self.fleet / "node-09-transient-xid31")
        t0 = datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC)

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "concurrent.db"
            with PreflightStateStore(db_path):
                pass

            def worker(_: int) -> bool:
                with PreflightStateStore(db_path) as store:
                    raw, cd = evaluate_snapshot(snap, self.rulebook, execute=True, now_utc=t0)
                    dec = store.apply_and_record(
                        raw,
                        cooldown_seconds=cd,
                        flapping_window_seconds=self.rulebook.flapping_window_seconds,
                        flapping_threshold=self.rulebook.flapping_threshold,
                    )
                    return dec.auto_dispatch_permitted

            with ThreadPoolExecutor(max_workers=6) as pool:
                results = list(pool.map(worker, range(6)))

            self.assertEqual(sum(1 for permitted in results if permitted), 1)

    def test_repeat_physical_reseat_escalates_on_second_occurrence(self) -> None:
        cases = (
            (self.fleet / "node-03-pcie-downgrade", 1801),
            (self.fleet / "node-04-optical-dom-ber", 1201),
            (REPO_ROOT / "fixtures" / "edge_cases" / "node-11-ib-dark-links-eth-filter", 1201),
        )
        t0 = datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC)

        for node_dir, step_s in cases:
            with self.subTest(node=node_dir.name):
                snap = load_node_snapshot(node_dir)
                with PreflightStateStore(":memory:") as store:
                    raw1, cd1 = evaluate_snapshot(snap, self.rulebook, execute=False, now_utc=t0)
                    d1 = store.apply_and_record(
                        raw1,
                        cooldown_seconds=cd1,
                        flapping_window_seconds=self.rulebook.flapping_window_seconds,
                        flapping_threshold=self.rulebook.flapping_threshold,
                    )
                    self.assertEqual(d1.verdict, Verdict.ACTION_RECOMMENDED)
                    self.assertEqual(d1.consecutive_repeat_count, 1)

                    # After cooldown expires (still inside 3600s window), identical physical reseat escalates
                    raw2, cd2 = evaluate_snapshot(
                        snap,
                        self.rulebook,
                        execute=False,
                        now_utc=t0 + timedelta(seconds=step_s),
                    )
                    d2 = store.apply_and_record(
                        raw2,
                        cooldown_seconds=cd2,
                        flapping_window_seconds=self.rulebook.flapping_window_seconds,
                        flapping_threshold=self.rulebook.flapping_threshold,
                    )
                    self.assertEqual(d2.verdict, Verdict.ESCALATE_HUMAN)
                    self.assertEqual(d2.recommended_action, "ESCALATE_REPEAT_HARDWARE_DEBUG")
                    self.assertFalse(d2.auto_dispatch_permitted)
                    self.assertEqual(d2.confidence, 0.0)
                    self.assertEqual(d2.consecutive_repeat_count, 2)
                    self.assertEqual(d2.to_dict()["consecutive_repeat_count"], 2)
                    self.assertIn("REPEAT(2)", format_decisions_table([d2]))

                    # Cooldown echo preserves repeat escalation
                    raw3, cd3 = evaluate_snapshot(
                        snap,
                        self.rulebook,
                        execute=False,
                        now_utc=t0 + timedelta(seconds=step_s + 30),
                    )
                    d3 = store.apply_and_record(
                        raw3,
                        cooldown_seconds=cd3,
                        flapping_window_seconds=self.rulebook.flapping_window_seconds,
                        flapping_threshold=self.rulebook.flapping_threshold,
                    )
                    self.assertTrue(d3.suppressed_by_cooldown)
                    self.assertEqual(d3.verdict, Verdict.ESCALATE_HUMAN)
                    self.assertEqual(d3.recommended_action, "ESCALATE_REPEAT_HARDWARE_DEBUG")
                    self.assertEqual(d3.consecutive_repeat_count, 2)


if __name__ == "__main__":
    unittest.main()

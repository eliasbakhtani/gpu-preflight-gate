"""Tests for SQLite WAL cooldown deduplication, mode isolation, clock-skew, flapping, and concurrency."""

from __future__ import annotations

import shutil
import sqlite3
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

    def _copy_node_with_bdf_downgrade(self, root: Path, name: str, bdf: str, ce_line: str) -> Path:
        nd = root / name
        shutil.copytree(self.fleet / "node-01-healthy", nd)
        lspci = (nd / "lspci_vv.txt").read_text(encoding="utf-8")
        target = (
            f"{bdf} 3D controller: Generic Synthetic GPU Accelerator (rev a1)\n"
            "\tLnkCap:\tPort #0, Speed 32GT/s, Width x16, ASPM not supported\n"
            "\tLnkSta:\tSpeed 32GT/s, Width x16\n"
            "\tUESta:\tDLP- SDES- TLP- FCP- CmpltTO- CmpltAbrt- UnxCmplt- RxOF- MalfTLP- ECRC- UnsupReq- ACSViol-\n"
            "\tCESta:\tRxErr- BadTLP- BadDLLP- Rollover- Timeout- AdvNonFatalErr-"
        )
        replacement = (
            f"{bdf} 3D controller: Generic Synthetic GPU Accelerator (rev a1)\n"
            "\tLnkCap:\tPort #0, Speed 32GT/s, Width x16, ASPM not supported\n"
            "\tLnkSta:\tSpeed 16GT/s (downgraded), Width x8 (downgraded)\n"
            "\tUESta:\tDLP- SDES- TLP- FCP- CmpltTO- CmpltAbrt- UnxCmplt- RxOF- MalfTLP- ECRC- UnsupReq- ACSViol-\n"
            f"\tCESta:\t{ce_line}"
        )
        self.assertIn(target, lspci)
        (nd / "lspci_vv.txt").write_text(lspci.replace(target, replacement), encoding="utf-8")
        return nd

    def test_structural_repeat_escalates_even_when_fingerprint_changes(self) -> None:
        t0 = datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            nd1 = self._copy_node_with_bdf_downgrade(
                tmp_path, "node-struct-a", "0000:3b:00.0", "RxErr+ BadTLP- BadDLLP-"
            )
            snap1 = load_node_snapshot(nd1)

            # Mutate the same node directory so node_id stays identical, same BDF downgraded,
            # but extra CE flag changes evidence/fingerprint
            lspci2 = (nd1 / "lspci_vv.txt").read_text(encoding="utf-8").replace(
                "Speed 16GT/s (downgraded), Width x8 (downgraded)",
                "Speed 16GT/s (downgraded), Width x16",
            )
            (nd1 / "lspci_vv.txt").write_text(lspci2, encoding="utf-8")
            snap2 = load_node_snapshot(nd1)

            with PreflightStateStore(":memory:") as store:
                r1, cd1 = evaluate_snapshot(snap1, self.rulebook, execute=False, now_utc=t0)
                r2, cd2 = evaluate_snapshot(
                    snap2, self.rulebook, execute=False, now_utc=t0 + timedelta(seconds=1801)
                )
                self.assertNotEqual(r1.fingerprint, r2.fingerprint)
                self.assertEqual(r1.fault_identities, ("pcie.downgrade:0000:3b:00.0",))
                self.assertEqual(r2.fault_identities, ("pcie.downgrade:0000:3b:00.0",))

                d1 = store.apply_and_record(
                    r1,
                    cooldown_seconds=cd1,
                    flapping_window_seconds=self.rulebook.flapping_window_seconds,
                    flapping_threshold=self.rulebook.flapping_threshold,
                )
                self.assertEqual(d1.verdict, Verdict.ACTION_RECOMMENDED)

                d2 = store.apply_and_record(
                    r2,
                    cooldown_seconds=cd2,
                    flapping_window_seconds=self.rulebook.flapping_window_seconds,
                    flapping_threshold=self.rulebook.flapping_threshold,
                )
                self.assertEqual(d2.verdict, Verdict.ESCALATE_HUMAN)
                self.assertEqual(d2.recommended_action, "ESCALATE_REPEAT_HARDWARE_DEBUG")
                self.assertEqual(d2.consecutive_repeat_count, 2)
                self.assertEqual(d2.repeat_prior_run_ids, (1,))
                self.assertIn("pcie.downgrade:0000:3b:00.0", d2.rationale)
                self.assertIn("#1", d2.rationale)

    def test_disjoint_fault_identity_resets_repeat_streak(self) -> None:
        t0 = datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            nd_3b = self._copy_node_with_bdf_downgrade(
                tmp_path, "node-moved-bdf", "0000:3b:00.0", "RxErr+"
            )
            snap1 = load_node_snapshot(nd_3b)

            shutil.rmtree(nd_3b)
            nd_7b = self._copy_node_with_bdf_downgrade(
                tmp_path, "node-moved-bdf", "0000:7b:00.0", "RxErr+"
            )
            snap2 = load_node_snapshot(nd_7b)

            with PreflightStateStore(":memory:") as store:
                r1, cd1 = evaluate_snapshot(snap1, self.rulebook, execute=False, now_utc=t0)
                d1 = store.apply_and_record(
                    r1,
                    cooldown_seconds=cd1,
                    flapping_window_seconds=self.rulebook.flapping_window_seconds,
                    flapping_threshold=self.rulebook.flapping_threshold,
                )
                self.assertEqual(d1.verdict, Verdict.ACTION_RECOMMENDED)

                r2, cd2 = evaluate_snapshot(
                    snap2, self.rulebook, execute=False, now_utc=t0 + timedelta(seconds=1801)
                )
                d2 = store.apply_and_record(
                    r2,
                    cooldown_seconds=cd2,
                    flapping_window_seconds=self.rulebook.flapping_window_seconds,
                    flapping_threshold=self.rulebook.flapping_threshold,
                )
                self.assertEqual(d2.verdict, Verdict.ACTION_RECOMMENDED)
                self.assertEqual(d2.recommended_action, "RESEAT_AND_RETEST_PCIE_SLOT")
                self.assertEqual(d2.consecutive_repeat_count, 1)
                self.assertEqual(d2.repeat_prior_run_ids, ())

    def test_pass_resets_repeat_streak(self) -> None:
        t0 = datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            nd = self._copy_node_with_bdf_downgrade(
                tmp_path, "node-pass-reset", "0000:3b:00.0", "RxErr+"
            )
            snap_bad = load_node_snapshot(nd)
            shutil.rmtree(nd)
            shutil.copytree(self.fleet / "node-01-healthy", nd)
            snap_good = load_node_snapshot(nd)

            with PreflightStateStore(":memory:") as store:
                r1, cd1 = evaluate_snapshot(snap_bad, self.rulebook, execute=False, now_utc=t0)
                store.apply_and_record(
                    r1,
                    cooldown_seconds=cd1,
                    flapping_window_seconds=self.rulebook.flapping_window_seconds,
                    flapping_threshold=self.rulebook.flapping_threshold,
                )

                r_pass, cd_pass = evaluate_snapshot(
                    snap_good, self.rulebook, execute=False, now_utc=t0 + timedelta(seconds=600)
                )
                d_pass = store.apply_and_record(
                    r_pass,
                    cooldown_seconds=cd_pass,
                    flapping_window_seconds=self.rulebook.flapping_window_seconds,
                    flapping_threshold=self.rulebook.flapping_threshold,
                )
                self.assertEqual(d_pass.verdict, Verdict.PASS)

                r2, cd2 = evaluate_snapshot(
                    snap_bad, self.rulebook, execute=False, now_utc=t0 + timedelta(seconds=1801)
                )
                d2 = store.apply_and_record(
                    r2,
                    cooldown_seconds=cd2,
                    flapping_window_seconds=self.rulebook.flapping_window_seconds,
                    flapping_threshold=self.rulebook.flapping_threshold,
                )
                self.assertEqual(d2.verdict, Verdict.ACTION_RECOMMENDED)
                self.assertEqual(d2.consecutive_repeat_count, 1)
                self.assertEqual(d2.repeat_prior_run_ids, ())

    def test_skipped_stage_refusals_preserve_repeat_streak_and_respect_cap(self) -> None:
        t0 = datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            nd = self._copy_node_with_bdf_downgrade(
                tmp_path, "node-skip-refusal", "0000:3b:00.0", "RxErr+"
            )
            snap_bad = load_node_snapshot(nd)
            shutil.rmtree(nd)
            shutil.copytree(self.fleet / "node-08-corrupt-telemetry", nd)
            snap_corrupt = load_node_snapshot(nd)

            # Part A: 1 incomplete-telemetry refusal + 1 clock-skew refusal between runs
            with PreflightStateStore(":memory:") as store:
                r1, cd1 = evaluate_snapshot(snap_bad, self.rulebook, execute=False, now_utc=t0)
                d1 = store.apply_and_record(
                    r1,
                    cooldown_seconds=cd1,
                    flapping_window_seconds=self.rulebook.flapping_window_seconds,
                    flapping_threshold=self.rulebook.flapping_threshold,
                )
                self.assertEqual(d1.verdict, Verdict.ACTION_RECOMMENDED)

                # Incomplete telemetry stage refusal (id=2)
                rc, cdc = evaluate_snapshot(
                    snap_corrupt,
                    self.rulebook,
                    execute=False,
                    now_utc=t0 + timedelta(seconds=300),
                )
                dc = store.apply_and_record(
                    rc,
                    cooldown_seconds=cdc,
                    flapping_window_seconds=self.rulebook.flapping_window_seconds,
                    flapping_threshold=self.rulebook.flapping_threshold,
                )
                self.assertTrue(dc.is_stage_refusal)
                self.assertEqual(dc.recommended_action, "ESCALATE_INCOMPLETE_TELEMETRY")

                # Backward clock-skew stage refusal (id=3)
                r_skew, cd_skew = evaluate_snapshot(
                    snap_bad,
                    self.rulebook,
                    execute=False,
                    now_utc=t0 + timedelta(seconds=200),
                )
                d_skew = store.apply_and_record(
                    r_skew,
                    cooldown_seconds=cd_skew,
                    flapping_window_seconds=self.rulebook.flapping_window_seconds,
                    flapping_threshold=self.rulebook.flapping_threshold,
                )
                self.assertTrue(d_skew.is_stage_refusal)
                self.assertEqual(
                    d_skew.recommended_action, "ESCALATE_CLOCK_SKEW_OR_STALE_TELEMETRY"
                )

                # Repeat PCIe downgrade after cooldown -> skips refusals #3 and #2, matches #1!
                r2, cd2 = evaluate_snapshot(
                    snap_bad,
                    self.rulebook,
                    execute=False,
                    now_utc=t0 + timedelta(seconds=1801),
                )
                d2 = store.apply_and_record(
                    r2,
                    cooldown_seconds=cd2,
                    flapping_window_seconds=self.rulebook.flapping_window_seconds,
                    flapping_threshold=self.rulebook.flapping_threshold,
                )
                self.assertEqual(d2.verdict, Verdict.ESCALATE_HUMAN)
                self.assertEqual(d2.recommended_action, "ESCALATE_REPEAT_HARDWARE_DEBUG")
                self.assertEqual(d2.consecutive_repeat_count, 2)
                self.assertEqual(d2.repeat_prior_run_ids, (1,))
                self.assertEqual(d2.skipped_refusal_run_ids, (3, 2))
                self.assertEqual(d2.to_dict()["repeat_prior_run_ids"], [1])
                self.assertEqual(d2.to_dict()["skipped_refusal_run_ids"], [3, 2])

            # Part B: 9 consecutive stage refusals exceed the 8-refusal walkback cap
            with PreflightStateStore(":memory:") as store:
                r1, cd1 = evaluate_snapshot(snap_bad, self.rulebook, execute=False, now_utc=t0)
                store.apply_and_record(
                    r1,
                    cooldown_seconds=cd1,
                    flapping_window_seconds=12000,
                    flapping_threshold=self.rulebook.flapping_threshold,
                )
                for idx in range(9):
                    rc, cdc = evaluate_snapshot(
                        snap_corrupt,
                        self.rulebook,
                        execute=False,
                        now_utc=t0 + timedelta(seconds=(idx + 1) * 901),
                    )
                    store.apply_and_record(
                        rc,
                        cooldown_seconds=cdc,
                        flapping_window_seconds=12000,
                        flapping_threshold=self.rulebook.flapping_threshold,
                    )
                r_after, cd_after = evaluate_snapshot(
                    snap_bad,
                    self.rulebook,
                    execute=False,
                    now_utc=t0 + timedelta(seconds=10 * 901),
                )
                d_after = store.apply_and_record(
                    r_after,
                    cooldown_seconds=cd_after,
                    flapping_window_seconds=12000,
                    flapping_threshold=self.rulebook.flapping_threshold,
                )
                self.assertEqual(d_after.verdict, Verdict.ACTION_RECOMMENDED)
                self.assertEqual(d_after.consecutive_repeat_count, 1)

    def test_legacy_sqlite_schema_migrates_seamlessly(self) -> None:
        t0 = datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC)
        snap = load_node_snapshot(self.fleet / "node-03-pcie-downgrade")
        raw1, _ = evaluate_snapshot(snap, self.rulebook, execute=False, now_utc=t0)

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy.db"
            # Create pre-upgrade schema without fault_identities_json or is_stage_refusal
            conn = sqlite3.connect(db_path)
            conn.executescript(
                """
                CREATE TABLE evaluations (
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
                CREATE TABLE cooldowns (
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
            )
            conn.execute(
                """
                INSERT INTO evaluations (
                    node_id, timestamp_utc, epoch_s, verdict, recommended_action,
                    execution_mode, auto_dispatch_permitted, confidence, fingerprint,
                    rulebook_sha256, input_sha256, evidence_json
                ) VALUES (?, ?, ?, ?, ?, ?, 0, 0.91, ?, ?, ?, '[]')
                """,
                (
                    raw1.node_id,
                    raw1.timestamp_utc,
                    int(t0.timestamp()),
                    raw1.verdict.value,
                    raw1.recommended_action,
                    raw1.execution_mode.value,
                    raw1.fingerprint,
                    raw1.rulebook_sha256,
                    raw1.input_sha256,
                ),
            )
            conn.commit()
            conn.close()

            with PreflightStateStore(db_path) as store:
                raw2, cd2 = evaluate_snapshot(
                    snap, self.rulebook, execute=False, now_utc=t0 + timedelta(seconds=1801)
                )
                d2 = store.apply_and_record(
                    raw2,
                    cooldown_seconds=cd2,
                    flapping_window_seconds=self.rulebook.flapping_window_seconds,
                    flapping_threshold=self.rulebook.flapping_threshold,
                )
                self.assertEqual(d2.verdict, Verdict.ESCALATE_HUMAN)
                self.assertEqual(d2.recommended_action, "ESCALATE_REPEAT_HARDWARE_DEBUG")
                self.assertEqual(d2.repeat_prior_run_ids, (1,))
                hist = store.recent_evaluations(node_id=raw1.node_id, limit=5)
                self.assertEqual(len(hist), 2)
                self.assertIn("fault_identities", hist[0])
                self.assertIn("is_stage_refusal", hist[0])


if __name__ == "__main__":
    unittest.main()

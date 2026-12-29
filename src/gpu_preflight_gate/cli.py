"""Command-line interface for gpu-preflight-gate.

Exit codes:
  0  - All evaluated nodes PASS (or validate-rules / history / replay / diff-rules succeeded)
  1  - Replay or diff-rules detected unsafe action, missed fault, or rulebook regression
  10 - One or more nodes gated with ACTION_RECOMMENDED (known repeat fault)
  20 - One or more nodes tripped fail-closed ESCALATE_HUMAN
  2  - Configuration, rulebook validation, manifest, or CLI usage error
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

from gpu_preflight_gate.engine import evaluate_snapshot
from gpu_preflight_gate.models import GateDecision, Verdict
from gpu_preflight_gate.parsers import load_node_snapshot
from gpu_preflight_gate.replay import (
    CorpusManifestError,
    diff_rulebooks,
    format_diff_json,
    format_diff_table,
    format_replay_json,
    format_replay_table,
    run_corpus_replay,
)
from gpu_preflight_gate.report import (
    format_decisions_json,
    format_decisions_table,
    format_history_table,
)
from gpu_preflight_gate.rulebook import RulebookValidationError, load_rulebook
from gpu_preflight_gate.store import PreflightStateStore

EXIT_PASS = 0
EXIT_REPLAY_FAILURE = 1
EXIT_ACTION_RECOMMENDED = 10
EXIT_ESCALATE_HUMAN = 20
EXIT_CONFIG_ERROR = 2


def _default_repo_root() -> Path:
    # Works both from source tree (`src/gpu_preflight_gate/cli.py`) and editable installs.
    return Path(__file__).resolve().parents[2]


def _default_rulebook_path() -> Path:
    cwd_candidate = Path.cwd() / "rulebook.toml"
    if cwd_candidate.is_file():
        return cwd_candidate
    return _default_repo_root() / "rulebook.toml"


def _default_fleet_fixtures_dir() -> Path:
    cwd_candidate = Path.cwd() / "fixtures" / "fleet"
    if cwd_candidate.is_dir():
        return cwd_candidate
    return _default_repo_root() / "fixtures" / "fleet"


def _parse_now(raw: str | None) -> datetime:
    if not raw:
        return datetime.now(UTC)
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid --now ISO-8601 timestamp {raw!r}: {exc}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _compute_exit_code(decisions: Sequence[GateDecision]) -> int:
    if any(d.verdict == Verdict.ESCALATE_HUMAN for d in decisions):
        return EXIT_ESCALATE_HUMAN
    if any(d.verdict == Verdict.ACTION_RECOMMENDED for d in decisions):
        return EXIT_ACTION_RECOMMENDED
    return EXIT_PASS


def _evaluate_directories(
    node_dirs: Sequence[Path],
    *,
    rules_path: Path,
    db_path: str,
    execute: bool,
    now_utc: datetime,
) -> list[GateDecision]:
    rulebook = load_rulebook(rules_path)
    decisions: list[GateDecision] = []
    with PreflightStateStore(db_path) as store:
        for node_dir in node_dirs:
            snapshot = load_node_snapshot(
                node_dir, expected_gpu_count=rulebook.expected_gpu_count
            )
            raw_decision, cooldown_s = evaluate_snapshot(
                snapshot, rulebook, execute=execute, now_utc=now_utc
            )
            final_decision = store.apply_and_record(
                raw_decision,
                cooldown_seconds=cooldown_s,
                flapping_window_seconds=rulebook.flapping_window_seconds,
                flapping_threshold=rulebook.flapping_threshold,
            )
            decisions.append(final_decision)
    return decisions


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gpu-preflight-gate",
        description=(
            "Fail-closed pre-flight hardware gate for GPU nodes "
            "(NVIDIA Xid/ECC, PCIe Gen5 link health, IPMI SEL/SDR, optical DOM/BER)."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # evaluate
    p_eval = sub.add_parser("evaluate", help="Evaluate a single node telemetry directory.")
    p_eval.add_argument("node_dir", type=Path, help="Directory containing node diagnostic dumps.")
    p_eval.add_argument("--rules", type=Path, default=_default_rulebook_path())
    p_eval.add_argument("--db", default=":memory:", help="SQLite WAL state DB path (default: in-memory).")
    p_eval.add_argument("--format", choices=("table", "json"), default="table")
    p_eval.add_argument("--now", default=None, help="Override UTC timestamp (ISO-8601) for deterministic runs.")
    p_eval.add_argument(
        "--execute",
        action="store_true",
        help="Switch from default DRY_RUN to LIVE_GATED simulation mode for auto-executable rules.",
    )

    # fleet
    p_fleet = sub.add_parser("fleet", help="Evaluate all node subdirectories under a fleet folder.")
    p_fleet.add_argument("fleet_dir", type=Path, help="Directory containing per-node subdirectories.")
    p_fleet.add_argument("--rules", type=Path, default=_default_rulebook_path())
    p_fleet.add_argument("--db", default=":memory:", help="SQLite WAL state DB path (default: in-memory).")
    p_fleet.add_argument("--format", choices=("table", "json"), default="table")
    p_fleet.add_argument("--now", default=None, help="Override UTC timestamp (ISO-8601) for deterministic runs.")
    p_fleet.add_argument("--execute", action="store_true")

    # demo
    p_demo = sub.add_parser(
        "demo",
        help="Run the built-in 9-node synthetic fleet demo (plus optional cooldown dedup pass).",
    )
    p_demo.add_argument("--rules", type=Path, default=_default_rulebook_path())
    p_demo.add_argument("--db", default=":memory:", help="SQLite WAL state DB path (default: in-memory).")
    p_demo.add_argument("--format", choices=("table", "json"), default="table")
    p_demo.add_argument("--execute", action="store_true")
    p_demo.add_argument(
        "--show-cooldown",
        action="store_true",
        help="Run a second pass 60 seconds later to demonstrate SQLite WAL cooldown deduplication.",
    )

    # validate-rules
    p_val = sub.add_parser("validate-rules", help="Validate rulebook.toml schema and safety invariants.")
    p_val.add_argument("--rules", type=Path, default=_default_rulebook_path())

    # history
    p_hist = sub.add_parser("history", help="Inspect the append-only SQLite evaluation history.")
    p_hist.add_argument("--db", required=True, help="Path to SQLite WAL state database.")
    p_hist.add_argument("--node", default=None, help="Filter history by node_id.")
    p_hist.add_argument("--limit", type=int, default=20)
    p_hist.add_argument("--format", choices=("table", "json"), default="table")

    # replay
    p_replay = sub.add_parser(
        "replay",
        help="Shadow-replay a labeled corpus manifest against a rulebook and check safety gates.",
    )
    p_replay.add_argument("manifest", type=Path, help="Path to corpus manifest JSON file.")
    p_replay.add_argument("--rules", type=Path, default=_default_rulebook_path())
    p_replay.add_argument("--format", choices=("table", "json"), default="table")

    # diff-rules
    p_diff = sub.add_parser(
        "diff-rules",
        help="Compare base vs candidate rulebooks across a labeled corpus manifest.",
    )
    p_diff.add_argument("manifest", type=Path, help="Path to corpus manifest JSON file.")
    p_diff.add_argument("--base", type=Path, required=True, help="Baseline rulebook TOML path.")
    p_diff.add_argument(
        "--candidate", type=Path, required=True, help="Candidate rulebook TOML path."
    )
    p_diff.add_argument("--format", choices=("table", "json"), default="table")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "validate-rules":
            rb = load_rulebook(args.rules)
            print(
                f"OK: rulebook valid | schema_version={rb.schema_version} | "
                f"rules={len(rb.rules)} | known_xids={len(rb.known_xid_codes)} | "
                f"sha256={rb.sha256[:16]}"
            )
            return EXIT_PASS

        if args.command == "history":
            db_path = Path(args.db)
            if not db_path.is_file():
                print(f"ERROR: SQLite database not found: {args.db}", file=sys.stderr)
                return EXIT_CONFIG_ERROR
            with PreflightStateStore(db_path) as store:
                records = store.recent_evaluations(node_id=args.node, limit=args.limit)
            if args.format == "json":
                print(json.dumps(records, indent=2))
            else:
                print(format_history_table(records))
            return EXIT_PASS

        if args.command == "evaluate":
            if not args.node_dir.is_dir():
                print(f"ERROR: node directory not found: {args.node_dir}", file=sys.stderr)
                return EXIT_CONFIG_ERROR
            now_utc = _parse_now(args.now)
            decisions = _evaluate_directories(
                [args.node_dir],
                rules_path=args.rules,
                db_path=args.db,
                execute=args.execute,
                now_utc=now_utc,
            )
            print(
                format_decisions_json(decisions)
                if args.format == "json"
                else format_decisions_table(decisions)
            )
            return _compute_exit_code(decisions)

        if args.command == "fleet":
            if not args.fleet_dir.is_dir():
                print(f"ERROR: fleet directory not found: {args.fleet_dir}", file=sys.stderr)
                return EXIT_CONFIG_ERROR
            node_dirs = sorted(p for p in args.fleet_dir.iterdir() if p.is_dir())
            if not node_dirs:
                print(f"ERROR: no node subdirectories found in {args.fleet_dir}", file=sys.stderr)
                return EXIT_CONFIG_ERROR
            now_utc = _parse_now(args.now)
            decisions = _evaluate_directories(
                node_dirs,
                rules_path=args.rules,
                db_path=args.db,
                execute=args.execute,
                now_utc=now_utc,
            )
            print(
                format_decisions_json(decisions)
                if args.format == "json"
                else format_decisions_table(decisions)
            )
            return _compute_exit_code(decisions)

        if args.command == "demo":
            fleet_dir = _default_fleet_fixtures_dir()
            if not fleet_dir.is_dir():
                print(f"ERROR: built-in fleet fixtures not found at {fleet_dir}", file=sys.stderr)
                return EXIT_CONFIG_ERROR
            node_dirs = sorted(p for p in fleet_dir.iterdir() if p.is_dir())
            base_time = datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC)
            rulebook = load_rulebook(args.rules)

            with PreflightStateStore(args.db) as store:
                pass1: list[GateDecision] = []
                for nd in node_dirs:
                    snap = load_node_snapshot(nd, expected_gpu_count=rulebook.expected_gpu_count)
                    raw_d, cd_s = evaluate_snapshot(
                        snap, rulebook, execute=args.execute, now_utc=base_time
                    )
                    pass1.append(
                        store.apply_and_record(
                            raw_d,
                            cooldown_seconds=cd_s,
                            flapping_window_seconds=rulebook.flapping_window_seconds,
                            flapping_threshold=rulebook.flapping_threshold,
                        )
                    )

                all_decisions = pass1
                if args.show_cooldown:
                    t2 = base_time + timedelta(seconds=60)
                    pass2: list[GateDecision] = []
                    for nd in node_dirs:
                        snap = load_node_snapshot(nd, expected_gpu_count=rulebook.expected_gpu_count)
                        raw_d, cd_s = evaluate_snapshot(
                            snap, rulebook, execute=args.execute, now_utc=t2
                        )
                        pass2.append(
                            store.apply_and_record(
                                raw_d,
                                cooldown_seconds=cd_s,
                                flapping_window_seconds=rulebook.flapping_window_seconds,
                                flapping_threshold=rulebook.flapping_threshold,
                            )
                        )
                    if args.format == "json":
                        print(
                            json.dumps(
                                {
                                    "pass_1_initial": json.loads(format_decisions_json(pass1)),
                                    "pass_2_plus_60s_cooldown": json.loads(
                                        format_decisions_json(pass2)
                                    ),
                                },
                                indent=2,
                            )
                        )
                    else:
                        print("=== PASS 1 (T+0s: Initial Fleet Pre-Flight Gate) ===")
                        print(format_decisions_table(pass1))
                        print("\n=== PASS 2 (T+60s: Re-run Demonstrating SQLite WAL Cooldown Dedup) ===")
                        print(format_decisions_table(pass2))
                    return _compute_exit_code(pass2)

            print(
                format_decisions_json(all_decisions)
                if args.format == "json"
                else format_decisions_table(all_decisions)
            )
            return _compute_exit_code(all_decisions)

        if args.command == "replay":
            rb = load_rulebook(args.rules)
            report = run_corpus_replay(args.manifest, rb)
            print(
                format_replay_json(report)
                if args.format == "json"
                else format_replay_table(report)
            )
            return EXIT_PASS if report.passed else EXIT_REPLAY_FAILURE

        if args.command == "diff-rules":
            base_rb = load_rulebook(args.base)
            cand_rb = load_rulebook(args.candidate)
            diff_report = diff_rulebooks(args.manifest, base_rb, cand_rb)
            print(
                format_diff_json(diff_report)
                if args.format == "json"
                else format_diff_table(diff_report)
            )
            return EXIT_PASS if diff_report.passed else EXIT_REPLAY_FAILURE

    except (
        RulebookValidationError,
        CorpusManifestError,
        ValueError,
        sqlite3.Error,
        OSError,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return EXIT_CONFIG_ERROR

    return EXIT_CONFIG_ERROR

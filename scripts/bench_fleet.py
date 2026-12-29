"""Benchmark end-to-end synthetic node evaluations against a temp SQLite WAL database.

Measures full per-node cost with cached local fixture reads: reading and parsing all five
diagnostic files, evaluating the TOML rulebook, and committing the decision via SQLite WAL
(`BEGIN IMMEDIATE`).
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
import tempfile
import time
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gpu_preflight_gate.engine import evaluate_snapshot
from gpu_preflight_gate.parsers import load_node_snapshot
from gpu_preflight_gate.rulebook import load_rulebook
from gpu_preflight_gate.store import PreflightStateStore


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = rank - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def run_benchmark(node_count: int) -> int:
    rulebook = load_rulebook(REPO_ROOT / "rulebook.toml")
    fleet_dir = REPO_ROOT / "fixtures" / "fleet"
    fixture_dirs = sorted(p for p in fleet_dir.iterdir() if p.is_dir())
    if not fixture_dirs:
        print(f"ERROR: no fixture directories found in {fleet_dir}", file=sys.stderr)
        return 2

    base_ts = datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC)
    latencies_ms: list[float] = []

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "bench_preflight.db"
        with PreflightStateStore(db_path) as store:
            if store.journal_mode != "wal":
                print(
                    f"ERROR: expected SQLite journal_mode=wal, got {store.journal_mode!r}",
                    file=sys.stderr,
                )
                return 2

            # One un-timed warmup evaluation to populate SQLite page cache and imports.
            warm_snap = load_node_snapshot(
                fixture_dirs[0], expected_gpu_count=rulebook.expected_gpu_count
            )
            warm_snap = replace(warm_snap, node_id="warmup-node")
            warm_dec, warm_cd = evaluate_snapshot(
                warm_snap, rulebook, execute=False, now_utc=base_ts
            )
            store.apply_and_record(
                warm_dec,
                cooldown_seconds=warm_cd,
                flapping_window_seconds=rulebook.flapping_window_seconds,
                flapping_threshold=rulebook.flapping_threshold,
            )

            t_total_start = time.perf_counter()
            for i in range(node_count):
                src_dir = fixture_dirs[i % len(fixture_dirs)]
                node_id = f"bench-{i:03d}-{src_dir.name}"
                ts = base_ts + timedelta(seconds=i + 1)

                t0 = time.perf_counter()
                snap = load_node_snapshot(
                    src_dir, expected_gpu_count=rulebook.expected_gpu_count
                )
                snap = replace(snap, node_id=node_id)
                dec, cd = evaluate_snapshot(snap, rulebook, execute=False, now_utc=ts)
                store.apply_and_record(
                    dec,
                    cooldown_seconds=cd,
                    flapping_window_seconds=rulebook.flapping_window_seconds,
                    flapping_threshold=rulebook.flapping_threshold,
                )
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            total_s = time.perf_counter() - t_total_start

    latencies_ms.sort()
    throughput = node_count / total_s if total_s > 0 else 0.0
    p50 = _percentile(latencies_ms, 50.0)
    p95 = _percentile(latencies_ms, 95.0)
    p99 = _percentile(latencies_ms, 99.0)
    total_ms = total_s * 1000.0

    print(
        f"Benchmark: {node_count} synthetic node evaluations "
        "(cached local fixture reads + parse + rule eval + SQLite WAL commit)"
    )
    print(f"  total_ms:       {total_ms:.2f}")
    print(f"  throughput:     {throughput:.1f} nodes/sec")
    print(f"  latency_p50_ms: {p50:.2f}")
    print(f"  latency_p95_ms: {p95:.2f}")
    print(f"  latency_p99_ms: {p99:.2f}")
    print(
        f"Environment: Python {platform.python_version()} | "
        f"{platform.system()} {platform.release()} ({platform.machine()}) | "
        f"{os.cpu_count() or 'unknown'} logical CPUs"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark gpu-preflight-gate with SQLite WAL.")
    parser.add_argument(
        "--nodes",
        type=int,
        default=100,
        help="Number of synthetic node evaluations to run (default: 100).",
    )
    args = parser.parse_args()
    if args.nodes <= 0:
        print("ERROR: --nodes must be positive", file=sys.stderr)
        return 2
    return run_benchmark(args.nodes)


if __name__ == "__main__":
    sys.exit(main())

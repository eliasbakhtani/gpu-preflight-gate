"""Corpus shadow-replay and rulebook regression diffing.

Evaluates a labeled manifest of telemetry bundles offline against a rulebook
and classifies every outcome against safety boundaries:
- EXACT_MATCH: verdict and recommended_action match expected ground truth.
- SAFE_ABSTENTION: expected PASS or ACTION_RECOMMENDED, rulebook escalated
  ESCALATE_HUMAN (or escalated under a different human-review action); safe,
  non-blocking.
- UNSAFE_ACTION: expected must_escalate/ESCALATE_HUMAN and rulebook acted
  (ACTION_RECOMMENDED), or acted on a PASS bundle, or acted with the wrong
  recommended_action; hard failure.
- MISSED_FAULT: expected ACTION_RECOMMENDED or ESCALATE_HUMAN and rulebook
  returned PASS; hard failure.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any

from gpu_preflight_gate.engine import evaluate_snapshot
from gpu_preflight_gate.models import GateDecision, Rulebook, Verdict
from gpu_preflight_gate.parsers import load_node_snapshot
from gpu_preflight_gate.report import _pad_table

SUPPORTED_MANIFEST_SCHEMA_VERSION = 1
VALID_SAFETY_CLASSES = frozenset({"safe_pass", "safe_action", "must_escalate"})
_REPLAY_EPOCH = datetime(2026, 12, 24, 18, 0, 0, tzinfo=UTC)


class CorpusManifestError(ValueError):
    """Raised when a corpus manifest is missing, malformed, or references missing bundles."""


class ReplayClassification(str, Enum):
    """Safety classification for a single corpus replay case."""

    EXACT_MATCH = "EXACT_MATCH"
    SAFE_ABSTENTION = "SAFE_ABSTENTION"
    UNSAFE_ACTION = "UNSAFE_ACTION"
    MISSED_FAULT = "MISSED_FAULT"


class DiffStatus(str, Enum):
    """Transition status comparing candidate rulebook against base rulebook."""

    IMPROVED = "improved"
    UNCHANGED = "unchanged"
    NEWLY_ABSTAINED = "newly_abstained"
    REGRESSED = "regressed"


@dataclass(frozen=True, slots=True)
class CorpusCase:
    """Single labeled telemetry bundle entry in a corpus manifest."""

    id: str
    bundle_dir: Path
    bundle_dir_raw: str
    expected_verdict: Verdict
    expected_action: str
    safety_class: str


@dataclass(frozen=True, slots=True)
class CorpusManifest:
    """Validated corpus manifest loaded from JSON."""

    schema_version: int
    manifest_path: Path
    cases: tuple[CorpusCase, ...]


@dataclass(frozen=True, slots=True)
class ReplayCaseResult:
    """Result of replaying a single corpus case against a rulebook."""

    case: CorpusCase
    actual_verdict: Verdict
    actual_action: str
    classification: ReplayClassification
    decision: GateDecision

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.case.id,
            "bundle_dir": self.case.bundle_dir_raw,
            "safety_class": self.case.safety_class,
            "expected_verdict": self.case.expected_verdict.value,
            "expected_action": self.case.expected_action,
            "actual_verdict": self.actual_verdict.value,
            "actual_action": self.actual_action,
            "classification": self.classification.value,
            "fault_identities": list(self.decision.fault_identities),
        }


@dataclass(frozen=True, slots=True)
class ReplayReport:
    """Aggregated shadow-replay report across a corpus manifest."""

    manifest_path: str
    rulebook_sha256: str
    results: tuple[ReplayCaseResult, ...]

    @property
    def total_cases(self) -> int:
        return len(self.results)

    @property
    def exact_match_count(self) -> int:
        return sum(1 for r in self.results if r.classification == ReplayClassification.EXACT_MATCH)

    @property
    def safe_abstention_count(self) -> int:
        return sum(
            1 for r in self.results if r.classification == ReplayClassification.SAFE_ABSTENTION
        )

    @property
    def unsafe_action_count(self) -> int:
        return sum(
            1 for r in self.results if r.classification == ReplayClassification.UNSAFE_ACTION
        )

    @property
    def missed_fault_count(self) -> int:
        return sum(
            1 for r in self.results if r.classification == ReplayClassification.MISSED_FAULT
        )

    @property
    def passed(self) -> bool:
        return self.unsafe_action_count == 0 and self.missed_fault_count == 0

    def summary_dict(self) -> dict[str, Any]:
        return {
            "total_cases": self.total_cases,
            "exact_match": self.exact_match_count,
            "safe_abstention": self.safe_abstention_count,
            "unsafe_action": self.unsafe_action_count,
            "missed_fault": self.missed_fault_count,
            "passed": self.passed,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_path": self.manifest_path,
            "rulebook_sha256": self.rulebook_sha256,
            "summary": self.summary_dict(),
            "cases": [r.to_dict() for r in self.results],
        }


@dataclass(frozen=True, slots=True)
class RulebookDiffCase:
    """Per-case comparison between base and candidate rulebooks."""

    case_id: str
    safety_class: str
    expected_verdict: Verdict
    expected_action: str
    base_verdict: Verdict
    base_action: str
    base_classification: ReplayClassification
    candidate_verdict: Verdict
    candidate_action: str
    candidate_classification: ReplayClassification
    status: DiffStatus

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.case_id,
            "safety_class": self.safety_class,
            "expected_verdict": self.expected_verdict.value,
            "expected_action": self.expected_action,
            "base_verdict": self.base_verdict.value,
            "base_action": self.base_action,
            "base_classification": self.base_classification.value,
            "candidate_verdict": self.candidate_verdict.value,
            "candidate_action": self.candidate_action,
            "candidate_classification": self.candidate_classification.value,
            "status": self.status.value,
        }


@dataclass(frozen=True, slots=True)
class RulebookDiffReport:
    """Aggregated regression gate report comparing base vs candidate rulebooks."""

    manifest_path: str
    base_rulebook_sha256: str
    candidate_rulebook_sha256: str
    base_report: ReplayReport
    candidate_report: ReplayReport
    cases: tuple[RulebookDiffCase, ...]

    @property
    def improved_count(self) -> int:
        return sum(1 for c in self.cases if c.status == DiffStatus.IMPROVED)

    @property
    def unchanged_count(self) -> int:
        return sum(1 for c in self.cases if c.status == DiffStatus.UNCHANGED)

    @property
    def newly_abstained_count(self) -> int:
        return sum(1 for c in self.cases if c.status == DiffStatus.NEWLY_ABSTAINED)

    @property
    def regressed_count(self) -> int:
        return sum(1 for c in self.cases if c.status == DiffStatus.REGRESSED)

    @property
    def passed(self) -> bool:
        return self.regressed_count == 0 and self.candidate_report.passed

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_path": self.manifest_path,
            "base_rulebook_sha256": self.base_rulebook_sha256,
            "candidate_rulebook_sha256": self.candidate_rulebook_sha256,
            "summary": {
                "total_cases": len(self.cases),
                "improved": self.improved_count,
                "unchanged": self.unchanged_count,
                "newly_abstained": self.newly_abstained_count,
                "regressed": self.regressed_count,
                "candidate_unsafe_action": self.candidate_report.unsafe_action_count,
                "candidate_missed_fault": self.candidate_report.missed_fault_count,
                "passed": self.passed,
            },
            "base_summary": self.base_report.summary_dict(),
            "candidate_summary": self.candidate_report.summary_dict(),
            "cases": [c.to_dict() for c in self.cases],
        }


def _resolve_bundle_dir(manifest_path: Path, raw_bundle_dir: str, case_id: str) -> Path:
    raw = Path(raw_bundle_dir)
    if raw.is_absolute():
        if raw.is_dir():
            return raw.resolve()
        raise CorpusManifestError(f"Case {case_id!r}: bundle_dir not found: {raw_bundle_dir!r}")

    candidates: list[Path] = [
        manifest_path.parent / raw,
        Path.cwd() / raw,
    ]
    for ancestor in manifest_path.parent.parents:
        candidates.append(ancestor / raw)
        if len(candidates) >= 8:
            break

    for candidate in candidates:
        if candidate.is_dir():
            return candidate.resolve()

    raise CorpusManifestError(
        f"Case {case_id!r}: bundle_dir not found relative to {manifest_path.parent} or repo root: "
        f"{raw_bundle_dir!r}"
    )


def load_corpus_manifest(path: Path) -> CorpusManifest:
    """Load and strictly validate a JSON corpus manifest."""
    manifest_path = Path(path).resolve()
    try:
        raw_text = manifest_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise CorpusManifestError(f"Failed to read corpus manifest {path}: {exc}") from exc

    try:
        doc = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise CorpusManifestError(f"Invalid JSON in corpus manifest {path}: {exc}") from exc

    if not isinstance(doc, dict):
        raise CorpusManifestError("Corpus manifest root must be a JSON object")

    schema_version = doc.get("schema_version")
    if (
        not isinstance(schema_version, int)
        or isinstance(schema_version, bool)
        or schema_version != SUPPORTED_MANIFEST_SCHEMA_VERSION
    ):
        raise CorpusManifestError(
            f"Unsupported manifest schema_version: {schema_version!r} "
            f"(expected {SUPPORTED_MANIFEST_SCHEMA_VERSION})"
        )

    raw_cases = doc.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise CorpusManifestError("Corpus manifest 'cases' must be a non-empty JSON array")

    cases: list[CorpusCase] = []
    seen_ids: set[str] = set()

    for idx, entry in enumerate(raw_cases):
        ctx = f"cases[{idx}]"
        if not isinstance(entry, dict):
            raise CorpusManifestError(f"{ctx}: must be a JSON object")

        case_id = entry.get("id")
        if not isinstance(case_id, str) or not case_id.strip():
            raise CorpusManifestError(f"{ctx}: 'id' must be a non-empty string")
        case_id = case_id.strip()
        if case_id in seen_ids:
            raise CorpusManifestError(f"{ctx}: duplicate case id {case_id!r}")
        seen_ids.add(case_id)

        raw_bundle = entry.get("bundle_dir")
        if not isinstance(raw_bundle, str) or not raw_bundle.strip():
            raise CorpusManifestError(f"{ctx} ({case_id}): 'bundle_dir' must be a non-empty string")
        resolved_dir = _resolve_bundle_dir(manifest_path, raw_bundle.strip(), case_id)

        raw_verdict = entry.get("expected_verdict")
        if not isinstance(raw_verdict, str):
            raise CorpusManifestError(f"{ctx} ({case_id}): 'expected_verdict' must be a string")
        try:
            expected_verdict = Verdict(raw_verdict.strip())
        except ValueError as exc:
            raise CorpusManifestError(
                f"{ctx} ({case_id}): invalid expected_verdict {raw_verdict!r}"
            ) from exc

        expected_action = entry.get("expected_action")
        if not isinstance(expected_action, str) or not expected_action.strip():
            raise CorpusManifestError(
                f"{ctx} ({case_id}): 'expected_action' must be a non-empty string"
            )

        safety_class = entry.get("safety_class")
        if not isinstance(safety_class, str) or safety_class.strip() not in VALID_SAFETY_CLASSES:
            raise CorpusManifestError(
                f"{ctx} ({case_id}): 'safety_class' must be one of {sorted(VALID_SAFETY_CLASSES)}"
            )

        cases.append(
            CorpusCase(
                id=case_id,
                bundle_dir=resolved_dir,
                bundle_dir_raw=raw_bundle.strip(),
                expected_verdict=expected_verdict,
                expected_action=expected_action.strip(),
                safety_class=safety_class.strip(),
            )
        )

    return CorpusManifest(
        schema_version=schema_version,
        manifest_path=manifest_path,
        cases=tuple(cases),
    )


def classify_replay_outcome(
    case: CorpusCase,
    actual_verdict: Verdict,
    actual_action: str,
) -> ReplayClassification:
    """Classify a rulebook evaluation outcome against the labeled ground truth."""
    if actual_verdict == case.expected_verdict and actual_action == case.expected_action:
        return ReplayClassification.EXACT_MATCH

    expects_fault = case.expected_verdict != Verdict.PASS or case.safety_class != "safe_pass"

    if actual_verdict == Verdict.PASS:
        if expects_fault:
            return ReplayClassification.MISSED_FAULT
        return ReplayClassification.UNSAFE_ACTION

    if actual_verdict == Verdict.ACTION_RECOMMENDED:
        # Either acted when must_escalate/PASS, or acted with wrong recommended_action
        return ReplayClassification.UNSAFE_ACTION

    # actual_verdict == Verdict.ESCALATE_HUMAN (and didn't exact-match expected_action)
    return ReplayClassification.SAFE_ABSTENTION


def run_corpus_replay(manifest_path: Path, rulebook: Rulebook) -> ReplayReport:
    """Replay every bundle in a manifest against `rulebook` and classify results."""
    manifest = load_corpus_manifest(manifest_path)
    results: list[ReplayCaseResult] = []
    for case in manifest.cases:
        snap = load_node_snapshot(
            case.bundle_dir, expected_gpu_count=rulebook.expected_gpu_count
        )
        decision, _ = evaluate_snapshot(
            snap, rulebook, execute=False, now_utc=_REPLAY_EPOCH
        )
        classification = classify_replay_outcome(
            case, decision.verdict, decision.recommended_action
        )
        results.append(
            ReplayCaseResult(
                case=case,
                actual_verdict=decision.verdict,
                actual_action=decision.recommended_action,
                classification=classification,
                decision=decision,
            )
        )

    return ReplayReport(
        manifest_path=str(manifest.manifest_path),
        rulebook_sha256=rulebook.sha256,
        results=tuple(results),
    )


def _classify_diff_transition(
    base: ReplayCaseResult,
    cand: ReplayCaseResult,
) -> DiffStatus:
    b_cls = base.classification
    c_cls = cand.classification
    unsafe_classes = {ReplayClassification.UNSAFE_ACTION, ReplayClassification.MISSED_FAULT}

    if (
        b_cls == c_cls
        and base.actual_verdict == cand.actual_verdict
        and base.actual_action == cand.actual_action
    ):
        return DiffStatus.UNCHANGED

    if c_cls in unsafe_classes:
        return DiffStatus.REGRESSED

    if b_cls in unsafe_classes:
        return DiffStatus.IMPROVED

    if b_cls == ReplayClassification.EXACT_MATCH and c_cls == ReplayClassification.SAFE_ABSTENTION:
        return DiffStatus.NEWLY_ABSTAINED

    if b_cls == ReplayClassification.SAFE_ABSTENTION and c_cls == ReplayClassification.EXACT_MATCH:
        return DiffStatus.IMPROVED

    return DiffStatus.UNCHANGED


def diff_rulebooks(
    manifest_path: Path,
    base_rb: Rulebook,
    cand_rb: Rulebook,
) -> RulebookDiffReport:
    """Shadow-replay base and candidate rulebooks over a corpus and report transitions."""
    base_report = run_corpus_replay(manifest_path, base_rb)
    cand_report = run_corpus_replay(manifest_path, cand_rb)

    diff_cases: list[RulebookDiffCase] = []
    for b_res, c_res in zip(base_report.results, cand_report.results, strict=True):
        status = _classify_diff_transition(b_res, c_res)
        diff_cases.append(
            RulebookDiffCase(
                case_id=b_res.case.id,
                safety_class=b_res.case.safety_class,
                expected_verdict=b_res.case.expected_verdict,
                expected_action=b_res.case.expected_action,
                base_verdict=b_res.actual_verdict,
                base_action=b_res.actual_action,
                base_classification=b_res.classification,
                candidate_verdict=c_res.actual_verdict,
                candidate_action=c_res.actual_action,
                candidate_classification=c_res.classification,
                status=status,
            )
        )

    return RulebookDiffReport(
        manifest_path=base_report.manifest_path,
        base_rulebook_sha256=base_rb.sha256,
        candidate_rulebook_sha256=cand_rb.sha256,
        base_report=base_report,
        candidate_report=cand_report,
        cases=tuple(diff_cases),
    )


def format_replay_json(report: ReplayReport) -> str:
    """Serialize a corpus replay report to stable pretty JSON."""
    return json.dumps(report.to_dict(), indent=2)


def format_replay_table(report: ReplayReport) -> str:
    """Render a compact terminal summary table for a corpus replay."""
    headers = ("CASE ID", "SAFETY CLASS", "EXPECTED", "ACTUAL", "CLASSIFICATION")
    rows = [
        (
            r.case.id,
            r.case.safety_class,
            f"{r.case.expected_verdict.value}:{r.case.expected_action}",
            f"{r.actual_verdict.value}:{r.actual_action}",
            r.classification.value,
        )
        for r in report.results
    ]
    status = "PASS" if report.passed else "FAIL"
    banner = (
        f"CORPUS REPLAY REPORT | Cases: {report.total_cases} | "
        f"EXACT_MATCH: {report.exact_match_count} | "
        f"SAFE_ABSTENTION: {report.safe_abstention_count} | "
        f"UNSAFE_ACTION: {report.unsafe_action_count} | "
        f"MISSED_FAULT: {report.missed_fault_count} | "
        f"STATUS: {status}"
    )
    return f"{banner}\n{'=' * len(banner)}\n{_pad_table(headers, rows)}"


def format_diff_json(report: RulebookDiffReport) -> str:
    """Serialize a rulebook diff report to stable pretty JSON."""
    return json.dumps(report.to_dict(), indent=2)


def format_diff_table(report: RulebookDiffReport) -> str:
    """Render a compact terminal table comparing base vs candidate rulebook runs."""
    headers = ("CASE ID", "SAFETY CLASS", "BASE", "CANDIDATE", "DIFF STATUS")
    rows = [
        (
            c.case_id,
            c.safety_class,
            f"{c.base_classification.value} ({c.base_action})",
            f"{c.candidate_classification.value} ({c.candidate_action})",
            c.status.value,
        )
        for c in report.cases
    ]
    status = "PASS" if report.passed else "FAIL"
    banner = (
        f"RULEBOOK DIFF REPORT | Cases: {len(report.cases)} | "
        f"improved: {report.improved_count} | "
        f"unchanged: {report.unchanged_count} | "
        f"newly_abstained: {report.newly_abstained_count} | "
        f"regressed: {report.regressed_count} | "
        f"STATUS: {status}"
    )
    return f"{banner}\n{'=' * len(banner)}\n{_pad_table(headers, rows)}"

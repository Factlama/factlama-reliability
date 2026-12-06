"""Builds the metadata-only `ReliabilityEvent` projection
(`storage.models.OutboxEvent`) delivered from Reliability's outbox to
Observability's ingress (G6, not yet built) from a committed
`VerificationResult`. Never carries prompt/response/evidence bodies
(CONTRACTS.md) -- only references, scores, and usage.
"""

import uuid
from collections import Counter
from datetime import datetime, timezone

from core.scoring import contributing_attempts
from schemas.judge_routing import JudgeSummary
from schemas.verification import Attempt, VerificationResult
from storage.models import CLAIM_FINDING_STATUSES, ClaimFinding, ClaimSummary, OutboxEvent

_NONE_CALIBRATION_CLASS = "NONE"
_MIXED = "MIXED"


def _contributing(result: VerificationResult) -> list[Attempt]:
    """The completed attempts that supplied this result's final claim
    findings -- `core.scoring.contributing_attempts` is the single
    definition, so an event's calibration and qualification describe the
    same evaluators the result's own scores were stamped with. ADR-026
    finding 4: for a staged result that includes a deterministic stage,
    this restores the baseline class the LLM-only `provenance.attempts`
    list cannot express, and reports MIXED when both stages contributed
    different classes."""
    return contributing_attempts(
        result.claims, result.provenance.attempts, result.provenance.deterministic_attempts
    )


def _calibration_fields(result: VerificationResult) -> tuple[str, list[str]]:
    """CONTRACTS.md: "When multiple valid attempts from different classes
    contribute, event calibration_class=MIXED, calibration_classes[] lists
    each class." Only `COMPLETED` attempts count as a real contributing
    judgment -- a `FAILED` dispatch attempt's calibration_class describes
    the provider that failed, not a judgment that contributed to this
    result."""
    classes = sorted({a.calibration_class for a in _contributing(result)})
    if not classes:
        return _NONE_CALIBRATION_CLASS, []
    if len(classes) == 1:
        return classes[0], []
    return _MIXED, classes


def _qualification_status(result: VerificationResult) -> str:
    """Same MIXED convention as calibration_class
    (`common.schema.json`'s `QualificationStatusOrMixed`)."""
    statuses = sorted({a.qualification_status.value for a in _contributing(result)})
    if not statuses:
        return "UNQUALIFIED"
    if len(statuses) == 1:
        return statuses[0]
    return _MIXED


def _claim_summary(result: VerificationResult) -> ClaimSummary:
    """ADR-022: derive the non-content claim projection.

    Carries only each claim's `claim_id`, normalized finding status and
    bounded `rationale_code` -- never `ClaimVerification.text` (even when
    `text_status == AVAILABLE`), never its free-form `rationale`, never
    `evidence_ids`. Evidence IDs are deliberately excluded too: they are
    references rather than bodies, but ADR-022's projection does not list
    them and the wire schema's `additionalProperties: false` would reject
    them anyway.

    A claim whose verdict is not one of ADR-022's four finding statuses
    (`NOT_APPLICABLE`, or `DISPUTED`, which this pipeline cannot produce
    at claim level today -- see `schemas.claims.ClaimVerdict`) is omitted
    from `findings` but still counted in `total_claim_count`, so the
    consumer can always derive how many claims produced no finding. This
    is why `total_claim_count` is the length of `result.claims`, not of
    `findings`."""
    findings: dict[str, ClaimFinding] = {}
    for claim in result.claims:
        if claim.verdict.value not in CLAIM_FINDING_STATUSES:
            continue
        findings[claim.claim_id] = ClaimFinding(
            status=claim.verdict.value, rationale_code=claim.rationale_code.value
        )
    return ClaimSummary(total_claim_count=len(result.claims), findings=findings)


def _judge_summary(result: VerificationResult) -> JudgeSummary | None:
    routing = result.provenance.judge_routing
    coverage = result.provenance.judge_coverage
    if routing is None or coverage is None:
        return None
    stages = [claim.assessment.judge for claim in result.claims if claim.assessment is not None]
    counts = Counter(stage.status for stage in stages)
    return JudgeSummary(
        mode=routing.mode,
        coverage=coverage,
        judged=counts["JUDGED"],
        unavailable=counts["UNAVAILABLE"],
        failed=counts["FAILED"],
        uncertain=counts["UNCERTAIN"],
        budget_exhausted=sum(
            stage.status == "UNAVAILABLE" and stage.reason == "BUDGET_EXHAUSTED" for stage in stages
        ),
    )


def build_outbox_event(result: VerificationResult) -> OutboxEvent:
    calibration_class, calibration_classes = _calibration_fields(result)
    return OutboxEvent(
        event_id=f"event_{uuid.uuid4().hex[:16]}",
        tenant_id=result.tenant_id,
        evaluation_id=result.evaluation_id,
        occurred_at=datetime.now(timezone.utc),
        status=result.status.value,
        verdict=result.verdict.value,
        scores=result.scores,
        evaluator_version=result.provenance.evaluator_version,
        calibration_class=calibration_class,
        qualification_status=_qualification_status(result),
        usage_summary=result.usage_summary,
        project_id=result.project_id,
        application_id=result.application_id,
        application_context_version=result.provenance.application_context_version,
        interaction_id=result.interaction_id,
        trace_id=result.trace_id,
        span_id=result.span_id,
        calibration_classes=calibration_classes,
        claim_summary=_claim_summary(result),
        judge_summary=_judge_summary(result),
    )

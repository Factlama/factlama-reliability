"""ADR-026 review finding 4: staged results keep their baseline attribution.

A staged result reserves `provenance.attempts` for LLM dispatches, which is
what budget reconciliation counts. Before this change the baseline attempt
behind an unjudged claim had nowhere to go: adding `disable_judge_call` to
an otherwise identical request emptied `attempts`, cleared every claim's
`contributing_judgments`, and made the outbox event report
`calibration_class='NONE'` for an evaluation a real evaluator produced.

The owner's direction (2026-12-05) is a separate
`provenance.deterministic_attempts` collection, with scores and the outbox
projection both deriving from the same set of completed attempts that
supplied the final claim findings.

Scope: the explicit-disable path runs end to end through the real
`local_selective_verifier()`. The mixed-stage and superseded cases are
asserted on constructed staged results, since producing a real judge
judgment needs the PostgreSQL ledger and a provider transport --
`tests/conformance/test_adr026_selective_entrypoints.py` owns that.
"""

import asyncio
import copy
import importlib.util
import json
import os
import sys
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from core.judge_routing import JudgeRouter
from core.scoring import (
    CLAIM_DERIVED_SCORES,
    aggregate_calibration,
    baseline_failures_explain_findings,
    contributing_attempts,
)
from core.selective_verification import SelectiveVerifier, local_selective_verifier
from core.verifier import Verifier
from judges.port import (
    CancellationToken,
    JudgeError,
    JudgeErrorCode,
    JudgeProvider,
    JudgeRequest,
    JudgeResult,
)
from schemas.claims import (
    ClaimAssessment,
    ClaimFinding,
    ClaimVerdict,
    ClaimVerification,
    ContributingJudgment,
    JudgeStage,
    RationaleCode,
)
from schemas.judge_routing import JudgeRoutingDecision
from schemas.tenancy import TenantContext
from schemas.verification import (
    AbstentionReason,
    Attempt,
    AttemptOutcome,
    Provenance,
    QualificationStatus,
    ResultStatus,
    ScoreStatus,
    VerificationMode,
    VerificationRequest,
    VerificationResult,
)
from worker.outbox import build_outbox_event

T0 = datetime(2026, 12, 5, tzinfo=timezone.utc)


def _request(**fields: object) -> VerificationRequest:
    return VerificationRequest(
        request_id="req-deterministic-attribution",
        project_id="proj-a",
        application_id="app-a",
        answer="Paris is the capital of France.",
        evidence=[{"evidence_id": "e1", "content": "Paris is the capital of France."}],
        **fields,
    )


def _attempt(attempt_id: str, claim_id: str | None, calibration_class: str) -> Attempt:
    return Attempt(
        attempt_id=attempt_id,
        claim_id=claim_id,
        provider_id="local-baseline",
        configuration_version="local.001",
        qualification_status=QualificationStatus.QUALIFIED,
        calibration_class=calibration_class,
        outcome=AttemptOutcome.COMPLETED,
        started_at=T0,
        completed_at=T0 + timedelta(seconds=1),
    )


def _claim(claim_id: str, *, judged_by: str | None = None) -> ClaimVerification:
    return ClaimVerification(
        claim_id=claim_id,
        verdict=ClaimVerdict.SUPPORTED,
        rationale_code=RationaleCode.DIRECT_SUPPORT,
        evidence_ids=["e1"],
        contributing_judgments=(
            [
                ContributingJudgment(
                    attempt_id=judged_by,
                    verdict=ClaimVerdict.SUPPORTED,
                    evidence_ids=["e1"],
                    rationale_code=RationaleCode.DIRECT_SUPPORT,
                )
            ]
            if judged_by is not None
            else []
        ),
    )


def test_explicit_disable_records_the_baseline_attempt_against_its_claim() -> None:
    tenant = TenantContext(tenant_id="tenant-a", project_id="proj-a", application_id="app-a")
    plain = Verifier().verify(_request(), tenant_id="tenant-a")
    staged = asyncio.run(
        local_selective_verifier().verify(_request(disable_judge_call=True), tenant)
    )

    # `attempts` stays the dispatch list: no judge ran, so it is empty.
    assert staged.provenance.attempts == []
    recorded = staged.provenance.deterministic_attempts
    assert recorded is not None
    # One entry per claim, in claim order, each with its own identity.
    assert [attempt.claim_id for attempt in recorded] == [c.claim_id for c in staged.claims]
    assert len({attempt.attempt_id for attempt in recorded}) == len(recorded)
    assert all(attempt.attempt_id for attempt in recorded)
    # Evaluator configuration, qualification, calibration and outcome are
    # the baseline stage's own, compared positionally against the plain
    # path's attempt for the same claim. The attempt *ID* is deliberately
    # not compared across these two runs: the local producer mints a fresh
    # random ID per evaluation, so equal IDs would only mean the two runs
    # collided. That the staged collection reuses the baseline stage's ID
    # rather than minting a second one is visible where a dispatch and a
    # baseline attempt coexist for one claim --
    # `tests/conformance/test_adr026_selective_entrypoints.py`.
    assert len(plain.provenance.attempts) == len(recorded)
    for attempt, source in zip(recorded, plain.provenance.attempts, strict=True):
        assert (attempt.provider_id, attempt.configuration_version) == (
            source.provider_id,
            source.configuration_version,
        )
        assert attempt.qualification_status is source.qualification_status
        assert attempt.calibration_class == source.calibration_class
        assert attempt.outcome is source.outcome
        assert attempt.started_at <= attempt.completed_at
        # A baseline assessment is not a dispatch.
        assert attempt.send_state is None and attempt.profile_id is None


def test_the_outbox_event_reports_the_baseline_class_again_for_explicit_disable() -> None:
    tenant = TenantContext(tenant_id="tenant-a", project_id="proj-a", application_id="app-a")
    plain = build_outbox_event(Verifier().verify(_request(), tenant_id="tenant-a"))
    staged = build_outbox_event(
        asyncio.run(local_selective_verifier().verify(_request(disable_judge_call=True), tenant))
    )

    assert staged.calibration_class == plain.calibration_class != "NONE"
    assert staged.qualification_status == plain.qualification_status
    assert staged.calibration_classes == []


def test_both_stages_contributing_report_mixed_and_keep_the_superseded_attempt() -> None:
    claims = [_claim("c1", judged_by="attempt-c1"), _claim("c2")]
    dispatches = [_attempt("attempt-c1", "c1", "class-judge")]
    baseline = [
        _attempt("baseline-c1", "c1", "class-local"),  # superseded by the judgment above
        _attempt("baseline-c2", "c2", "class-local"),
    ]

    contributing = contributing_attempts(claims, dispatches, baseline)

    # c1's finding came from the judge, c2's from the baseline. The
    # superseded baseline attempt is not among the contributors...
    assert [attempt.attempt_id for attempt in contributing] == ["attempt-c1", "baseline-c2"]
    assert {attempt.calibration_class for attempt in contributing} == {
        "class-judge",
        "class-local",
    }
    # ...but it is still recorded for audit: the caller passed it in and
    # nothing here removes it from provenance.
    assert "baseline-c1" in {attempt.attempt_id for attempt in baseline}


def test_a_failed_baseline_attempt_does_not_contribute() -> None:
    failed = _attempt("baseline-c1", "c1", "class-local").model_copy(
        update={"outcome": AttemptOutcome.FAILED, "error": "UNAVAILABLE"}
    )

    assert contributing_attempts([_claim("c1")], [], [failed]) == []


def test_a_result_without_a_deterministic_collection_is_derived_exactly_as_before() -> None:
    # The non-staged producers put every contributing attempt in `attempts`
    # and this must not start reading claim links there: a result with no
    # deterministic collection keeps the previous rule.
    unreferenced = _attempt("attempt-x", None, "class-legacy")

    assert contributing_attempts([_claim("c1")], [unreferenced], None) == [unreferenced]


def test_a_plain_result_omits_the_collection_entirely() -> None:
    plain = Verifier().verify(_request(), tenant_id="tenant-a")

    assert plain.provenance.deterministic_attempts is None
    assert (
        "deterministic_attempts"
        not in plain.model_dump(mode="json", exclude_none=True)["provenance"]
    )


def test_one_attempt_id_cannot_stand_behind_two_claims() -> None:
    """Follow-up review (2026-12-05): keying uniqueness on (claim, attempt)
    let one ID be reused across claims, which reads as a single assessment
    having produced both findings. Identity is unique across the result."""
    shared = [_attempt("baseline-shared", "c1", "class-local")]
    shared.append(shared[0].model_copy(update={"claim_id": "c2"}))

    with pytest.raises(ValidationError, match="unique across the result"):
        _provenance(deterministic_attempts=shared)

    # Distinct identities for the same two claims are fine.
    _provenance(
        deterministic_attempts=[
            _attempt("baseline-c1", "c1", "class-local"),
            _attempt("baseline-c2", "c2", "class-local"),
        ]
    )


def test_a_deterministic_attempt_cannot_reuse_a_dispatch_id() -> None:
    with pytest.raises(ValidationError, match="unique across the result"):
        _provenance(
            attempts=[_attempt("attempt-c1", "c1", "class-judge")],
            deterministic_attempts=[_attempt("attempt-c1", "c1", "class-local")],
        )


def test_two_deterministic_classes_withhold_the_measured_aggregate() -> None:
    """Two local evaluators pool just as badly as a local evaluator and an
    LLM judge -- the mixture is not inferred from a judgment being present."""
    claims = [_claim("c1"), _claim("c2")]
    one_class = [
        _attempt("baseline-c1", "c1", "class-local"),
        _attempt("baseline-c2", "c2", "class-local"),
    ]
    two_classes = [
        one_class[0],
        _attempt("baseline-c2", "c2", "class-other"),
    ]

    assert aggregate_calibration(claims, [], one_class) == ("class-local", False)
    assert aggregate_calibration(claims, [], two_classes) == (None, True)


def test_a_finding_from_an_unrecorded_stage_withholds_rather_than_assuming_one_class() -> None:
    staged = [
        _staged_claim("c1", judged_by="attempt-c1"),
        _staged_claim("c2"),  # deterministic finding, no baseline attempt recorded
    ]

    # The judge class is the only one known, so it is still reported -- but
    # the unknown second contributor withholds every measured score, which
    # is what stops the two from being pooled.
    assert aggregate_calibration(
        staged, [_attempt("attempt-c1", "c1", "class-judge")], [_attempt("baseline-c1", "c1", "x")]
    ) == ("class-judge", True)


def _provenance(
    *, attempts: list[Attempt] | None = None, deterministic_attempts: list[Attempt] | None = None
) -> Provenance:
    return Provenance(
        evaluator_id="reliability-verifier",
        evaluator_version="0.1",
        mode=VerificationMode.STANDARD,
        routing_profile_version="standard.002",
        judge_routing=JudgeRoutingDecision(mode="DETERMINISTIC_ONLY", reason="REQUEST_DISABLED"),
        judge_coverage="NOT_REQUIRED",
        started_at=T0,
        completed_at=T0 + timedelta(seconds=1),
        attempts=attempts or [],
        deterministic_attempts=deterministic_attempts,
    )


def _staged_claim(claim_id: str, *, judged_by: str | None = None) -> ClaimVerification:
    """A claim carrying the staged `assessment` the selective path adds."""
    finding = ClaimFinding(
        verdict=ClaimVerdict.SUPPORTED,
        evidence_ids=["e1"],
        rationale_code=RationaleCode.DIRECT_SUPPORT,
    )
    return _claim(claim_id, judged_by=judged_by).model_copy(
        update={
            "assessment": ClaimAssessment(
                deterministic=finding,
                usable_evidence=True,
                judge=JudgeStage(
                    status="JUDGED" if judged_by else "UNAVAILABLE",
                    trigger="FORCED",
                    attempt_id=judged_by,
                    send_state="SENT" if judged_by else None,
                    reason=None if judged_by else "PROVIDER_INELIGIBLE",
                    judgment=finding if judged_by else None,
                ),
            )
        }
    )


def test_a_failed_baseline_attempt_attributes_nothing_it_cannot_classify() -> None:
    """Follow-up review (2026-12-05): the failed row satisfied the
    attribution check while the contributor set excluded it, so an unknown
    class read as "not mixed". Attribution and classes come from one set."""
    completed = _attempt("baseline-c1", "c1", "class-local")
    failed = _attempt("baseline-c2", "c2", "class-local").model_copy(
        update={"outcome": AttemptOutcome.FAILED, "error": "UNAVAILABLE"}
    )
    staged = [_staged_claim("c1"), _staged_claim("c2")]

    assert aggregate_calibration(staged, [], [completed, failed]) == ("class-local", True)
    # Both attempts stay recorded; only the completed one attributes.
    assert [
        attempt.attempt_id for attempt in contributing_attempts(staged, [], [completed, failed])
    ] == ["baseline-c1"]


def test_a_known_deterministic_class_beside_an_unrecorded_one_withholds_without_any_judge() -> None:
    staged = [_staged_claim("c1"), _staged_claim("c2")]
    only_c1 = [_attempt("baseline-c1", "c1", "class-local")]

    assert aggregate_calibration(staged, [], only_c1) == ("class-local", True)


@pytest.mark.parametrize(
    "fixture",
    [
        "adr026_deterministic_single_class_measured",
        "adr026_deterministic_two_classes_withheld",
        "adr026_deterministic_attempts_disabled",
        "adr026_deterministic_attempts_mixed",
    ],
)
def test_the_withhold_decision_agrees_with_the_canonical_mixed_rule(fixture: str) -> None:
    """The producer withholds measured scores and the canonical validator
    rejects them for the same results -- derived independently, in two
    repositories, from the same definition of a completed final
    contributor. Each canonical fixture is replayed with its scores forced
    to MEASURED: the validator must reject exactly when the producer would
    have withheld."""
    canonical = _canonical_fixture(fixture)
    if canonical is None:
        pytest.skip("contracts/v0.1 examples not found next to this checkout")
    document, validator = canonical
    result = VerificationResult(**document)

    _, withhold = aggregate_calibration(
        result.claims, result.provenance.attempts, result.provenance.deterministic_attempts
    )

    forced = copy.deepcopy(document)
    forced["scores"] = {
        "groundedness": {
            "value": 1.0,
            "status": "MEASURED",
            "method_version": "groundedness-0.1",
            "calibration_class": "class-local-001",
        }
    }
    rejected = any("measured aggregate scores" in error for error in validator(forced))
    assert rejected == withhold


def _canonical_fixture(
    name: str,
) -> tuple[dict, Callable[[dict], list[str]]] | None:
    """One canonical `verification_result` example plus the architecture
    repo's own semantic checker for it -- the authority both sides are
    being compared against. Resolved like `tests/test_wire_output_schema.py`
    resolves `contracts/v0.1`."""
    env = os.environ.get("FACTLAMA_CONTRACTS_DIR")
    contracts = (
        Path(env).parent
        if env
        else Path(__file__).resolve().parents[2] / "factlama-architecture" / "contracts"
    )
    example = contracts / "v0.1" / "examples" / "valid" / "verification_result" / f"{name}.json"
    script = contracts / "validate.py"
    if not example.is_file() or not script.is_file():
        return None
    spec = importlib.util.spec_from_file_location("canonical_contract_validate", script)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(contracts))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(contracts))
    return json.loads(example.read_text()), module._semantic_errors_verification_result


class _TimingOutBaseline(JudgeProvider):
    """A baseline evaluator whose every call times out, so the evaluation
    records attempts that completed nothing."""

    @property
    def name(self) -> str:
        return "timing-out-baseline"

    def evaluate(
        self, request: JudgeRequest, deadline: float, cancellation: CancellationToken
    ) -> JudgeResult:
        return JudgeResult(error=JudgeError(code=JudgeErrorCode.TIMEOUT, message="timed out"))


def _measured(result: VerificationResult) -> set[str]:
    return {name for name, score in result.scores.items() if score.status is ScoreStatus.MEASURED}


def _zero_contributor_request() -> VerificationRequest:
    return _request(
        citations=[{"citation_id": "cit-1", "evidence_id": "e1", "claim_id": "c1"}],
    )


def test_zero_completed_contributors_withholds_claim_derived_scores_on_both_paths() -> None:
    """Follow-up review (2026-12-05): with every recorded attempt failed,
    no evaluator stands behind the claim verdicts, so the claim-ratio
    dimensions are arithmetic in class NONE. They are withheld; the
    structurally measured citation score is independent and stays."""
    failing = Verifier(model_provider=_TimingOutBaseline())
    tenant = TenantContext(tenant_id="tenant-a", project_id="proj-a", application_id="app-a")
    selective = SelectiveVerifier(JudgeRouter([], enabled=False), deterministic=failing)

    plain = failing.verify(_zero_contributor_request(), tenant_id="tenant-a")
    staged = asyncio.run(
        selective.verify(
            _zero_contributor_request().model_copy(update={"disable_judge_call": True}), tenant
        )
    )

    for result in (plain, staged):
        assert _measured(result).isdisjoint(CLAIM_DERIVED_SCORES)
        assert "citation_support" in _measured(result)
    # Owner decision (2026-12-05): recorded baseline failures that account
    # for every applicable finding are PROVIDER_FAILURE on both paths --
    # nothing assessed these claims, so this is not "assessed and found
    # nothing".
    assert plain.abstention_reason is AbstentionReason.PROVIDER_FAILURE
    assert staged.abstention_reason is AbstentionReason.PROVIDER_FAILURE


def test_one_completed_contributor_still_publishes_claim_derived_scores() -> None:
    """The rule must not withhold whenever anything failed -- only when
    nothing completed."""
    tenant = TenantContext(tenant_id="tenant-a", project_id="proj-a", application_id="app-a")
    staged = asyncio.run(
        local_selective_verifier().verify(
            _zero_contributor_request().model_copy(update={"disable_judge_call": True}), tenant
        )
    )

    assert not _measured(staged).isdisjoint(CLAIM_DERIVED_SCORES)


def test_a_completed_assessment_finding_nothing_keeps_insufficient_evidence() -> None:
    """The PROVIDER_FAILURE condition must not swallow a real finding: a
    baseline that completed and found no support is INSUFFICIENT_EVIDENCE."""
    tenant = TenantContext(tenant_id="tenant-a", project_id="proj-a", application_id="app-a")
    # No evidence supplied: the baseline attempt completes and reports
    # NO_EVIDENCE_SUPPLIED, which is a real finding, not a failure to run.
    no_evidence = VerificationRequest(
        request_id="req-no-evidence",
        project_id="proj-a",
        application_id="app-a",
        answer="Paris is the capital of France.",
        evidence=[],
        disable_judge_call=True,
    )

    staged = asyncio.run(local_selective_verifier().verify(no_evidence, tenant))

    assert staged.status is ResultStatus.ABSTAINED
    assert staged.abstention_reason is AbstentionReason.INSUFFICIENT_EVIDENCE
    recorded = staged.provenance.deterministic_attempts
    assert recorded is not None
    assert all(attempt.outcome is AttemptOutcome.COMPLETED for attempt in recorded)


def test_baseline_failures_must_account_for_every_applicable_finding() -> None:
    claims = [_staged_claim("c1"), _staged_claim("c2")]
    failed = _attempt("baseline-c1", "c1", "class-local").model_copy(
        update={"outcome": AttemptOutcome.FAILED, "error": "TIMEOUT"}
    )
    completed = _attempt("baseline-c2", "c2", "class-local")

    # Only c1 failed, so the evaluation did assess c2: not a provider failure.
    assert not baseline_failures_explain_findings(claims, [failed, completed])
    # Both failed -- nothing assessed anything.
    assert baseline_failures_explain_findings(
        claims,
        [
            failed,
            completed.model_copy(update={"outcome": AttemptOutcome.FAILED, "error": "TIMEOUT"}),
        ],
    )
    # A claim with both a failed and a completed attempt was still assessed.
    assert not baseline_failures_explain_findings(
        [_staged_claim("c1")], [failed, _attempt("baseline-c1b", "c1", "class-local")]
    )
    # Nothing recorded at all cannot explain anything.
    assert not baseline_failures_explain_findings(claims, None)


def test_the_legacy_staged_shape_without_the_collection_still_validates() -> None:
    """An omitted collection is an older producer, not a recorded failure:
    gating the claim-derived rule on its presence is what keeps results
    that were valid when written from being retired."""
    canonical = _canonical_fixture("adr026_legacy_staged_without_deterministic_attempts")
    if canonical is None:
        pytest.skip("contracts/v0.1 examples not found next to this checkout")
    document, checker = canonical

    assert document["provenance"].get("deterministic_attempts") is None
    assert document["scores"]["groundedness"]["status"] == "MEASURED"
    assert checker(document) == []

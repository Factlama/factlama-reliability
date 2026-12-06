"""ADR-026 review finding 1: incomplete coverage must not pass a contradiction.

The shared contract requires a non-budget incomplete-coverage aggregate to
publish `COMPLETED/PARTIAL`, so the factual verdict stays PARTIAL. What was
wrong was the *advisory action*: a claim the pipeline found CONTRADICTED
reached the caller as `policy_action=PASS` because some other claim's judge
stage had not finished. The owner's direction (2026-12-05) is to route that
case through the existing `actions.on_failure`, under its own rule ID, with
the verdict and coverage left exactly as published.

These tests call `Verifier.finalize` directly with the per-claim findings a
staged evaluation would hand it -- the aggregate/policy step is what is
under test, not judge dispatch.
"""

from datetime import datetime, timezone

import pytest

from core.verifier import Verifier
from schemas.claims import (
    Claim,
    ClaimType,
    ClaimVerdict,
    ClaimVerification,
    ContributingJudgment,
    RationaleCode,
)
from schemas.judge_routing import JudgeProfileIdentity, JudgeProfileSelection, JudgeRoutingDecision
from schemas.policy import ActionPolicy, Policy, PolicyAction
from schemas.verification import OverallVerdict, ResultStatus, VerificationRequest

T0 = datetime(2026, 12, 5, tzinfo=timezone.utc)
FORCED = JudgeRoutingDecision(
    mode="FORCE_LLM",
    reason="FORCE_AUTHORIZED",
    profile_selection=JudgeProfileSelection(
        source="APPLICATION",
        profile=JudgeProfileIdentity(profile_id="app-judge", configuration_version="app-judge.007"),
    ),
)
RATIONALE = {
    ClaimVerdict.CONTRADICTED: RationaleCode.CONTRADICTION_DETECTED,
    ClaimVerdict.SUPPORTED: RationaleCode.DIRECT_SUPPORT,
}


def _finalize(
    verdicts: list[ClaimVerdict],
    *,
    coverage: str | None,
    policy: Policy | None = None,
    judged: set[str] | None = None,
    usage_budget_violation: str | None = None,
):
    judged = judged or set()
    claims = [
        Claim(claim_id=f"c{index}", text=f"claim {index}", claim_type=ClaimType.FACTUAL)
        for index, _ in enumerate(verdicts)
    ]
    verifications = [
        ClaimVerification(
            claim_id=f"c{index}",
            verdict=verdict,
            rationale_code=RATIONALE[verdict],
            evidence_ids=["e1"],
            contributing_judgments=(
                [
                    ContributingJudgment(
                        attempt_id=f"attempt-c{index}",
                        verdict=verdict,
                        evidence_ids=["e1"],
                        rationale_code=RATIONALE[verdict],
                    )
                ]
                if f"c{index}" in judged
                else []
            ),
        )
        for index, verdict in enumerate(verdicts)
    ]
    request = VerificationRequest(
        request_id="req-retained-contradiction",
        project_id="proj-a",
        application_id="app-a",
        answer="an answer",
        claims=claims,
        evidence=[{"evidence_id": "e1", "content": "supporting text"}],
        policy=policy,
    )
    return Verifier().finalize(
        request=request,
        tenant_id="tenant-a",
        started_at=T0,
        trace_id="a" * 32,
        span_id="b" * 16,
        claims=claims,
        claim_verifications=verifications,
        attempts=[],
        calibration_class=None,
        judge_boundary_violations=[],
        usage_budget_violation=usage_budget_violation,
        evaluation_id="eval-retained-contradiction",
        judge_routing=FORCED,
        judge_coverage=coverage,
    )


def test_a_retained_contradiction_takes_the_failure_path_without_moving_the_verdict() -> None:
    result = _finalize([ClaimVerdict.CONTRADICTED, ClaimVerdict.SUPPORTED], coverage="INCOMPLETE")

    # Published aggregate and coverage are exactly what the contract requires.
    assert result.status is ResultStatus.COMPLETED
    assert result.verdict is OverallVerdict.PARTIAL
    assert result.provenance.judge_coverage == "INCOMPLETE"
    # Only the advisory action changes, and it explains itself.
    assert result.policy_action == PolicyAction.FAIL
    assert result.policy_decision is not None
    assert result.policy_decision.matched_rule_id == "RETAINED_CONTRADICTION_FORCES_ON_FAILURE"
    assert {"JUDGE_COVERAGE:INCOMPLETE", "CLAIM_VERDICT:CONTRADICTED"} <= set(
        result.policy_decision.inputs_used
    )
    # The contradiction itself is still in the claim record, unchanged.
    assert [claim.verdict for claim in result.claims] == [
        ClaimVerdict.CONTRADICTED,
        ClaimVerdict.SUPPORTED,
    ]


def test_an_explicit_tenant_on_failure_pass_is_still_honored() -> None:
    lenient = Policy(id="lenient", actions=ActionPolicy(on_failure=PolicyAction.PASS))

    result = _finalize(
        [ClaimVerdict.CONTRADICTED, ClaimVerdict.SUPPORTED],
        coverage="INCOMPLETE",
        policy=lenient,
    )

    # The rule routes through on_failure rather than forcing FAIL itself,
    # so a tenant that configured PASS keeps it -- and the decision still
    # names the rule that chose the path.
    assert result.policy_action == PolicyAction.PASS
    assert result.policy_decision is not None
    assert result.policy_decision.matched_rule_id == "RETAINED_CONTRADICTION_FORCES_ON_FAILURE"


def test_a_contradiction_superseded_by_a_judge_judgment_does_not_trigger_the_rule() -> None:
    # The deterministic stage contradicted c0; the judge then judged it
    # SUPPORTED, so the final finding is not a contradiction at all.
    result = _finalize(
        [ClaimVerdict.SUPPORTED, ClaimVerdict.SUPPORTED],
        coverage="INCOMPLETE",
        judged={"c0"},
    )

    assert result.verdict is OverallVerdict.PARTIAL
    assert result.policy_action == PolicyAction.PASS
    assert result.policy_decision is not None
    assert result.policy_decision.matched_rule_id == "ACTIONS_ON_PARTIAL"


def test_complete_coverage_keeps_the_ordinary_failure_rule() -> None:
    result = _finalize([ClaimVerdict.CONTRADICTED, ClaimVerdict.SUPPORTED], coverage="COMPLETE")

    assert result.verdict is OverallVerdict.FAIL
    assert result.policy_action == PolicyAction.FAIL
    assert result.policy_decision is not None
    assert result.policy_decision.matched_rule_id == "ACTIONS_ON_FAILURE"


@pytest.mark.parametrize("coverage", ["INCOMPLETE", "COMPLETE"])
def test_budget_exhaustion_still_abstains_rather_than_taking_the_failure_rule(
    coverage: str,
) -> None:
    result = _finalize(
        [ClaimVerdict.CONTRADICTED, ClaimVerdict.SUPPORTED],
        coverage=coverage,
        usage_budget_violation="BUDGET_EXHAUSTED",
    )

    assert result.status is ResultStatus.ABSTAINED
    assert result.verdict is OverallVerdict.ABSTAIN
    assert result.policy_decision is not None
    assert result.policy_decision.matched_rule_id == "ACTIONS_ON_ABSTAIN"

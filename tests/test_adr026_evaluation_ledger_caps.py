"""ADR-026 section 4: what a per-evaluation ledger releases, and when.

"While send status is UNKNOWN, every measured token or cost quantity
remains subject to the larger of its approved hold and observed amount;
once SENT is known, each complete dimension releases unused capacity
independently."

Review finding (2026-12-04): the release branch was gated on
`capability == "AGGREGATE_AUTHORITY"`, so a `PER_EVALUATION_ONLY`
evaluation held every approved bound for the whole evaluation and denied
later claims `BUDGET_EXHAUSTED` on a fraction of its real usage.

These tests exercise `_apply_caps` directly -- it is the pure accounting
decision, with no database involved. The surrounding transaction, locking
and state machine stay covered by
`tests/conformance/test_adr026_dispatch_ledger.py`.
"""

from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from schemas.claims import ClaimVerdict, RationaleCode
from storage.judge_dispatch import (
    AttemptBounds,
    AttemptIdentity,
    AttemptPlan,
    AttemptState,
    Cost,
    DeliveryReport,
    DispatchAttempt,
    DispatchRejected,
    EvaluationCaps,
    EvaluationGrant,
    EvaluationScope,
    JudgeFinding,
    JudgeOutcome,
    SendState,
)
from storage.postgres.judge_dispatch import _apply_caps

T0 = datetime(2026, 12, 5, tzinfo=timezone.utc)
SCOPE = EvaluationScope(
    tenant_id="tenant-a", project_id="proj-a", application_id="app-a", evaluation_id="eval-1"
)
IDENTITY = AttemptIdentity(
    tenant_id="tenant-a",
    application_id="app-a",
    evaluation_id="eval-1",
    claim_id="c1",
    attempt_id="attempt-1",
    profile_id="app-judge",
    configuration_version="app-judge.001",
)
APPROVED = AttemptBounds(max_input_tokens=7000, max_output_tokens=1000, max_billable_tokens=8000)
NEXT_CLAIM = AttemptBounds(max_input_tokens=2000, max_output_tokens=1000, max_billable_tokens=3000)


def _grant(
    capability: str,
    *,
    max_judge_requests: int = 3,
    max_billable_tokens: int = 10_000,
    max_cost: Cost | None = None,
) -> EvaluationGrant:
    return EvaluationGrant(
        scope=SCOPE,
        capability=capability,
        authorization_id="grant-1" if capability == "PER_EVALUATION_ONLY" else None,
        policy_id="policy-a",
        policy_version="1",
        request_digest="a" * 64,
        starts_at=T0,
        expires_at=T0 + timedelta(minutes=10),
        caps=EvaluationCaps(
            max_judge_requests=max_judge_requests,
            max_billable_tokens=max_billable_tokens,
            max_cost=max_cost,
        ),
    )


def _finished(
    report: DeliveryReport,
    *,
    acknowledged: bool,
    bounds: AttemptBounds = APPROVED,
) -> DispatchAttempt:
    return DispatchAttempt(
        plan=AttemptPlan(scope=SCOPE, identity=IDENTITY, bounds=bounds),
        state=AttemptState.RECONCILIATION_PENDING,
        delivery_report=report,
        authority_acknowledged=acknowledged,
    )


def _report(
    send_state: SendState,
    *,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    total: int | None = None,
    cost: Cost | None = None,
) -> DeliveryReport:
    outcome = (
        JudgeOutcome(
            completed_at=T0 + timedelta(seconds=5),
            finding=JudgeFinding(
                verdict=ClaimVerdict.SUPPORTED,
                evidence_ids=("e1",),
                rationale_code=RationaleCode.DIRECT_SUPPORT,
            ),
        )
        if send_state == SendState.SENT
        else None
    )
    return DeliveryReport(
        reconciliation_id="recon-1",
        send_state=send_state,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_billable_tokens=total,
        cost=cost,
        outcome=outcome,
    )


def _admits(grant: EvaluationGrant, existing: list[DispatchAttempt]) -> bool:
    try:
        _apply_caps(grant, NEXT_CLAIM, existing)
    except DispatchRejected as rejection:
        assert rejection.code == "BUDGET_EXHAUSTED"
        return False
    return True


def test_a_complete_sent_total_releases_per_evaluation_token_capacity() -> None:
    sent = _report(SendState.SENT, input_tokens=80, output_tokens=20, total=100)

    assert _admits(_grant("PER_EVALUATION_ONLY"), [_finished(sent, acknowledged=True)])


def test_an_incomplete_sent_total_keeps_the_unknown_remainder_reserved() -> None:
    # Components are known, the billed total is not: ADR-026 keeps the
    # remainder of the approved hold, so 8000 + 3000 exceeds the 10000 cap.
    partial = _report(SendState.SENT, input_tokens=80, output_tokens=20)

    assert not _admits(_grant("PER_EVALUATION_ONLY"), [_finished(partial, acknowledged=True)])


def test_an_unknown_send_releases_nothing_even_with_a_complete_total() -> None:
    unknown = _report(SendState.UNKNOWN, input_tokens=80, output_tokens=20, total=100)

    assert not _admits(_grant("PER_EVALUATION_ONLY"), [_finished(unknown, acknowledged=True)])


def test_an_aggregate_reservation_waits_for_the_authority_acknowledgement() -> None:
    sent = _report(SendState.SENT, input_tokens=80, output_tokens=20, total=100)
    grant = _grant("AGGREGATE_AUTHORITY")

    assert not _admits(grant, [_finished(sent, acknowledged=False)])
    assert _admits(grant, [_finished(sent, acknowledged=True)])


def test_a_released_dimension_never_returns_the_sent_request_slot() -> None:
    sent = _report(SendState.SENT, input_tokens=80, output_tokens=20, total=100)

    assert not _admits(
        _grant("PER_EVALUATION_ONLY", max_judge_requests=1),
        [_finished(sent, acknowledged=True)],
    )


def test_an_overrun_stays_charged_at_the_observed_amount_and_blocks_admission() -> None:
    # 9000 observed against an 8000 approved bound: the overrun is never
    # clamped back to the authorized cap, so it alone exhausts the ledger.
    overrun = _report(SendState.SENT, input_tokens=8000, output_tokens=1000, total=9000)

    assert not _admits(_grant("PER_EVALUATION_ONLY"), [_finished(overrun, acknowledged=True)])


def test_token_and_cost_capacity_release_independently() -> None:
    ceiling = Cost(amount=Decimal("1.00000000"), currency="USD", pricing_version="rates-1")
    bounded = AttemptBounds(
        max_input_tokens=7000,
        max_output_tokens=1000,
        max_billable_tokens=8000,
        max_cost=Cost(amount=Decimal("0.80000000"), currency="USD", pricing_version="rates-1"),
    )
    next_claim_cost = Cost(amount=Decimal("0.30000000"), currency="USD", pricing_version="rates-1")
    priced_next_claim = AttemptBounds(
        max_input_tokens=2000,
        max_output_tokens=1000,
        max_billable_tokens=3000,
        max_cost=next_claim_cost,
    )
    measured_cost = Cost(amount=Decimal("0.01000000"), currency="USD", pricing_version="rates-1")

    # Cost measured in full, billed tokens still unknown: the money is
    # released, the token remainder is not.
    cost_only = _finished(
        _report(SendState.SENT, input_tokens=80, output_tokens=20, cost=measured_cost),
        acknowledged=True,
        bounds=bounded,
    )
    with pytest.raises(DispatchRejected):
        _apply_caps(_grant("PER_EVALUATION_ONLY", max_cost=ceiling), priced_next_claim, [cost_only])

    # Tokens measured in full, cost unknown: 0.80 held + 0.30 requested
    # exceeds the 1.00 ceiling even though the tokens now fit.
    tokens_only = _finished(
        _report(SendState.SENT, input_tokens=80, output_tokens=20, total=100),
        acknowledged=True,
        bounds=bounded,
    )
    with pytest.raises(DispatchRejected):
        _apply_caps(
            _grant("PER_EVALUATION_ONLY", max_cost=ceiling), priced_next_claim, [tokens_only]
        )

    # Both dimensions complete: both release, and the next claim fits.
    fully_measured = _finished(
        _report(SendState.SENT, input_tokens=80, output_tokens=20, total=100, cost=measured_cost),
        acknowledged=True,
        bounds=bounded,
    )
    _apply_caps(
        _grant("PER_EVALUATION_ONLY", max_cost=ceiling), priced_next_claim, [fully_measured]
    )

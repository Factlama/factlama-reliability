"""ADR-026: use real transactions for the dispatch race and recovery boundaries."""

import asyncio
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from uuid import uuid4

import pytest
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncEngine

from storage.judge_dispatch import (
    Admission,
    AttemptBounds,
    AttemptIdentity,
    AttemptPlan,
    AttemptState,
    Cost,
    DeliveryReport,
    DispatchPermit,
    DispatchRejected,
    EvaluationCaps,
    EvaluationGrant,
    EvaluationScope,
    SendClaim,
    SendState,
)
from storage.postgres.backend import PostgresStorageBackend
from storage.postgres.judge_dispatch import PostgresJudgeDispatchLedger
from storage.postgres.tables import jobs
from tests.conformance.conftest import default_deadline, make_request, make_tenant


def _cost(amount: str) -> Cost:
    return Cost(amount=Decimal(amount), currency="USD", pricing_version="pricing-v1")


def _bounds(amount: str = "0.10") -> AttemptBounds:
    return AttemptBounds(
        max_input_tokens=40, max_output_tokens=10, max_billable_tokens=50, max_cost=_cost(amount)
    )


def _grant(*, requests: int = 4, job_id: str | None = None) -> EvaluationGrant:
    now = datetime.now(timezone.utc)
    return EvaluationGrant(
        scope=EvaluationScope(
            tenant_id="tenant-a",
            project_id="proj-a",
            application_id="app-a",
            evaluation_id="eval-a",
        ),
        capability="PER_EVALUATION_ONLY",
        authorization_id="test-grant",
        policy_id="test-policy",
        policy_version="v1",
        request_digest="a" * 64,
        starts_at=now - timedelta(seconds=1),
        expires_at=now + timedelta(minutes=1),
        caps=EvaluationCaps(
            max_judge_requests=requests, max_billable_tokens=200, max_cost=_cost("0.30")
        ),
        job_id=job_id,
    )


def _plan(grant: EvaluationGrant, bounds: AttemptBounds | None = None) -> AttemptPlan:
    return AttemptPlan(
        scope=grant.scope,
        identity=AttemptIdentity(
            tenant_id=grant.scope.tenant_id,
            application_id=grant.scope.application_id,
            evaluation_id=grant.scope.evaluation_id,
            claim_id="claim-a",
            attempt_id=uuid4().hex,
            profile_id="profile-a",
            configuration_version="v1",
        ),
        bounds=bounds or _bounds(),
    )


async def _database_now(engine: AsyncEngine) -> datetime:
    async with engine.connect() as connection:
        return (await connection.execute(select(func.clock_timestamp()))).scalar_one()


def _authority_terms(
    plan: AttemptPlan, *, issued_at: datetime | None = None
) -> tuple[Admission, DispatchPermit]:
    now = issued_at or datetime.now(timezone.utc)
    reservation = Admission(
        identity=plan.identity,
        reservation_id=uuid4().hex,
        approved_bounds=plan.bounds,
        admitted_at=now,
        expires_at=now + timedelta(seconds=30),
    )
    return reservation, DispatchPermit(
        identity=plan.identity,
        reservation_id=reservation.reservation_id,
        permit_id=uuid4().hex,
        issued_at=now,
        expires_at=now + timedelta(seconds=10),
    )


async def _prepare(
    ledger: PostgresJudgeDispatchLedger,
    grant: EvaluationGrant,
    *,
    token: int = 1,
    issued_at: datetime | None = None,
) -> tuple[AttemptPlan, DispatchPermit]:
    await ledger.register_evaluation(grant)
    plan = _plan(grant)
    await ledger.prepare(plan, fencing_token=token)
    # Use the same clock as the PostgreSQL send-claim fence.
    admission, permit = _authority_terms(
        plan, issued_at=issued_at or await _database_now(ledger._engine)
    )
    await ledger.record_admission(grant.scope, admission)
    await ledger.record_permit(grant.scope, permit)
    return plan, permit


async def _claim(
    ledger: PostgresJudgeDispatchLedger,
    plan: AttemptPlan,
    permit: DispatchPermit,
    *,
    token: int = 1,
    bounds: AttemptBounds | None = None,
) -> SendClaim:
    return await ledger.claim_send(
        plan.scope,
        plan.identity.attempt_id,
        permit.permit_id,
        bounds or plan.bounds,
        fencing_token=token,
    )


async def test_cancel_and_send_claim_serialize_and_only_the_winner_changes_state(
    engine: AsyncEngine,
) -> None:
    ledger = PostgresJudgeDispatchLedger(engine)
    plan, permit = await _prepare(ledger, _grant())
    outcomes = await asyncio.gather(
        _claim(ledger, plan, permit),
        ledger.request_cancel(plan.scope, plan.identity.attempt_id),
        return_exceptions=True,
    )
    assert sum(isinstance(result, DispatchRejected) for result in outcomes) == 1
    current = await ledger.get(plan.scope, plan.identity.attempt_id)
    assert current is not None
    assert current.state == (
        AttemptState.SEND_CLAIMED
        if isinstance(outcomes[0], SendClaim)
        else AttemptState.CANCEL_PENDING
    )
    with pytest.raises(DispatchRejected):
        await _claim(ledger, plan, permit)


async def test_repeated_and_late_authority_replies_do_not_undo_cancellation(
    engine: AsyncEngine,
) -> None:
    ledger = PostgresJudgeDispatchLedger(engine)
    grant = _grant(requests=1)
    await ledger.register_evaluation(grant)
    plan = _plan(grant)
    await ledger.prepare(plan, fencing_token=1)
    reservation, permit = _authority_terms(plan)
    await ledger.request_cancel(plan.scope, plan.identity.attempt_id)
    recovered = PostgresJudgeDispatchLedger(engine)
    assert (
        await recovered.record_admission(plan.scope, reservation)
    ).state == AttemptState.CANCEL_PENDING
    assert (await recovered.record_permit(plan.scope, permit)).state == AttemptState.CANCEL_PENDING
    assert (await recovered.record_permit(plan.scope, permit)).state == AttemptState.CANCEL_PENDING
    with pytest.raises(DispatchRejected, match="CANCELLED"):
        await _claim(recovered, plan, permit)
    with pytest.raises(DispatchRejected, match="BUDGET_EXHAUSTED"):
        await recovered.prepare(_plan(grant), fencing_token=1)
    assert (
        await recovered.acknowledge_cancel(plan.scope, plan.identity.attempt_id)
    ).state == AttemptState.RELEASED
    assert (await recovered.prepare(_plan(grant), fencing_token=1)).state == AttemptState.PREPARED


async def test_expired_or_mismatched_permit_and_widened_bounds_never_claim(
    engine: AsyncEngine,
) -> None:
    ledger = PostgresJudgeDispatchLedger(engine)
    grant = _grant()
    plan, expired_permit = await _prepare(
        ledger, grant, issued_at=await _database_now(engine) - timedelta(seconds=11)
    )
    with pytest.raises(DispatchRejected, match="EXPIRED"):
        await _claim(ledger, plan, expired_permit)
    future_plan, future_permit = await _prepare(
        ledger, grant, issued_at=await _database_now(engine) + timedelta(seconds=5)
    )
    with pytest.raises(DispatchRejected, match="EXPIRED"):
        await _claim(ledger, future_plan, future_permit)
    valid_plan, permit = await _prepare(ledger, grant)
    with pytest.raises(DispatchRejected, match="CONFLICT"):
        await _claim(ledger, valid_plan, permit, bounds=_bounds("0.11"))
    with pytest.raises(DispatchRejected, match="CONFLICT"):
        await _claim(ledger, valid_plan, expired_permit)
    receipt = await _claim(ledger, valid_plan, permit)
    assert receipt.attempt == valid_plan.identity
    assert receipt.final_bounds == valid_plan.bounds


async def test_shared_evaluation_cap_is_atomic_and_uses_exact_currency_amounts(
    engine: AsyncEngine,
) -> None:
    ledger = PostgresJudgeDispatchLedger(engine)
    grant = _grant()
    await ledger.register_evaluation(grant)
    await ledger.prepare(_plan(grant, _bounds("0.20")), fencing_token=1)
    outcomes = await asyncio.gather(
        ledger.prepare(_plan(grant, _bounds("0.1")), fencing_token=1),
        ledger.prepare(_plan(grant, _bounds("0.10")), fencing_token=1),
        return_exceptions=True,
    )
    denials = [result for result in outcomes if isinstance(result, DispatchRejected)]
    assert [denial.code for denial in denials] == ["BUDGET_EXHAUSTED"]
    with pytest.raises(DispatchRejected, match="BUDGET_EXHAUSTED"):
        await ledger.prepare(_plan(grant, _bounds("0.00000001")), fencing_token=1)


async def test_lease_reclaim_and_cancellation_fence_claims_through_real_job_backend(
    engine: AsyncEngine,
    backend: PostgresStorageBackend,
) -> None:
    tenant = make_tenant()
    job = await backend.submit_or_get_job(
        tenant, "verification-jobs", "key-1", "hash-1", make_request(), default_deadline()
    )
    first = await backend.claim_due_job("worker-1", timedelta(minutes=1))
    assert first is not None
    ledger = PostgresJudgeDispatchLedger(engine)
    plan, permit = await _prepare(ledger, _grant(job_id=job.job_id), token=first.fencing_token)
    async with engine.begin() as conn:
        await conn.execute(
            update(jobs)
            .where(jobs.c.job_id == job.job_id)
            .values(lease_expires_at=datetime.now(timezone.utc) - timedelta(seconds=1))
        )
    second = await backend.claim_due_job("worker-2", timedelta(minutes=1))
    assert second is not None and second.fencing_token > first.fencing_token
    with pytest.raises(DispatchRejected, match="FENCED"):
        await _claim(ledger, plan, permit, token=first.fencing_token)
    await backend.request_cancel(tenant, job.job_id)
    with pytest.raises(DispatchRejected, match="CANCELLED"):
        await _claim(ledger, plan, permit, token=second.fencing_token)


async def test_reconciliation_intent_survives_restart_without_reusing_a_send_claim(
    engine: AsyncEngine,
) -> None:
    ledger = PostgresJudgeDispatchLedger(engine)
    grant = _grant(requests=1)
    plan, permit = await _prepare(ledger, grant)
    receipt = await _claim(ledger, plan, permit)
    report = DeliveryReport(
        reconciliation_id="report-a", send_state=SendState.UNKNOWN, input_tokens=4
    )
    await ledger.record_report(plan.scope, receipt, report)
    recovered = PostgresJudgeDispatchLedger(engine)
    assert [item.delivery_report for item in await recovered.list_recovery()] == [report]
    with pytest.raises(DispatchRejected, match="CONFLICT"):
        await _claim(recovered, plan, permit)
    acknowledged = await recovered.acknowledge_report(
        plan.scope, plan.identity.attempt_id, "report-a"
    )
    assert acknowledged.authority_acknowledged
    assert acknowledged.state == AttemptState.RECONCILIATION_PENDING
    assert await recovered.record_report(plan.scope, receipt, report) == acknowledged
    with pytest.raises(DispatchRejected, match="BUDGET_EXHAUSTED"):
        await recovered.prepare(_plan(grant), fencing_token=1)


async def test_live_owner_is_preserved_and_late_outcome_follows_unknown_in_delivery_order(
    engine: AsyncEngine,
    backend: PostgresStorageBackend,
) -> None:
    tenant = make_tenant()
    job = await backend.submit_or_get_job(
        tenant, "verification-jobs", "key", "hash", make_request(), default_deadline()
    )
    owner = await backend.claim_due_job("sender", timedelta(minutes=1))
    assert owner is not None
    ledger = PostgresJudgeDispatchLedger(engine)
    grant = _grant(job_id=job.job_id)
    plan, permit = await _prepare(ledger, grant, token=owner.fencing_token)
    receipt = await _claim(ledger, plan, permit, token=owner.fencing_token)
    attempt_id = plan.identity.attempt_id
    listed = await ledger.list_recovery()
    assert len(listed) == 1 and listed[0].state == AttemptState.SEND_CLAIMED
    assert (await ledger.recover_lost_send(plan.scope, attempt_id)).delivery_report is None
    await backend.request_cancel(tenant, job.job_id)
    assert (await ledger.recover_lost_send(plan.scope, attempt_id)).delivery_report is None
    async with engine.begin() as conn:
        await conn.execute(
            update(jobs)
            .where(jobs.c.job_id == job.job_id)
            .values(lease_expires_at=datetime.now(timezone.utc) - timedelta(seconds=1))
        )
    recovered = await ledger.recover_lost_send(plan.scope, attempt_id)
    unknown = recovered.delivery_report
    assert unknown is not None and unknown.send_state == SendState.UNKNOWN
    late = DeliveryReport(
        reconciliation_id="late",
        send_state=SendState.SENT,
        input_tokens=40,
        cached_input_tokens=25,
        output_tokens=10,
        reasoning_tokens=5,
        total_billable_tokens=50,
        cost=_cost("0.10"),
    )
    assert late.observed_tokens == 50
    queued = await ledger.record_report(plan.scope, receipt, late)
    assert queued.queued_report == late and queued.delivery_report == unknown
    resumed = PostgresJudgeDispatchLedger(engine)
    promoted = await resumed.acknowledge_report(plan.scope, attempt_id, unknown.reconciliation_id)
    assert promoted.delivery_history == (unknown,)
    assert promoted.delivery_report == late and not promoted.authority_acknowledged
    assert (
        await resumed.acknowledge_report(plan.scope, attempt_id, "late")
    ).state == AttemptState.SETTLED


async def test_supersession_cannot_erase_known_usage(engine: AsyncEngine) -> None:
    ledger = PostgresJudgeDispatchLedger(engine)
    grant = _grant()
    plan, permit = await _prepare(ledger, grant)
    receipt = await _claim(ledger, plan, permit)
    measured_unknown = DeliveryReport(
        reconciliation_id="unknown", send_state=SendState.UNKNOWN, reasoning_tokens=6
    )
    assert measured_unknown.observed_tokens == 6
    await ledger.record_report(plan.scope, receipt, measured_unknown)
    unsent = DeliveryReport(reconciliation_id="unsent", send_state=SendState.NOT_SENT)
    incomplete_sent = DeliveryReport(
        reconciliation_id="sent", send_state=SendState.SENT, output_tokens=9
    )
    for invalid in (unsent, incomplete_sent):
        with pytest.raises(DispatchRejected, match="CONFLICT"):
            await ledger.record_report(plan.scope, receipt, invalid)

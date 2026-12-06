"""Run the common dispatch path with PostgreSQL and an independent budget authority."""

import asyncio
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from functools import partial
from uuid import uuid4

import pytest
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncEngine

from core.judge_dispatch import AuthorityRefused, JudgeDispatchCoordinator, PreparedJudgeCall
from schemas.claims import ClaimVerdict, RationaleCode
from storage.judge_dispatch import (
    AccountingWindow,
    AttemptState,
    AuthorityTerms,
    BudgetSubject,
    DeliveryReport,
    EvaluationGrant,
    EvaluationScope,
    JudgeFinding,
    JudgeOutcome,
    SendState,
    WindowRequirement,
)
from storage.postgres.backend import PostgresStorageBackend
from storage.postgres.judge_dispatch import PostgresJudgeDispatchLedger
from storage.postgres.tables import jobs
from tests.conformance.adr026_reference_authority import (
    Limit,
    Policy,
    ReferenceBudgetAuthority,
    WindowBudget,
)
from tests.conformance.conftest import default_deadline, make_request, make_tenant
from tests.conformance.test_adr026_dispatch_ledger import _cost, _database_now, _grant, _plan


def _aggregate_grant(tenant: str, evaluation: str) -> EvaluationGrant:
    return _grant().model_copy(
        update={
            "scope": EvaluationScope(
                tenant_id=tenant,
                project_id="proj-a",
                application_id="app-a",
                evaluation_id=evaluation,
            ),
            "capability": "AGGREGATE_AUTHORITY",
            "authorization_id": None,
        }
    )


def _policy(grant: EvaluationGrant, organization_requests: int) -> Policy:
    subjects = (
        BudgetSubject(scope="APPLICATION", subject_ref=grant.scope.application_id),
        BudgetSubject(scope="TENANT", subject_ref=grant.scope.tenant_id),
        BudgetSubject(scope="ORGANIZATION", subject_ref="org-shared"),
    )
    now = datetime.now(timezone.utc)
    requirements = tuple(
        WindowRequirement(
            **subject.model_dump(),
            requirement_id=f"{subject.scope}-{period}",
            window_kind=period,
        )
        for subject in subjects
        for period in ("CALENDAR_DAY", "CALENDAR_MONTH")
    )
    windows = tuple(
        WindowBudget(
            AccountingWindow(
                scope=window.scope,
                subject_ref=window.subject_ref,
                requirement_id=window.requirement_id,
                window_ref=f"{window.subject_ref}-{window.requirement_id}",
                starts_at=now - timedelta(days=1),
                ends_at=now + timedelta(days=1),
            ),
            Limit(requests=organization_requests if window.scope == "ORGANIZATION" else 2),
        )
        for window in requirements
    )
    return Policy(
        AuthorityTerms(
            policy_id=grant.policy_id,
            policy_version=grant.policy_version,
            subjects=subjects,
            required_windows=requirements,
        ),
        windows,
    )


def _call(
    grant: EvaluationGrant, send, *, terms: AuthorityTerms | None = None
) -> PreparedJudgeCall:
    plan = _plan(grant).model_copy(update={"authority_terms": terms, "rendered_digest": "b" * 64})
    return PreparedJudgeCall(
        plan=plan,
        evidence_ids=frozenset({"evidence-1"}),
        send=send,
        deadline=grant.expires_at,
    )


async def _eligible() -> None:
    return None


def _successful_report() -> DeliveryReport:
    return DeliveryReport(
        reconciliation_id=uuid4().hex,
        send_state=SendState.SENT,
        input_tokens=38,
        output_tokens=7,
        total_billable_tokens=45,
        cost=_cost("0.07"),
        outcome=JudgeOutcome(
            completed_at=datetime.now(timezone.utc),
            finding=JudgeFinding(
                verdict=ClaimVerdict.SUPPORTED,
                evidence_ids=("evidence-1",),
                rationale_code=RationaleCode.DIRECT_SUPPORT,
            ),
        ),
    )


async def test_concurrent_shared_organization_admissions_serialize_across_tenants(
    engine: AsyncEngine,
) -> None:
    first, second = _aggregate_grant("tenant-1", "eval-1"), _aggregate_grant("tenant-2", "eval-2")
    first_policy, second_policy = _policy(first, 1), _policy(second, 1)
    authority = ReferenceBudgetAuthority(
        {("tenant-1", "app-a"): first_policy, ("tenant-2", "app-a"): second_policy},
        clock=partial(_database_now, engine),
    )
    coordinator = JudgeDispatchCoordinator(PostgresJudgeDispatchLedger(engine), authority)
    sends = []

    async def send() -> DeliveryReport:
        sends.append(True)
        return _successful_report()

    results = await asyncio.gather(
        coordinator.dispatch(
            first,
            _call(first, send, terms=first_policy.terms),
            fencing_token=1,
            check_eligible=_eligible,
        ),
        coordinator.dispatch(
            second,
            _call(second, send, terms=second_policy.terms),
            fencing_token=1,
            check_eligible=_eligible,
        ),
    )
    assert sends == [True]
    assert [result.unavailable for result in results if result.unavailable] == ["BUDGET_EXHAUSTED"]
    successful = next(result.attempt for result in results if result.attempt is not None)
    assert successful.state == AttemptState.SETTLED
    assert successful.delivery_report and successful.delivery_report.outcome
    assert successful.delivery_report.outcome.finding is not None


class ReplyLosingAuthority(ReferenceBudgetAuthority):
    lose_reserve = True
    lose_reconcile = True

    async def reserve(self, *args, **kwargs):
        result = await super().reserve(*args, **kwargs)
        if self.lose_reserve:
            self.lose_reserve = False
            raise AuthorityRefused("BUDGET_AUTHORITY_UNAVAILABLE")
        return result

    async def reconcile(self, *args, **kwargs):
        result = await super().reconcile(*args, **kwargs)
        if self.lose_reconcile:
            self.lose_reconcile = False
            raise AuthorityRefused("BUDGET_AUTHORITY_UNAVAILABLE")
        return result


async def test_lost_reserve_and_reconcile_replies_replay_without_an_extra_send(
    engine: AsyncEngine,
) -> None:
    grant = _aggregate_grant("tenant-a", "test-lost-reply")
    policy = _policy(grant, 1)
    authority = ReplyLosingAuthority(
        {("tenant-a", "app-a"): policy}, clock=partial(_database_now, engine)
    )
    ledger = PostgresJudgeDispatchLedger(engine)
    coordinator = JudgeDispatchCoordinator(ledger, authority)
    sends = []

    async def send() -> DeliveryReport:
        sends.append(True)
        return _successful_report()

    call = _call(grant, send, terms=policy.terms)
    lost = await coordinator.dispatch(grant, call, fencing_token=1, check_eligible=_eligible)
    assert lost.unavailable == "BUDGET_AUTHORITY_UNAVAILABLE" and not sends
    resumed = await coordinator.dispatch(grant, call, fencing_token=1, check_eligible=_eligible)
    assert sends == [True]
    assert resumed.attempt and resumed.attempt.state == AttemptState.RECONCILIATION_PENDING
    assert resumed.attempt.delivery_report and not resumed.attempt.authority_acknowledged
    recovery = JudgeDispatchCoordinator(PostgresJudgeDispatchLedger(engine), authority)
    assert await recovery.recover_page() is None
    durable = await ledger.get(call.plan.scope, call.plan.identity.attempt_id)
    assert durable and durable.state == AttemptState.SETTLED
    assert durable.delivery_report == resumed.attempt.delivery_report
    replay = await recovery.dispatch(grant, call, fencing_token=1, check_eligible=_eligible)
    assert replay.attempt == durable and sends == [True]


async def test_aggregate_authority_unavailable_never_falls_back_to_local(
    engine: AsyncEngine,
) -> None:
    grant = _aggregate_grant("tenant-a", "test-unavailable")
    policy = _policy(grant, 1)
    ledger = PostgresJudgeDispatchLedger(engine)
    coordinator = JudgeDispatchCoordinator(ledger, None)

    async def send() -> DeliveryReport:
        raise AssertionError("must never invoke the provider")

    call = _call(grant, send, terms=policy.terms)
    result = await coordinator.dispatch(grant, call, fencing_token=1, check_eligible=_eligible)
    assert result.unavailable == "BUDGET_AUTHORITY_UNAVAILABLE"
    assert await ledger.get(call.plan.scope, call.plan.identity.attempt_id) is None


async def test_recovery_releases_lost_reservation_after_owner_expires_without_retry(
    engine: AsyncEngine,
    backend: PostgresStorageBackend,
) -> None:
    tenant = make_tenant()
    job = await backend.submit_or_get_job(
        tenant, "verification-jobs", "key", "hash", make_request(), default_deadline()
    )
    owner = await backend.claim_due_job("abandoned", timedelta(minutes=1))
    assert owner is not None
    grant = _aggregate_grant("tenant-a", "abandoned").model_copy(update={"job_id": job.job_id})
    policy = _policy(grant, 1)
    authority = ReplyLosingAuthority(
        {("tenant-a", "app-a"): policy}, clock=partial(_database_now, engine)
    )
    authority.lose_reconcile = False
    ledger = PostgresJudgeDispatchLedger(engine)
    coordinator = JudgeDispatchCoordinator(ledger, authority)
    sends = []

    async def send() -> DeliveryReport:
        sends.append(True)
        return _successful_report()

    call = _call(grant, send, terms=policy.terms)
    lost = await coordinator.dispatch(
        grant, call, fencing_token=owner.fencing_token, check_eligible=_eligible
    )
    assert lost.unavailable == "BUDGET_AUTHORITY_UNAVAILABLE"
    assert await coordinator.recover_page() is None
    still_owned = await ledger.get(call.plan.scope, call.plan.identity.attempt_id)
    assert still_owned is not None and still_owned.state == AttemptState.PREPARED

    async with engine.begin() as conn:
        await conn.execute(
            update(jobs)
            .where(jobs.c.job_id == job.job_id)
            .values(lease_expires_at=datetime.now(timezone.utc) - timedelta(seconds=1))
        )
    recovered = JudgeDispatchCoordinator(PostgresJudgeDispatchLedger(engine), authority)
    assert await recovered.recover_page() is None
    attempt = await ledger.get(call.plan.scope, call.plan.identity.attempt_id)
    assert attempt is not None and attempt.state == AttemptState.RELEASED
    assert attempt.admission is not None and attempt.send_claim is None and sends == []

    another = _aggregate_grant("tenant-a", "new-evaluation")
    result = await recovered.dispatch(
        another, _call(another, send, terms=policy.terms), fencing_token=1, check_eligible=_eligible
    )
    assert result.attempt is not None and result.attempt.state == AttemptState.SETTLED
    assert sends == [True]


async def test_overrun_persists_and_blocks_same_revision_across_budget_capabilities(
    engine: AsyncEngine,
) -> None:
    local = _grant()
    ledger = PostgresJudgeDispatchLedger(engine)
    coordinator = JudgeDispatchCoordinator(ledger, None)

    async def overrun() -> DeliveryReport:
        return _successful_report().model_copy(
            update={"total_billable_tokens": 80, "output_tokens": 13}
        )

    first_call = _call(local, overrun)
    result = await coordinator.dispatch(
        local, first_call, fencing_token=1, check_eligible=_eligible
    )
    assert result.attempt is not None and result.attempt.delivery_report is not None
    assert result.attempt.delivery_report.observed_tokens == 80

    class ReferenceProbe(ReferenceBudgetAuthority):
        reserve_count = 0

        async def reserve(self, *args, **kwargs):
            self.reserve_count += 1
            return await super().reserve(*args, **kwargs)

    aggregate = _aggregate_grant("tenant-a", "aggregate-after-overrun")
    policy = _policy(aggregate, 1)
    authority = ReferenceProbe(
        {("tenant-a", "app-a"): policy}, clock=partial(_database_now, engine)
    )
    recovered = JudgeDispatchCoordinator(PostgresJudgeDispatchLedger(engine), authority)
    sends = []

    async def send() -> DeliveryReport:
        sends.append(True)
        return _successful_report()

    call = _call(aggregate, send, terms=policy.terms)
    blocked = await recovered.dispatch(aggregate, call, fencing_token=1, check_eligible=_eligible)
    assert blocked.unavailable == "PROVIDER_INELIGIBLE"
    assert authority.reserve_count == 0 and sends == []

    valid_plan = call.plan.model_copy(
        update={"identity": call.plan.identity.model_copy(update={"configuration_version": "v2"})}
    )
    allowed = await recovered.dispatch(
        aggregate,
        replace(call, plan=valid_plan),
        fencing_token=1,
        check_eligible=_eligible,
    )
    assert allowed.attempt is not None and allowed.attempt.state == AttemptState.SETTLED
    assert authority.reserve_count == 1 and sends == [True]


async def test_uncertain_usage_retains_conservative_hold_and_suspends_at_both_ledgers(
    engine: AsyncEngine,
) -> None:
    from pytest import raises

    original = _aggregate_grant("tenant-a", "uncertain-cap")
    grant = original.model_copy(
        update={"caps": original.caps.model_copy(update={"max_billable_tokens": 125})}
    )
    policy = _policy(grant, 10)
    authority = ReferenceBudgetAuthority(
        {("tenant-a", "app-a"): policy}, clock=partial(_database_now, engine)
    )
    ledger = PostgresJudgeDispatchLedger(engine)
    coordinator = JudgeDispatchCoordinator(ledger, authority)

    async def uncertain() -> DeliveryReport:
        return DeliveryReport(
            reconciliation_id="ambiguous",
            send_state=SendState.UNKNOWN,
            total_billable_tokens=45,
            input_tokens=40,
            output_tokens=10,
            reasoning_tokens=10,
            cached_input_tokens=40,
        )

    call = _call(grant, uncertain, terms=policy.terms)
    result = await coordinator.dispatch(grant, call, fencing_token=1, check_eligible=_eligible)
    assert (
        result.attempt
        and result.attempt.delivery_report
        and result.attempt.delivery_report.observed_tokens == 100
    )
    assert result.attempt.authority_acknowledged
    durable = await ledger.get(grant.scope, call.plan.identity.attempt_id)
    assert durable and durable.state == AttemptState.RECONCILIATION_PENDING

    revised_call = _call(grant, uncertain, terms=policy.terms)
    revised_plan = revised_call.plan.model_copy(
        update={
            "identity": revised_call.plan.identity.model_copy(
                update={"configuration_version": "v2"}
            )
        }
    )
    denied = await coordinator.dispatch(
        grant, replace(revised_call, plan=revised_plan), fencing_token=1, check_eligible=_eligible
    )
    assert denied.unavailable == "BUDGET_EXHAUSTED"
    with raises(AuthorityRefused, match="BUDGET_EXHAUSTED"):
        await authority.reserve(revised_plan, grant.caps, key="new-revision-same-cap")

    next_grant = _aggregate_grant("tenant-a", "another-evaluation")
    same_profile = _call(next_grant, uncertain, terms=policy.terms)
    for _ in range(2):
        restarted = JudgeDispatchCoordinator(PostgresJudgeDispatchLedger(engine), authority)
        denied = await restarted.dispatch(
            next_grant, same_profile, fencing_token=1, check_eligible=_eligible
        )
        assert denied.unavailable == "PROVIDER_INELIGIBLE"
    with raises(AuthorityRefused, match="AUTHORIZATION_DENIED"):
        await authority.reserve(same_profile.plan, next_grant.caps, key="same-revision-new-cap")


async def test_a_slow_recovery_head_cannot_starve_a_healthy_tail(engine: AsyncEngine) -> None:
    ledger = PostgresJudgeDispatchLedger(engine)
    grant = _aggregate_grant("tenant-a", "recover-page")
    policy = _policy(grant, 10)

    class Authority(ReferenceBudgetAuthority):
        pending = True
        seen: list[str]

        async def reconcile(self, admission, report, **kwargs):
            if self.pending:
                raise AuthorityRefused("BUDGET_AUTHORITY_UNAVAILABLE")
            self.seen.append(admission.identity.attempt_id)
            if admission.identity.attempt_id == "a-head":
                await asyncio.Event().wait()
            return await super().reconcile(admission, report, **kwargs)

    authority = Authority({("tenant-a", "app-a"): policy}, clock=partial(_database_now, engine))
    authority.seen = []
    coordinator = JudgeDispatchCoordinator(ledger, authority)

    async def send() -> DeliveryReport:
        return _successful_report()

    for name in ("a-head", "z-tail"):
        call = _call(grant, send, terms=policy.terms)
        plan = call.plan.model_copy(
            update={"identity": call.plan.identity.model_copy(update={"attempt_id": name})}
        )
        result = await coordinator.dispatch(
            grant, replace(call, plan=plan), fencing_token=1, check_eligible=_eligible
        )
        assert result.attempt and not result.attempt.authority_acknowledged
    authority.pending = False
    cursor = await coordinator.recover_page(limit=2, item_timeout=0.05)
    assert cursor == "z-tail" and authority.seen == ["a-head", "z-tail"]
    tail = await ledger.get(grant.scope, "z-tail")
    assert tail and tail.authority_acknowledged
    assert await coordinator.recover_page(after=cursor, limit=2, item_timeout=0.05) is None
    await coordinator.recover_page(limit=2, item_timeout=0.05)
    assert authority.seen == ["a-head", "z-tail", "a-head"]


@pytest.mark.parametrize("park", ["credential", "provider"])
async def test_dispatch_deadline_preserves_send_claim_boundary_and_recovery(
    engine: AsyncEngine, park: str
) -> None:
    grant = _aggregate_grant("tenant-a", "deadline")
    policy = _policy(grant, 1)
    authority = ReferenceBudgetAuthority(
        {("tenant-a", "app-a"): policy}, clock=partial(_database_now, engine)
    )
    ledger = PostgresJudgeDispatchLedger(engine)
    coordinator = JudgeDispatchCoordinator(ledger, authority)
    calls = []

    async def preflight() -> bool:
        calls.append("credential")
        if park == "credential":
            await asyncio.Event().wait()
        return True

    async def send() -> DeliveryReport:
        calls.append("provider")
        await asyncio.Event().wait()
        raise AssertionError("a parked provider must be interrupted at the deadline")

    call = replace(
        _call(grant, send, terms=policy.terms),
        preflight=preflight,
        deadline=datetime.now(timezone.utc) + timedelta(milliseconds=650),
    )
    outcome = await asyncio.wait_for(
        coordinator.dispatch(grant, call, fencing_token=1, check_eligible=_eligible), timeout=3
    )
    if park == "credential":
        assert outcome.unavailable == "CANCELLED" and calls == ["credential"]
    else:
        assert calls == ["credential", "provider"]
        assert outcome.attempt and outcome.attempt.send_claim and outcome.attempt.delivery_report
        assert outcome.attempt.delivery_report.send_state == SendState.UNKNOWN
    assert await coordinator.recover_page() is None
    durable = await ledger.get(grant.scope, call.plan.identity.attempt_id)
    assert durable is not None
    if park == "credential":
        assert durable.state == AttemptState.RELEASED and durable.send_claim is None
    else:
        assert (
            durable.state == AttemptState.RECONCILIATION_PENDING and durable.authority_acknowledged
        )
        assert durable.send_claim is not None and durable.delivery_report is not None
        assert durable.delivery_report.send_state == SendState.UNKNOWN

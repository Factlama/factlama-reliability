"""PostgreSQL grants, capacity accounting, and the single-use send claim."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from decimal import Decimal
from hashlib import sha256
from uuid import uuid4

from sqlalchemy import BigInteger, Row, cast, func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from storage.judge_dispatch import (
    Admission,
    AttemptBounds,
    AttemptIdentity,
    AttemptPlan,
    AttemptState,
    Cost,
    DeliveryReport,
    DispatchAttempt,
    DispatchPermit,
    DispatchRejected,
    EvaluationGrant,
    EvaluationScope,
    PinnedEvaluation,
    SendClaim,
    SendState,
)
from storage.models import JobState
from storage.postgres.tables import jobs
from storage.postgres.tables import judge_configuration_suspensions as suspensions
from storage.postgres.tables import judge_dispatch_attempts as attempts
from storage.postgres.tables import judge_evaluation_grants as grants
from storage.postgres.tables import judge_evaluation_routes as routes

_BEFORE_SEND = {AttemptState.PREPARED, AttemptState.RESERVED, AttemptState.DISPATCH_AUTHORIZED}


class PostgresJudgeDispatchLedger:
    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

    async def register_evaluation(self, grant: EvaluationGrant) -> EvaluationGrant:
        """Pin the authenticated grant and request digest across retries."""
        async with self._engine.begin() as conn:
            return await self._insert_grant(conn, grant)

    async def _insert_grant(self, conn: AsyncConnection, grant: EvaluationGrant) -> EvaluationGrant:
        await conn.execute(
            insert(grants)
            .values(
                evaluation_id=grant.scope.evaluation_id, grant_json=grant.model_dump(mode="json")
            )
            .on_conflict_do_nothing(index_elements=[grants.c.evaluation_id])
        )
        stored = await self._grant(conn, grant.scope)
        if stored != grant:
            raise DispatchRejected("CONFLICT")
        return stored

    async def pin_evaluation(
        self, proposed: PinnedEvaluation, *, fencing_token: int
    ) -> PinnedEvaluation:
        async with self._engine.begin() as conn:
            job = await _lock_job(conn, proposed.job_id)
            _assert_active_job(job, proposed.scope, fencing_token, await _now(conn))
            stored = await self._pinned(conn, proposed.scope, proposed.request_digest)
            if stored is not None:
                return stored
            await conn.execute(
                insert(routes).values(
                    evaluation_id=proposed.scope.evaluation_id,
                    routing_json=proposed.model_dump(mode="json"),
                )
            )
            if proposed.grant is not None:
                await self._insert_grant(conn, proposed.grant)
            return proposed

    async def get_pinned(
        self, scope: EvaluationScope, request_digest: str
    ) -> PinnedEvaluation | None:
        async with self._engine.connect() as conn:
            return await self._pinned(conn, scope, request_digest)

    @staticmethod
    async def _pinned(
        conn: AsyncConnection, scope: EvaluationScope, request_digest: str
    ) -> PinnedEvaluation | None:
        payload = await conn.scalar(
            select(routes.c.routing_json).where(routes.c.evaluation_id == scope.evaluation_id)
        )
        if payload is None:
            return None
        pinned = PinnedEvaluation.model_validate(payload)
        if pinned.scope != scope or pinned.request_digest != request_digest:
            raise DispatchRejected("CONFLICT")
        return pinned

    async def assert_profile_available(self, identity: AttemptIdentity) -> None:
        async with self._engine.begin() as conn:
            await _assert_profile_available(conn, identity)

    async def prepare(
        self, plan: AttemptPlan, *, fencing_token: int, deadline: datetime | None = None
    ) -> DispatchAttempt:
        """Hold capacity before any authority write, including retries across workers."""
        async with self._transaction(plan.scope, fencing_token=fencing_token) as (conn, grant, job):
            now = await self._assert_active(conn, grant, fencing_token, job)
            if deadline is not None and deadline <= now:
                raise DispatchRejected("EXPIRED")
            terms = plan.authority_terms
            if (grant.capability == "AGGREGATE_AUTHORITY") != (terms is not None) or (
                terms is not None
                and (terms.policy_id, terms.policy_version)
                != (grant.policy_id, grant.policy_version)
            ):
                raise DispatchRejected("CONFLICT")
            current = await self._get(conn, plan.identity.attempt_id, plan.scope)
            if current is not None:
                if current.plan != plan:
                    raise DispatchRejected("CONFLICT")
                if (
                    current.state in _BEFORE_SEND
                    and current.prepared_fencing_token != fencing_token
                ):
                    return await self._save(
                        conn, current.model_copy(update={"prepared_fencing_token": fencing_token})
                    )
                return current
            await _assert_profile_available(conn, plan.identity)
            rows = await conn.scalars(
                select(attempts.c.attempt_json).where(
                    attempts.c.evaluation_id == plan.scope.evaluation_id
                )
            )
            _apply_caps(grant, plan.bounds, [DispatchAttempt.model_validate(row) for row in rows])
            attempt = DispatchAttempt(
                plan=plan,
                state=AttemptState.PREPARED,
                prepared_fencing_token=fencing_token,
                prepared_until=min(deadline, grant.expires_at) if deadline is not None else None,
            )
            inserted = await conn.execute(
                insert(attempts)
                .values(
                    attempt_id=plan.identity.attempt_id,
                    evaluation_id=plan.scope.evaluation_id,
                    state=attempt.state,
                    attempt_json=attempt.model_dump(mode="json"),
                )
                .on_conflict_do_nothing(index_elements=[attempts.c.attempt_id])
                .returning(attempts.c.attempt_id)
            )
            if inserted.scalar_one_or_none() is None:
                raise DispatchRejected("CONFLICT")
            return attempt

    async def record_admission(
        self, scope: EvaluationScope, admission: Admission
    ) -> DispatchAttempt:
        """Attach even a late reply to permit recovery/cancellation of the hold."""
        async with self._transaction(scope) as (conn, _, _):
            attempt = await self._require(conn, scope, admission.identity.attempt_id)
            if not admission.matches(attempt.plan):
                raise DispatchRejected("CONFLICT")
            if attempt.admission == admission:
                return attempt
            if attempt.admission is not None or attempt.state not in (
                AttemptState.PREPARED,
                AttemptState.CANCEL_PENDING,
            ):
                raise DispatchRejected("CONFLICT")
            return await self._save(
                conn,
                attempt.model_copy(
                    update={
                        "admission": admission,
                        "state": (
                            AttemptState.CANCEL_PENDING
                            if attempt.state == AttemptState.CANCEL_PENDING
                            else AttemptState.RESERVED
                        ),
                    }
                ),
            )

    async def record_permit(
        self, scope: EvaluationScope, permit: DispatchPermit
    ) -> DispatchAttempt:
        async with self._transaction(scope) as (conn, _, _):
            attempt = await self._require(conn, scope, permit.identity.attempt_id)
            admission = attempt.admission
            if (
                admission is None
                or admission.identity != permit.identity
                or admission.reservation_id != permit.reservation_id
                or permit.issued_at < admission.admitted_at
                or permit.expires_at > admission.expires_at
            ):
                raise DispatchRejected("CONFLICT")
            if attempt.permit == permit:
                return attempt
            if attempt.permit is not None or attempt.state not in (
                AttemptState.RESERVED,
                AttemptState.CANCEL_PENDING,
            ):
                raise DispatchRejected("CONFLICT")
            owner = await conn.execute(
                select(attempts.c.attempt_id).where(attempts.c.permit_id == permit.permit_id)
            )
            if owner.scalar_one_or_none() is not None:
                raise DispatchRejected("CONFLICT")
            return await self._save(
                conn,
                attempt.model_copy(
                    update={
                        "permit": permit,
                        "state": (
                            AttemptState.CANCEL_PENDING
                            if attempt.state == AttemptState.CANCEL_PENDING
                            else AttemptState.DISPATCH_AUTHORIZED
                        ),
                    }
                ),
            )

    async def authorize_local(
        self, scope: EvaluationScope, attempt_id: str, *, fencing_token: int
    ) -> DispatchAttempt:
        async with self._transaction(scope, fencing_token=fencing_token) as (conn, grant, job):
            now = await self._assert_active(conn, grant, fencing_token, job)
            attempt = await self._require(conn, scope, attempt_id)
            if (
                grant.capability != "PER_EVALUATION_ONLY"
                or attempt.plan.authority_terms is not None
            ):
                raise DispatchRejected("CONFLICT")
            if attempt.state != AttemptState.PREPARED:
                return attempt
            await _assert_profile_available(conn, attempt.plan.identity)
            admission = Admission(
                reservation_id=uuid4().hex,
                identity=attempt.plan.identity,
                approved_bounds=attempt.plan.bounds,
                admitted_at=now,
                expires_at=min(grant.expires_at, now + timedelta(seconds=30)),
            )
            permit = DispatchPermit(
                permit_id=uuid4().hex,
                reservation_id=admission.reservation_id,
                identity=attempt.plan.identity,
                issued_at=now,
                expires_at=min(admission.expires_at, now + timedelta(seconds=10)),
            )
            return await self._save(
                conn,
                attempt.model_copy(
                    update={
                        "admission": admission,
                        "permit": permit,
                        "state": AttemptState.DISPATCH_AUTHORIZED,
                    }
                ),
            )

    async def claim_send(
        self,
        scope: EvaluationScope,
        attempt_id: str,
        permit_id: str,
        final_bounds: AttemptBounds,
        *,
        fencing_token: int,
    ) -> SendClaim:
        """Commit before provider I/O. A replay can read the receipt but cannot send."""
        async with self._transaction(scope, fencing_token=fencing_token) as (conn, grant, job):
            attempt = await self._require(conn, scope, attempt_id)
            await _assert_profile_available(conn, attempt.plan.identity)
            now = await self._assert_active(conn, grant, fencing_token, job)
            permit = attempt.permit
            admission = attempt.admission
            if attempt.state == AttemptState.CANCEL_PENDING:
                raise DispatchRejected("CANCELLED")
            if (
                attempt.state != AttemptState.DISPATCH_AUTHORIZED
                or attempt.prepared_fencing_token != fencing_token
                or permit is None
                or admission is None
                or permit.permit_id != permit_id
                or not final_bounds.within(admission.approved_bounds)
            ):
                raise DispatchRejected("CONFLICT")
            if (
                attempt.prepared_until is not None and now >= attempt.prepared_until
            ) or not permit.issued_at <= now < permit.expires_at:
                raise DispatchRejected("EXPIRED")
            receipt = SendClaim(
                transition_id=uuid4().hex,
                evaluation_id=scope.evaluation_id,
                attempt=attempt.plan.identity,
                reservation_id=permit.reservation_id,
                permit_id=permit_id,
                fencing_token=fencing_token,
                committed_at=now,
                final_bounds=final_bounds,
            )
            await self._save(
                conn,
                attempt.model_copy(
                    update={"state": AttemptState.SEND_CLAIMED, "send_claim": receipt}
                ),
            )
            return receipt

    async def request_cancel(self, scope: EvaluationScope, attempt_id: str) -> DispatchAttempt:
        """A winning cancellation records durable intent and prevents all sends."""
        async with self._transaction(scope) as (conn, _, _):
            attempt = await self._require(conn, scope, attempt_id)
            if attempt.state in (AttemptState.CANCEL_PENDING, AttemptState.RELEASED):
                return attempt
            if attempt.state not in (
                AttemptState.PREPARED,
                AttemptState.RESERVED,
                AttemptState.DISPATCH_AUTHORIZED,
            ):
                raise DispatchRejected("CONFLICT")
            return await self._save(
                conn, attempt.model_copy(update={"state": AttemptState.CANCEL_PENDING})
            )

    async def acknowledge_cancel(self, scope: EvaluationScope, attempt_id: str) -> DispatchAttempt:
        """Used after verified remote release or a proven reserve denial."""
        async with self._transaction(scope) as (conn, _, _):
            attempt = await self._require(conn, scope, attempt_id)
            if attempt.state == AttemptState.RELEASED:
                return attempt
            if attempt.state != AttemptState.CANCEL_PENDING:
                raise DispatchRejected("CONFLICT")
            return await self._save(
                conn, attempt.model_copy(update={"state": AttemptState.RELEASED})
            )

    async def record_report(
        self, scope: EvaluationScope, receipt: SendClaim, report: DeliveryReport
    ) -> DispatchAttempt:
        """Persist the exact accounting report before attempting external delivery."""
        async with self._transaction(scope) as (conn, _, _):
            attempt = await self._require(conn, scope, receipt.attempt.attempt_id)
            if attempt.send_claim != receipt or (
                report.outcome is not None and report.outcome.completed_at < receipt.committed_at
            ):
                raise DispatchRejected("CONFLICT")
            if attempt.plan.evidence_selection is not None:
                report = report.validate_citations(
                    frozenset(attempt.plan.evidence_selection.evidence_ids)
                )
            if report in (
                *attempt.delivery_history,
                attempt.delivery_report,
                attempt.queued_report,
            ):
                return attempt
            if attempt.state == AttemptState.SEND_CLAIMED:
                await _record_overrun(conn, receipt, report)
                return await self._save(conn, _start_report(attempt, report))
            previous = attempt.delivery_report
            if (
                attempt.state != AttemptState.RECONCILIATION_PENDING
                or previous is None
                or attempt.queued_report is not None
                or any(
                    item.reconciliation_id == report.reconciliation_id
                    for item in attempt.delivery_history
                )
                or not report.refines(previous)
            ):
                raise DispatchRejected("CONFLICT")
            await _record_overrun(conn, receipt, report)
            if attempt.authority_acknowledged:
                return await self._save(conn, _start_report(attempt, report))
            return await self._save(conn, attempt.model_copy(update={"queued_report": report}))

    async def recover_lost_send(self, scope: EvaluationScope, attempt_id: str) -> DispatchAttempt:
        """A page can contain live senders. Recheck ownership while holding the job lock."""
        async with self._transaction(scope, inspect_owner=True) as (conn, grant, job):
            attempt = await self._require(conn, scope, attempt_id)
            receipt = attempt.send_claim
            if attempt.state != AttemptState.SEND_CLAIMED or receipt is None:
                return attempt
            try:
                now = await self._assert_active(
                    conn, grant, receipt.fencing_token, job, for_recovery=True
                )
                if attempt.prepared_until is not None and now >= attempt.prepared_until:
                    raise DispatchRejected("EXPIRED")
            except DispatchRejected:
                report = DeliveryReport(reconciliation_id=uuid4().hex, send_state=SendState.UNKNOWN)
                return await self._save(conn, _start_report(attempt, report))
            return attempt

    async def cancel_expired_presend(
        self, scope: EvaluationScope, attempt_id: str
    ) -> DispatchAttempt:
        async with self._transaction(scope, inspect_owner=True) as (conn, grant, job):
            attempt = await self._require(conn, scope, attempt_id)
            if attempt.state not in _BEFORE_SEND:
                return attempt
            try:
                now = await self._assert_active(conn, grant, attempt.prepared_fencing_token, job)
            except DispatchRejected:
                pass
            else:
                expiry = (
                    attempt.permit.expires_at
                    if attempt.permit
                    else (attempt.admission.expires_at if attempt.admission else grant.expires_at)
                )
                if now < expiry and (
                    attempt.prepared_until is None or now < attempt.prepared_until
                ):
                    return attempt
            return await self._save(
                conn, attempt.model_copy(update={"state": AttemptState.CANCEL_PENDING})
            )

    async def acknowledge_report(
        self, scope: EvaluationScope, attempt_id: str, reconciliation_id: str
    ) -> DispatchAttempt:
        async with self._transaction(scope) as (conn, _, _):
            attempt = await self._require(conn, scope, attempt_id)
            report = attempt.delivery_report
            if any(
                item.reconciliation_id == reconciliation_id for item in attempt.delivery_history
            ):
                return attempt
            if report is None or report.reconciliation_id != reconciliation_id:
                raise DispatchRejected("CONFLICT")
            if attempt.authority_acknowledged:
                return attempt
            if attempt.queued_report is not None:
                return await self._save(conn, _start_report(attempt, attempt.queued_report))
            state = AttemptState.RECONCILIATION_PENDING
            if report.send_state == SendState.NOT_SENT:
                state = AttemptState.RELEASED
            elif report.send_state == SendState.SENT and report.fully_measured:
                state = AttemptState.SETTLED
            return await self._save(
                conn, attempt.model_copy(update={"state": state, "authority_acknowledged": True})
            )

    async def get(self, scope: EvaluationScope, attempt_id: str) -> DispatchAttempt | None:
        async with self._engine.connect() as conn:
            return await self._get(conn, attempt_id, scope)

    async def get_grant(self, scope: EvaluationScope) -> EvaluationGrant:
        async with self._engine.connect() as conn:
            return await self._grant(conn, scope)

    async def list_recovery(self, *, after: str = "", limit: int = 100) -> list[DispatchAttempt]:
        """Page durable intents, including unobserved sends left by a crashed dispatcher."""
        async with self._engine.connect() as conn:
            rows = await conn.scalars(
                select(attempts.c.attempt_json)
                .where(
                    attempts.c.state.in_(
                        (
                            AttemptState.PREPARED,
                            AttemptState.RESERVED,
                            AttemptState.DISPATCH_AUTHORIZED,
                            AttemptState.CANCEL_PENDING,
                            AttemptState.SEND_CLAIMED,
                            AttemptState.RECONCILIATION_PENDING,
                        )
                    ),
                    attempts.c.attempt_id > after,
                )
                .order_by(attempts.c.attempt_id)
                .limit(limit)
            )
            return [DispatchAttempt.model_validate(row) for row in rows]

    @asynccontextmanager
    async def _transaction(
        self,
        scope: EvaluationScope,
        *,
        fencing_token: int | None = None,
        inspect_owner: bool = False,
    ) -> AsyncIterator[tuple[AsyncConnection, EvaluationGrant, Row | None]]:
        async with self._engine.begin() as conn:
            grant = await self._grant(conn, scope)
            job = None
            if (fencing_token is not None or inspect_owner) and grant.job_id is not None:
                job = await _lock_job(conn, grant.job_id)
            await self._grant(conn, scope, lock=True)
            yield conn, grant, job

    @staticmethod
    async def _assert_active(
        conn: AsyncConnection,
        grant: EvaluationGrant,
        fencing_token: int,
        job: Row | None,
        *,
        for_recovery: bool = False,
    ) -> datetime:
        now = await _now(conn)
        if not grant.starts_at <= now < grant.expires_at:
            raise DispatchRejected("EXPIRED")
        if grant.job_id is None:
            if fencing_token != 1:
                raise DispatchRejected("FENCED")
            return now
        _assert_active_job(job, grant.scope, fencing_token, now, for_recovery=for_recovery)
        return now

    @staticmethod
    async def _grant(
        conn: AsyncConnection, scope: EvaluationScope, *, lock: bool = False
    ) -> EvaluationGrant:
        query = select(grants.c.grant_json).where(grants.c.evaluation_id == scope.evaluation_id)
        if lock:
            query = query.with_for_update()
        payload = await conn.scalar(query)
        grant = EvaluationGrant.model_validate(payload) if payload is not None else None
        if grant is None or grant.scope != scope:
            raise DispatchRejected("FENCED")
        return grant

    @staticmethod
    async def _get(
        conn: AsyncConnection, attempt_id: str, scope: EvaluationScope
    ) -> DispatchAttempt | None:
        payload = await conn.scalar(
            select(attempts.c.attempt_json).where(
                attempts.c.attempt_id == attempt_id,
                attempts.c.evaluation_id == scope.evaluation_id,
            )
        )
        if payload is None:
            return None
        attempt = DispatchAttempt.model_validate(payload)
        return attempt if attempt.plan.scope == scope else None

    async def _require(
        self, conn: AsyncConnection, scope: EvaluationScope, attempt_id: str
    ) -> DispatchAttempt:
        attempt = await self._get(conn, attempt_id, scope)
        if attempt is None:
            raise DispatchRejected("FENCED")
        return attempt

    @staticmethod
    async def _save(conn: AsyncConnection, attempt: DispatchAttempt) -> DispatchAttempt:
        await conn.execute(
            update(attempts)
            .where(attempts.c.attempt_id == attempt.plan.identity.attempt_id)
            .values(
                state=attempt.state,
                permit_id=attempt.permit.permit_id if attempt.permit else None,
                attempt_json=attempt.model_dump(mode="json"),
            )
        )
        return attempt


async def _lock_job(conn: AsyncConnection, job_id: str) -> Row | None:
    return (
        await conn.execute(select(jobs).where(jobs.c.job_id == job_id).with_for_update())
    ).one_or_none()


def _assert_active_job(
    job: Row | None,
    scope: EvaluationScope,
    fencing_token: int,
    now: datetime,
    *,
    for_recovery: bool = False,
) -> None:
    if (
        job is None
        or (job.tenant_id, job.project_id, job.application_id)
        != (scope.tenant_id, scope.project_id, scope.application_id)
        or job.state != JobState.RUNNING.value
        or job.fencing_token != fencing_token
        or job.lease_expires_at is None
        or job.lease_expires_at <= now
    ):
        raise DispatchRejected("FENCED")
    if job.cancel_requested and not for_recovery:
        raise DispatchRejected("CANCELLED")
    if job.deadline <= now:
        raise DispatchRejected("EXPIRED")


def _profile_namespace(identity: AttemptIdentity) -> dict[str, str]:
    return {
        "tenant_id": identity.tenant_id,
        "application_id": identity.application_id,
        "profile_id": identity.profile_id,
        "configuration_version": identity.configuration_version,
    }


async def _lock_profile(conn: AsyncConnection, scoped: dict[str, str]) -> None:
    value = sha256(b"adr026.profile.suspension\0" + repr(tuple(scoped.values())).encode()).digest()
    key = int.from_bytes(value[:8], "big", signed=True)
    await conn.execute(select(func.pg_advisory_xact_lock(cast(key, BigInteger))))


async def _assert_profile_available(conn: AsyncConnection, identity: AttemptIdentity) -> None:
    scoped = _profile_namespace(identity)
    await _lock_profile(conn, scoped)
    if await conn.scalar(select(suspensions.c.attempt_id).filter_by(**scoped)) is not None:
        raise DispatchRejected("CONFIGURATION_SUSPENDED")


async def _record_overrun(
    conn: AsyncConnection, receipt: SendClaim, report: DeliveryReport
) -> None:
    if report.exceeds(receipt.final_bounds):
        scoped = _profile_namespace(receipt.attempt)
        await _lock_profile(conn, scoped)
        await conn.execute(
            insert(suspensions)
            .values(**scoped, attempt_id=receipt.attempt.attempt_id)
            .on_conflict_do_nothing()
        )


async def _now(conn: AsyncConnection) -> datetime:
    return (await conn.execute(select(func.clock_timestamp()))).scalar_one()


def _start_report(attempt: DispatchAttempt, report: DeliveryReport) -> DispatchAttempt:
    history = attempt.delivery_history
    if attempt.delivery_report is not None:
        history = (*history, attempt.delivery_report)
    return attempt.model_copy(
        update={
            "state": AttemptState.RECONCILIATION_PENDING,
            "delivery_report": report,
            "delivery_history": history,
            "queued_report": None,
            "authority_acknowledged": False,
        }
    )


def _apply_caps(
    grant: EvaluationGrant, new_bounds: AttemptBounds, existing: list[DispatchAttempt]
) -> None:
    active = [attempt for attempt in existing if attempt.state != AttemptState.RELEASED]
    caps = grant.caps
    if len(active) >= caps.max_judge_requests:
        raise DispatchRejected("BUDGET_EXHAUSTED")
    tokens = new_bounds.max_billable_tokens
    cost = _cost_units(new_bounds.max_cost, caps.max_cost)
    for attempt in active:
        held = attempt.plan.bounds
        report = attempt.queued_report or attempt.delivery_report
        held_tokens = held.max_billable_tokens
        held_cost = _cost_units(held.max_cost, caps.max_cost)
        if report is not None:
            observed_tokens = report.observed_tokens
            measured_cost = _cost_units(report.cost, caps.max_cost, require=False)
            # ADR-026 section 4: once the send is known SENT, each
            # *complete* dimension releases its unused capacity
            # independently -- tokens and cost separately, and only for
            # the dimension the provider actually reported in full.
            # PER_EVALUATION_ONLY is this ledger's own accounting and
            # releases as soon as the report is recorded; an aggregate
            # reservation stays held until the authority has acknowledged
            # the same report, because capacity there is the authority's
            # to settle. An UNKNOWN send releases nothing. The request
            # slot itself is never released: a SENT attempt stays out of
            # `RELEASED`, so it keeps counting against the
            # `max_judge_requests` check above regardless of usage.
            if report.send_state == SendState.SENT and (
                grant.capability == "PER_EVALUATION_ONLY" or attempt.authority_acknowledged
            ):
                if report.total_billable_tokens is not None:
                    held_tokens = observed_tokens
                if report.cost is not None:
                    held_cost = measured_cost
            held_tokens = max(held_tokens, observed_tokens)
            held_cost = max(held_cost, measured_cost)
        tokens += held_tokens
        cost += held_cost
    if tokens > caps.max_billable_tokens or cost > _cost_units(caps.max_cost, caps.max_cost):
        raise DispatchRejected("BUDGET_EXHAUSTED")


def _cost_units(cost: Cost | None, ceiling: Cost | None, *, require: bool = True) -> int:
    if ceiling is None:
        return 0
    if cost is None and not require:
        return 0
    if cost is None or not cost.comparable_to(ceiling):
        raise DispatchRejected("BUDGET_EXHAUSTED")
    numerator, denominator = Decimal(cost.amount).as_integer_ratio()
    return numerator * 100_000_000 // denominator

"""One fenced dispatch and durable reconciliation path for a prepared judge call."""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from typing import Literal, Protocol, TypeVar
from uuid import uuid4

from storage.judge_dispatch import (
    Admission,
    AttemptBounds,
    AttemptIdentity,
    AttemptPlan,
    AttemptState,
    DeliveryReport,
    DispatchAttempt,
    DispatchPermit,
    DispatchRejected,
    EvaluationCaps,
    EvaluationGrant,
    EvaluationScope,
    JudgeOutcome,
    PinnedEvaluation,
    SendClaim,
    SendState,
)

logger = logging.getLogger(__name__)

UnavailableReason = Literal[
    "BUDGET_EXHAUSTED",
    "BUDGET_AUTHORITY_UNAVAILABLE",
    "AUTHORIZATION_DENIED",
    "CANCELLED",
    "PROVIDER_INELIGIBLE",
    "REVOKED",
]


class AuthorityRefused(Exception):
    def __init__(self, reason: UnavailableReason) -> None:
        self.reason = reason
        super().__init__(reason)


@dataclass(frozen=True)
class ReservationStatus:
    admission: Admission
    state: Literal[
        "RESERVED",
        "DISPATCH_AUTHORIZED",
        "SENT",
        "SEND_UNKNOWN",
        "RECONCILIATION_PENDING",
        "SETTLED",
        "RELEASED",
    ]


class BudgetAuthority(Protocol):
    """Authenticated application budget authority. Each write is idempotent."""

    async def reserve(self, plan: AttemptPlan, caps: EvaluationCaps, *, key: str) -> Admission: ...
    async def authorize(
        self, admission: Admission, *, key: str
    ) -> tuple[Admission, DispatchPermit]: ...
    async def cancel(self, admission: Admission, *, key: str) -> ReservationStatus: ...
    async def reconcile(
        self, admission: Admission, report: DeliveryReport, *, supersedes: str | None, key: str
    ) -> ReservationStatus: ...


class DispatchLedger(Protocol):
    async def register_evaluation(self, grant: EvaluationGrant) -> EvaluationGrant: ...
    async def pin_evaluation(
        self, proposed: PinnedEvaluation, *, fencing_token: int
    ) -> PinnedEvaluation: ...
    async def get_pinned(
        self, scope: EvaluationScope, request_digest: str
    ) -> PinnedEvaluation | None: ...
    async def assert_profile_available(self, identity: AttemptIdentity) -> None: ...
    async def prepare(
        self, plan: AttemptPlan, *, fencing_token: int, deadline: datetime | None = None
    ) -> DispatchAttempt: ...
    async def record_admission(
        self, scope: EvaluationScope, admission: Admission
    ) -> DispatchAttempt: ...
    async def record_permit(
        self, scope: EvaluationScope, permit: DispatchPermit
    ) -> DispatchAttempt: ...
    async def authorize_local(
        self, scope: EvaluationScope, attempt_id: str, *, fencing_token: int
    ) -> DispatchAttempt: ...
    async def claim_send(
        self,
        scope: EvaluationScope,
        attempt_id: str,
        permit_id: str,
        final_bounds: AttemptBounds,
        *,
        fencing_token: int,
    ) -> SendClaim: ...
    async def request_cancel(self, scope: EvaluationScope, attempt_id: str) -> DispatchAttempt: ...
    async def acknowledge_cancel(
        self, scope: EvaluationScope, attempt_id: str
    ) -> DispatchAttempt: ...
    async def record_report(
        self, scope: EvaluationScope, receipt: SendClaim, report: DeliveryReport
    ) -> DispatchAttempt: ...
    async def acknowledge_report(
        self, scope: EvaluationScope, attempt_id: str, reconciliation_id: str
    ) -> DispatchAttempt: ...
    async def recover_lost_send(
        self, scope: EvaluationScope, attempt_id: str
    ) -> DispatchAttempt: ...
    async def cancel_expired_presend(
        self, scope: EvaluationScope, attempt_id: str
    ) -> DispatchAttempt: ...
    async def get(self, scope: EvaluationScope, attempt_id: str) -> DispatchAttempt | None: ...
    async def get_grant(self, scope: EvaluationScope) -> EvaluationGrant: ...
    async def list_recovery(
        self, *, after: str = "", limit: int = 100
    ) -> list[DispatchAttempt]: ...


@dataclass(frozen=True)
class PreparedJudgeCall:
    """The adapter binds the rendered payload, final bounds, and one I/O call."""

    plan: AttemptPlan
    evidence_ids: frozenset[str]
    send: Callable[[], Awaitable[DeliveryReport]]
    deadline: datetime
    preflight: Callable[[], Awaitable[bool]] | None = None


@dataclass(frozen=True)
class DispatchOutcome:
    attempt: DispatchAttempt | None = None
    unavailable: UnavailableReason | None = None


class JudgeDispatchCoordinator:
    def __init__(self, ledger: DispatchLedger, authority: BudgetAuthority | None) -> None:
        self._ledger = ledger
        self._authority = authority

    async def get_pinned(
        self, scope: EvaluationScope, request_digest: str
    ) -> PinnedEvaluation | None:
        return await self._ledger.get_pinned(scope, request_digest)

    async def pin_evaluation(
        self, candidate: PinnedEvaluation, *, fencing_token: int
    ) -> PinnedEvaluation:
        return await self._ledger.pin_evaluation(candidate, fencing_token=fencing_token)

    async def get_send(self, scope: EvaluationScope, attempt_id: str) -> DispatchAttempt | None:
        current = await self._ledger.get(scope, attempt_id)
        if current is None or current.send_claim is None:
            return None
        if current.state == AttemptState.SEND_CLAIMED:
            return await self._ledger.recover_lost_send(scope, attempt_id)
        return current

    async def dispatch(
        self,
        grant: EvaluationGrant,
        call: PreparedJudgeCall,
        *,
        fencing_token: int,
        check_eligible: Callable[[], Awaitable[UnavailableReason | None]],
    ) -> DispatchOutcome:
        plan = call.plan
        scope = plan.scope
        attempt_id = plan.identity.attempt_id
        if plan.rendered_digest is None or scope != grant.scope:
            return DispatchOutcome(unavailable="AUTHORIZATION_DENIED")
        if grant.capability == "AGGREGATE_AUTHORITY" and self._authority is None:
            return DispatchOutcome(unavailable="BUDGET_AUTHORITY_UNAVAILABLE")
        deadline = min(call.deadline, grant.expires_at)
        try:
            reason = await within_deadline(deadline, check_eligible)
            if reason is not None:
                return DispatchOutcome(unavailable=reason)
            await within_deadline(deadline, lambda: self._ledger.register_evaluation(grant))
            attempt = await within_deadline(
                deadline,
                lambda: self._ledger.prepare(plan, fencing_token=fencing_token, deadline=deadline),
            )
        except (asyncio.TimeoutError, TimeoutError):
            return DispatchOutcome(unavailable="CANCELLED")
        except DispatchRejected as error:
            return DispatchOutcome(unavailable=_local_denial(error))
        if attempt.send_claim is not None:
            return DispatchOutcome(attempt=await self._ledger.recover_lost_send(scope, attempt_id))
        if attempt.state in (AttemptState.CANCEL_PENDING, AttemptState.RELEASED):
            return DispatchOutcome(unavailable="CANCELLED")
        if attempt.prepared_until is not None:
            deadline = min(deadline, attempt.prepared_until)
        try:
            attempt = await within_deadline(
                deadline, lambda: self._authorize(grant, attempt, fencing_token)
            )
        except (asyncio.TimeoutError, TimeoutError):
            return DispatchOutcome(unavailable="CANCELLED")
        except AuthorityRefused as error:
            if error.reason != "BUDGET_AUTHORITY_UNAVAILABLE":
                await self._cancel_before(deadline, attempt, grant)
            return DispatchOutcome(unavailable=error.reason)
        except DispatchRejected as error:
            if error.code == "CONFIGURATION_SUSPENDED":
                await self._cancel_before(deadline, attempt, grant)
            return DispatchOutcome(unavailable=_local_denial(error))
        permit = attempt.permit
        if permit is None:
            return DispatchOutcome(unavailable="AUTHORIZATION_DENIED")
        presend_deadline = min(deadline, permit.expires_at)
        try:
            reason = await within_deadline(presend_deadline, check_eligible)
            if reason is None and call.preflight is not None:
                if not await within_deadline(presend_deadline, call.preflight):
                    reason = "PROVIDER_INELIGIBLE"
                else:
                    reason = await within_deadline(presend_deadline, check_eligible)
        except (asyncio.TimeoutError, TimeoutError):
            reason = "CANCELLED"
        if reason is not None:
            await self._cancel_before(deadline, attempt, grant)
            return DispatchOutcome(unavailable=reason)
        try:
            receipt = await within_deadline(
                presend_deadline,
                lambda: self._ledger.claim_send(
                    scope, attempt_id, permit.permit_id, plan.bounds, fencing_token=fencing_token
                ),
            )
        except (asyncio.TimeoutError, TimeoutError):
            # The transaction may already have committed. Recovery inspects the durable state.
            return DispatchOutcome(unavailable="CANCELLED")
        except DispatchRejected as error:
            current = await self._ledger.get(scope, attempt_id)
            if current is not None and current.send_claim is not None:
                return DispatchOutcome(attempt=current)
            if error.code in ("CANCELLED", "EXPIRED", "CONFIGURATION_SUSPENDED"):
                await self._cancel_before(deadline, attempt, grant)
            return DispatchOutcome(unavailable=_local_denial(error))
        report = await _send(call, receipt, deadline)
        attempt = await self._ledger.record_report(scope, receipt, report)
        # The reconciliation intent is durable and the poller will retry it.
        with suppress(asyncio.TimeoutError, TimeoutError):
            attempt = await within_deadline(deadline, lambda: self._deliver_report(attempt))
        return DispatchOutcome(attempt=attempt)

    async def _cancel_before(
        self, deadline: datetime, attempt: DispatchAttempt, grant: EvaluationGrant
    ) -> None:
        # Recovery recognizes the durable attempt's pre-send expiry.
        with suppress(asyncio.TimeoutError, TimeoutError):
            await within_deadline(deadline, lambda: self._cancel(attempt, grant))

    async def _authorize(
        self, grant: EvaluationGrant, attempt: DispatchAttempt, fence: int
    ) -> DispatchAttempt:
        scope = attempt.plan.scope
        await self._ledger.assert_profile_available(attempt.plan.identity)
        if grant.capability == "PER_EVALUATION_ONLY":
            return await self._ledger.authorize_local(
                scope, attempt.plan.identity.attempt_id, fencing_token=fence
            )
        if attempt.admission is None:
            admission = await self._reserve(grant, attempt.plan)
            attempt = await self._ledger.record_admission(scope, admission)
        if attempt.state == AttemptState.RESERVED and attempt.admission is not None:
            admission = attempt.admission
            await self._ledger.assert_profile_available(attempt.plan.identity)
            echoed, permit = await self._authority_or_raise().authorize(
                admission, key=_operation_key(attempt.plan, "authorize")
            )
            if echoed != admission:
                raise DispatchRejected("CONFLICT")
            attempt = await self._ledger.record_permit(scope, permit)
        return attempt

    async def _reserve(self, grant: EvaluationGrant, plan: AttemptPlan) -> Admission:
        return await self._authority_or_raise().reserve(
            plan, grant.caps, key=_operation_key(plan, "reserve")
        )

    async def _cancel(self, attempt: DispatchAttempt, grant: EvaluationGrant) -> None:
        try:
            cancelled = await self._ledger.request_cancel(
                attempt.plan.scope, attempt.plan.identity.attempt_id
            )
        except DispatchRejected:
            return  # The local send claim won. Leave reconciliation to its owner.
        await self._deliver_cancel(cancelled, grant)

    async def _deliver_cancel(
        self, attempt: DispatchAttempt, grant: EvaluationGrant
    ) -> DispatchAttempt:
        if attempt.state != AttemptState.CANCEL_PENDING:
            return attempt
        scope = attempt.plan.scope
        attempt_id = attempt.plan.identity.attempt_id
        if grant.capability == "AGGREGATE_AUTHORITY":
            admission = attempt.admission
            if admission is None:
                # The original reserve reply may have been lost. Replay the exact write
                # to discover its decision before treating the hold as absent.
                try:
                    admission = await self._reserve(grant, attempt.plan)
                except AuthorityRefused as error:
                    if error.reason == "BUDGET_EXHAUSTED":
                        return await self._ledger.acknowledge_cancel(scope, attempt_id)
                    return attempt
                attempt = await self._ledger.record_admission(scope, admission)
            try:
                status = await self._authority_or_raise().cancel(
                    admission, key=_operation_key(attempt.plan, "cancel")
                )
            except AuthorityRefused:
                return attempt
            if status.admission != admission or status.state != "RELEASED":
                return attempt
        return await self._ledger.acknowledge_cancel(scope, attempt_id)

    async def _deliver_report(self, attempt: DispatchAttempt) -> DispatchAttempt:
        report = attempt.delivery_report
        admission = attempt.admission
        if report is None or admission is None or attempt.authority_acknowledged:
            return attempt
        if attempt.plan.authority_terms is not None:
            supersedes = (
                attempt.delivery_history[-1].reconciliation_id if attempt.delivery_history else None
            )
            try:
                status = await self._authority_or_raise().reconcile(
                    admission,
                    report,
                    supersedes=supersedes,
                    key=_operation_key(attempt.plan, f"reconcile:{report.reconciliation_id}"),
                )
            except AuthorityRefused:
                return attempt
            states = {
                SendState.NOT_SENT: ("RELEASED",),
                SendState.SENT: ("SETTLED" if report.fully_measured else "RECONCILIATION_PENDING",),
                SendState.UNKNOWN: ("SEND_UNKNOWN", "RECONCILIATION_PENDING"),
            }
            if status.admission != admission or status.state not in states[report.send_state]:
                return attempt
        return await self._ledger.acknowledge_report(
            attempt.plan.scope, attempt.plan.identity.attempt_id, report.reconciliation_id
        )

    async def recover_page(
        self, *, after: str = "", limit: int = 100, item_timeout: float = 8
    ) -> str | None:
        page = await self._ledger.list_recovery(after=after, limit=limit)
        for attempt in page:
            try:
                await asyncio.wait_for(self._recover_attempt(attempt), timeout=item_timeout)
            except Exception:
                logger.warning("Judge dispatch recovery attempt interrupted")
        return page[-1].plan.identity.attempt_id if page and len(page) == limit else None

    async def _recover_attempt(self, attempt: DispatchAttempt) -> None:
        scope = attempt.plan.scope
        attempt_id = attempt.plan.identity.attempt_id
        if attempt.state == AttemptState.SEND_CLAIMED:
            attempt = await self._ledger.recover_lost_send(scope, attempt_id)
        elif attempt.state in (
            AttemptState.PREPARED,
            AttemptState.RESERVED,
            AttemptState.DISPATCH_AUTHORIZED,
        ):
            attempt = await self._ledger.cancel_expired_presend(scope, attempt_id)
        if attempt.state == AttemptState.RECONCILIATION_PENDING:
            await self._deliver_report(attempt)
        elif attempt.state == AttemptState.CANCEL_PENDING:
            await self._deliver_cancel(attempt, await self._ledger.get_grant(scope))

    def _authority_or_raise(self) -> BudgetAuthority:
        if self._authority is None:
            raise AuthorityRefused("BUDGET_AUTHORITY_UNAVAILABLE")
        return self._authority


_T = TypeVar("_T")


async def within_deadline(deadline: datetime, operation: Callable[[], Awaitable[_T]]) -> _T:
    remaining = (deadline - datetime.now(timezone.utc)).total_seconds()
    if remaining <= 0:
        raise asyncio.TimeoutError
    return await asyncio.wait_for(operation(), timeout=remaining)


def _operation_key(plan: AttemptPlan, operation: str) -> str:
    return sha256(f"{plan.identity.model_dump_json()}:{operation}".encode()).hexdigest()


def _local_denial(error: DispatchRejected) -> UnavailableReason:
    if error.code == "BUDGET_EXHAUSTED":
        return "BUDGET_EXHAUSTED"
    if error.code in ("CANCELLED", "EXPIRED"):
        return "CANCELLED"
    if error.code == "CONFIGURATION_SUSPENDED":
        return "PROVIDER_INELIGIBLE"
    return "AUTHORIZATION_DENIED"


async def _send(call: PreparedJudgeCall, receipt: SendClaim, deadline: datetime) -> DeliveryReport:
    try:
        remaining = (deadline - datetime.now(timezone.utc)).total_seconds()
        if remaining <= 0:
            return DeliveryReport(
                reconciliation_id=uuid4().hex,
                send_state=SendState.NOT_SENT,
                outcome=JudgeOutcome(completed_at=datetime.now(timezone.utc), error="CANCELLED"),
            )
        report = await asyncio.wait_for(call.send(), timeout=remaining)
    except (asyncio.TimeoutError, TimeoutError):
        return _unknown_report("TIMEOUT")
    except Exception:
        return _unknown_report("UNAVAILABLE")
    outcome = report.outcome
    if (
        outcome is not None
        and outcome.finding is not None
        and datetime.now(timezone.utc) >= deadline
    ):
        return report.model_copy(
            update={
                "outcome": JudgeOutcome(
                    completed_at=max(outcome.completed_at, receipt.committed_at),
                    error="TIMEOUT",
                    provider_request_id=outcome.provider_request_id,
                )
            }
        )
    selection = call.plan.evidence_selection
    return report.validate_citations(
        frozenset(selection.evidence_ids) if selection is not None else call.evidence_ids
    )


def _unknown_report(error: Literal["UNAVAILABLE", "TIMEOUT"]) -> DeliveryReport:
    return DeliveryReport(
        reconciliation_id=uuid4().hex,
        send_state=SendState.UNKNOWN,
        outcome=JudgeOutcome(completed_at=datetime.now(timezone.utc), error=error),
    )

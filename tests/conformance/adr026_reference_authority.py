"""Application-owned budget authority used only for synthetic conformance."""

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, TypeVar
from uuid import uuid4

from core.judge_dispatch import AuthorityRefused, ReservationStatus
from storage.judge_dispatch import (
    AccountingWindow,
    Admission,
    AttemptBounds,
    AttemptPlan,
    AuthorityTerms,
    DeliveryReport,
    DispatchPermit,
    EvaluationCaps,
    SendState,
)


@dataclass(frozen=True)
class Limit:
    requests: int | None = None
    tokens: int | None = None
    cost: Decimal | None = None


@dataclass(frozen=True)
class WindowBudget:
    window: AccountingWindow
    limit: Limit


@dataclass(frozen=True)
class Policy:
    terms: AuthorityTerms
    windows: tuple[WindowBudget, ...]


@dataclass
class _Reservation:
    admission: Admission
    plan: AttemptPlan
    state: str = "RESERVED"
    permit: DispatchPermit | None = None
    report: DeliveryReport | None = None


_Result = TypeVar("_Result")


class ReferenceBudgetAuthority:
    def __init__(
        self,
        policies: Mapping[tuple[str, str], Policy],
        clock: Callable[[], datetime | Awaitable[datetime]] = lambda: datetime.now(timezone.utc),
    ) -> None:
        self.policies = dict(policies)
        self._clock = clock
        self._lock = asyncio.Lock()
        self._reservations: dict[str, _Reservation] = {}
        self._replays: dict[tuple[str, str, str], tuple[Any, Any]] = {}
        self._suspended: set[tuple[str, str, str, str]] = set()

    async def reserve(self, plan: AttemptPlan, caps: EvaluationCaps, *, key: str) -> Admission:
        identity = plan.identity
        principal = (identity.tenant_id, identity.application_id)
        async with self._lock:
            reading = self._clock()
            now = reading if isinstance(reading, datetime) else await reading
            return self._write(
                principal, key, ("RESERVE", plan, caps), lambda: self._reserve(plan, caps, now)
            )

    def _reserve(self, plan: AttemptPlan, caps: EvaluationCaps, now: datetime) -> Admission:
        identity = plan.identity
        principal = (identity.tenant_id, identity.application_id)
        policy = self.policies.get(principal)
        if (
            policy is None
            or policy.terms != plan.authority_terms
            or _config(plan) in self._suspended
        ):
            raise AuthorityRefused("AUTHORIZATION_DENIED")
        windows = tuple(
            budget
            for budget in policy.windows
            if budget.window.starts_at <= now < budget.window.ends_at
        )
        if len({x.window.requirement_id for x in windows}) != len(policy.terms.required_windows):
            raise AuthorityRefused("AUTHORIZATION_DENIED")
        for reservation in self._reservations.values():
            if reservation.plan.identity == identity:
                raise AuthorityRefused("AUTHORIZATION_DENIED")
        active = [r for r in self._reservations.values() if r.state != "RELEASED"]
        for budget in windows:
            window = budget.window
            counter = _sum_capacity(
                r
                for r in active
                if any(
                    (candidate.scope, candidate.subject_ref, candidate.window_ref)
                    == (window.scope, window.subject_ref, window.window_ref)
                    for candidate in r.admission.windows
                )
            )
            _check_limit(counter, budget.limit, plan.bounds)
        evaluation = _sum_capacity(r for r in active if r.plan.scope == plan.scope)
        _check_limit(
            evaluation,
            Limit(
                caps.max_judge_requests,
                caps.max_billable_tokens,
                caps.max_cost.amount if caps.max_cost else None,
            ),
            plan.bounds,
        )
        admission = Admission(
            identity=identity,
            reservation_id=uuid4().hex,
            approved_bounds=plan.bounds,
            admitted_at=now,
            expires_at=now + timedelta(seconds=30),
            policy_id=policy.terms.policy_id,
            policy_version=policy.terms.policy_version,
            subjects=policy.terms.subjects,
            windows=tuple(budget.window for budget in windows),
        )
        if not admission.matches(plan):
            raise AuthorityRefused("AUTHORIZATION_DENIED")
        self._reservations[admission.reservation_id] = _Reservation(admission, plan)
        return admission

    async def authorize(
        self, admission: Admission, *, key: str
    ) -> tuple[Admission, DispatchPermit]:
        async with self._lock:
            reading = self._clock()
            now = reading if isinstance(reading, datetime) else await reading
            return self._write(
                _principal(admission),
                key,
                ("AUTHORIZE_DISPATCH", admission),
                lambda: self._authorize(admission, now),
            )

    def _authorize(self, admission: Admission, now: datetime) -> tuple[Admission, DispatchPermit]:
        reserved = self._reservation(admission)
        policy = self.policies.get(_principal(admission))
        if (
            reserved.state != "RESERVED"
            or now >= admission.expires_at
            or policy is None
            or policy.terms != reserved.plan.authority_terms
            or _config(reserved.plan) in self._suspended
        ):
            raise AuthorityRefused("AUTHORIZATION_DENIED")
        reserved.permit = DispatchPermit(
            permit_id=uuid4().hex,
            reservation_id=admission.reservation_id,
            identity=admission.identity,
            issued_at=now,
            expires_at=min(now + timedelta(seconds=10), admission.expires_at),
        )
        reserved.state = "DISPATCH_AUTHORIZED"
        return admission, reserved.permit

    async def cancel(self, admission: Admission, *, key: str) -> ReservationStatus:
        async with self._lock:
            return self._write(
                _principal(admission), key, ("CANCEL", admission), lambda: self._cancel(admission)
            )

    def _cancel(self, admission: Admission) -> ReservationStatus:
        reserved = self._reservation(admission)
        if reserved.state not in ("RESERVED", "DISPATCH_AUTHORIZED") or reserved.report is not None:
            raise AuthorityRefused("AUTHORIZATION_DENIED")
        reserved.state = "RELEASED"
        return ReservationStatus(admission, "RELEASED")

    async def reconcile(
        self, admission: Admission, report: DeliveryReport, *, supersedes: str | None, key: str
    ) -> ReservationStatus:
        async with self._lock:
            return self._write(
                _principal(admission),
                key,
                ("RECONCILE", admission, report, supersedes),
                lambda: self._reconcile(admission, report, supersedes),
            )

    def _reconcile(
        self, admission: Admission, report: DeliveryReport, supersedes: str | None
    ) -> ReservationStatus:
        reserved = self._reservation(admission)
        if reserved.state in ("RESERVED", "SETTLED", "RELEASED"):
            raise AuthorityRefused("AUTHORIZATION_DENIED")
        previous = reserved.report
        if (previous is None and supersedes is not None) or (
            previous is not None
            and (supersedes != previous.reconciliation_id or not report.refines(previous))
        ):
            raise AuthorityRefused("AUTHORIZATION_DENIED")
        reserved.report = report
        if report.exceeds(admission.approved_bounds):
            self._suspended.add(_config(reserved.plan))
        if report.send_state == SendState.NOT_SENT:
            state = "RELEASED"
        elif report.send_state == SendState.UNKNOWN:
            state = "SEND_UNKNOWN"
        elif report.fully_measured:
            state = "SETTLED"
        else:
            state = "RECONCILIATION_PENDING"
        reserved.state = state
        return ReservationStatus(admission, state)

    def _reservation(self, admission: Admission) -> _Reservation:
        reserved = self._reservations.get(admission.reservation_id)
        if reserved is None or reserved.admission != admission:
            raise AuthorityRefused("AUTHORIZATION_DENIED")
        return reserved

    def _write(
        self, principal: tuple[str, str], key: str, inputs: Any, change: Callable[[], _Result]
    ) -> _Result:
        namespace = (*principal, key)
        if namespace in self._replays:
            recorded, outcome = self._replays[namespace]
            if recorded != inputs:
                raise AuthorityRefused("AUTHORIZATION_DENIED")
            if isinstance(outcome, AuthorityRefused):
                raise AuthorityRefused(outcome.reason)
            return outcome
        try:
            value = change()
        except AuthorityRefused as error:
            if error.reason != "BUDGET_AUTHORITY_UNAVAILABLE":
                self._replays[namespace] = (inputs, error)
            raise
        self._replays[namespace] = (inputs, value)
        return value


def _principal(admission: Admission) -> tuple[str, str]:
    return admission.identity.tenant_id, admission.identity.application_id


def _config(plan: AttemptPlan) -> tuple[str, str, str, str]:
    key = plan.identity
    return key.tenant_id, key.application_id, key.profile_id, key.configuration_version


def _sum_capacity(reservations: Any) -> tuple[int, int, Decimal]:
    requests = tokens = 0
    cost = Decimal(0)
    for reservation in reservations:
        requests += 1
        bounds = reservation.admission.approved_bounds
        report = reservation.report
        approved_cost = bounds.max_cost.amount if bounds.max_cost else Decimal(0)
        reserved_tokens = bounds.max_billable_tokens
        reserved_cost = approved_cost
        if report is not None:
            observed_cost = report.cost.amount if report.cost else Decimal(0)
            reserved_tokens = (
                report.observed_tokens
                if report.send_state == SendState.SENT and report.total_billable_tokens is not None
                else max(reserved_tokens, report.observed_tokens)
            )
            reserved_cost = (
                observed_cost
                if report.send_state == SendState.SENT and report.cost is not None
                else max(reserved_cost, observed_cost)
            )
        tokens += reserved_tokens
        cost += reserved_cost
    return requests, tokens, cost


def _check_limit(counter: tuple[int, int, Decimal], limit: Limit, bounds: AttemptBounds) -> None:
    requests, tokens, cost = counter
    if (
        (limit.requests is not None and requests + 1 > limit.requests)
        or (limit.tokens is not None and tokens + bounds.max_billable_tokens > limit.tokens)
        or (
            limit.cost is not None
            and (bounds.max_cost is None or cost + bounds.max_cost.amount > limit.cost)
        )
    ):
        raise AuthorityRefused("BUDGET_EXHAUSTED")

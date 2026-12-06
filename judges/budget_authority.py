"""Authenticated ADR-026 budget-authority protocol client."""

import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
from typing import Any, Literal, cast
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from pydantic import AwareDatetime, SecretStr, ValidationError, model_validator

from core.judge_dispatch import AuthorityRefused, ReservationStatus
from storage.judge_dispatch import (
    AccountingWindow,
    Admission,
    AttemptBounds,
    AttemptIdentity,
    AttemptPlan,
    BudgetSubject,
    DeliveryReport,
    DispatchPermit,
    EvaluationCaps,
    Identifier,
    LedgerRecord,
    SendState,
)

_Operation = Literal["RESERVE", "AUTHORIZE_DISPATCH", "CANCEL", "RECONCILE", "STATUS"]
_ReservationState = Literal[
    "RESERVED",
    "DISPATCH_AUTHORIZED",
    "SENT",
    "SEND_UNKNOWN",
    "RECONCILIATION_PENDING",
    "SETTLED",
    "RELEASED",
]


@dataclass(frozen=True)
class AuthorityRegistration:
    endpoint: str
    credential_ref: str

    def __post_init__(self) -> None:
        parsed = urlsplit(self.endpoint)
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError(
                "budget authority registration requires a signed HTTPS endpoint without credentials"
            )
        if not self.credential_ref:
            raise ValueError("budget authority registration requires a credential reference")


class _WireReservation(LedgerRecord):
    reservation_id: Identifier
    attempt: AttemptIdentity
    budget_subjects: tuple[BudgetSubject, ...]
    approved_bounds: AttemptBounds
    policy_id: Identifier
    policy_version: Identifier
    windows: tuple[AccountingWindow, ...]
    state: _ReservationState
    admitted_at: AwareDatetime
    admission_expires_at: AwareDatetime

    def snapshot(self) -> Admission:
        return Admission(
            reservation_id=self.reservation_id,
            identity=self.attempt,
            approved_bounds=self.approved_bounds,
            admitted_at=self.admitted_at,
            expires_at=self.admission_expires_at,
            policy_id=self.policy_id,
            policy_version=self.policy_version,
            subjects=self.budget_subjects,
            windows=self.windows,
        )


class _WirePermit(LedgerRecord):
    permit_id: Identifier
    reservation_id: Identifier
    attempt: AttemptIdentity
    max_dispatches: Literal[1]
    issued_at: AwareDatetime
    expires_at: AwareDatetime

    def permit(self) -> DispatchPermit:
        return DispatchPermit(
            permit_id=self.permit_id,
            reservation_id=self.reservation_id,
            identity=self.attempt,
            issued_at=self.issued_at,
            expires_at=self.expires_at,
        )


class _Denial(LedgerRecord):
    code: Literal[
        "BUDGET_EXHAUSTED",
        "CONFIGURATION_SUSPENDED",
        "POLICY_DENIED",
        "SCOPE_DENIED",
        "CAPABILITY_UNSUPPORTED",
        "RESERVATION_EXPIRED",
        "RESERVATION_MISMATCH",
        "CONFLICT",
        "AUTHORITY_UNAVAILABLE",
    ]
    retryable: bool
    exhaustion_scope: Literal["AGGREGATE", "EVALUATION"] | None = None
    retry_after_seconds: int | None = None

    @model_validator(mode="after")
    def check_exhaustion(self) -> "_Denial":
        if (self.code == "BUDGET_EXHAUSTED") != (self.exhaustion_scope is not None):
            raise ValueError("invalid exhaustion scope")
        if self.retry_after_seconds is not None and self.retry_after_seconds < 0:
            raise ValueError("retry interval cannot be negative")
        return self


class _WireReply(LedgerRecord):
    schema_version: Literal["0.1"]
    protocol_version: Literal["1.0"]
    request_id: Identifier
    operation: _Operation
    status: Literal["ADMITTED", "AUTHORIZED", "DENIED", "RECONCILED", "CANCELLED", "STATUS"]
    reservation: _WireReservation | None = None
    dispatch_permit: _WirePermit | None = None
    error: _Denial | None = None


_Transport = Callable[[AuthorityRegistration, SecretStr, bytes], Awaitable[bytes]]
_CredentialResolver = Callable[[str, str, str], Awaitable[SecretStr | None]]


class RegisteredBudgetAuthorityClient:
    def __init__(
        self,
        registrations: Mapping[tuple[str, str], AuthorityRegistration],
        resolve_credential: _CredentialResolver,
        *,
        exchange: _Transport | None = None,
    ) -> None:
        self._registrations = dict(registrations)
        self._resolve_credential = resolve_credential
        self._exchange = exchange or _exchange_https

    async def reserve(self, plan: AttemptPlan, caps: EvaluationCaps, *, key: str) -> Admission:
        terms = plan.authority_terms
        if terms is None:
            raise AuthorityRefused("AUTHORIZATION_DENIED")
        reply = await self._request(
            plan.identity,
            "RESERVE",
            key=key,
            fields={
                "budget_subjects": [subject.model_dump() for subject in terms.subjects],
                "required_windows": [window.model_dump() for window in terms.required_windows],
                "policy_id": terms.policy_id,
                "policy_version": terms.policy_version,
                "attempt_bounds": plan.bounds.model_dump(exclude_none=True),
                "evaluation_caps": caps.model_dump(exclude_none=True),
            },
        )
        reservation = _reservation(reply, "ADMITTED", ("RESERVED",))
        if not reservation.matches(plan):
            raise AuthorityRefused("BUDGET_AUTHORITY_UNAVAILABLE")
        return reservation

    async def authorize(
        self, admission: Admission, *, key: str
    ) -> tuple[Admission, DispatchPermit]:
        reply = await self._request(
            admission.identity,
            "AUTHORIZE_DISPATCH",
            key=key,
            fields={"reservation_id": admission.reservation_id},
        )
        echoed = _reservation(reply, "AUTHORIZED", ("DISPATCH_AUTHORIZED",))
        if echoed != admission or reply.dispatch_permit is None:
            raise AuthorityRefused("BUDGET_AUTHORITY_UNAVAILABLE")
        try:
            permit = reply.dispatch_permit.permit()
        except ValidationError as error:
            raise AuthorityRefused("BUDGET_AUTHORITY_UNAVAILABLE") from error
        if (
            permit.identity != admission.identity
            or permit.reservation_id != admission.reservation_id
            or permit.issued_at < admission.admitted_at
            or permit.expires_at > admission.expires_at
        ):
            raise AuthorityRefused("BUDGET_AUTHORITY_UNAVAILABLE")
        return echoed, permit

    async def cancel(self, admission: Admission, *, key: str) -> ReservationStatus:
        reply = await self._request(
            admission.identity,
            "CANCEL",
            key=key,
            fields={"reservation_id": admission.reservation_id, "cancel_reason": "KNOWN_NOT_SENT"},
        )
        echoed = _reservation(reply, "CANCELLED", ("RELEASED",))
        if echoed != admission:
            raise AuthorityRefused("BUDGET_AUTHORITY_UNAVAILABLE")
        return ReservationStatus(echoed, "RELEASED")

    async def reconcile(
        self, admission: Admission, report: DeliveryReport, *, supersedes: str | None, key: str
    ) -> ReservationStatus:
        fields: dict[str, Any] = {
            "reservation_id": admission.reservation_id,
            "reconciliation_id": report.reconciliation_id,
            "send_state": report.send_state.value,
        }
        if supersedes is not None:
            fields["supersedes_reconciliation_id"] = supersedes
        if report.send_state == SendState.NOT_SENT:
            fields["outcome"] = "NOT_RUN"
            states: tuple[_ReservationState, ...] = ("RELEASED",)
        elif report.send_state == SendState.UNKNOWN:
            fields["outcome"] = "UNKNOWN"
            if report.has_measurement:
                fields["actual_usage"] = _usage(report)
            states = ("SEND_UNKNOWN", "RECONCILIATION_PENDING")
        else:
            outcome = report.outcome
            fields["outcome"] = (
                "SUCCEEDED" if outcome is not None and outcome.finding is not None else "FAILED"
            )
            if outcome is not None and outcome.provider_request_id is not None:
                fields["provider_request_id"] = outcome.provider_request_id
            fields["actual_usage"] = _usage(report)
            states = ("SETTLED" if report.fully_measured else "RECONCILIATION_PENDING",)
        reply = await self._request(admission.identity, "RECONCILE", key=key, fields=fields)
        echoed = _reservation(reply, "RECONCILED", states)
        if echoed != admission or reply.reservation is None:
            raise AuthorityRefused("BUDGET_AUTHORITY_UNAVAILABLE")
        return ReservationStatus(echoed, reply.reservation.state)

    async def status(
        self, identity: AttemptIdentity, reservation_id: str | None = None
    ) -> ReservationStatus:
        fields = {"reservation_id": reservation_id} if reservation_id is not None else {}
        reply = await self._request(identity, "STATUS", key=None, fields=fields)
        if (
            reply.status != "STATUS"
            or reply.reservation is None
            or reply.dispatch_permit is not None
        ):
            raise AuthorityRefused("BUDGET_AUTHORITY_UNAVAILABLE")
        echoed = _reservation(reply, "STATUS", (reply.reservation.state,))
        if echoed.identity != identity or (
            reservation_id is not None and echoed.reservation_id != reservation_id
        ):
            raise AuthorityRefused("BUDGET_AUTHORITY_UNAVAILABLE")
        return ReservationStatus(echoed, reply.reservation.state)

    async def _request(
        self,
        identity: AttemptIdentity,
        operation: _Operation,
        *,
        key: str | None,
        fields: dict[str, Any],
    ) -> _WireReply:
        principal = (identity.tenant_id, identity.application_id)
        registration = self._registrations.get(principal)
        if registration is None:
            raise AuthorityRefused("BUDGET_AUTHORITY_UNAVAILABLE")
        request_id = sha256(f"{identity.model_dump_json()}:{key or operation}".encode()).hexdigest()
        body = {
            "schema_version": "0.1",
            "protocol_version": "1.0",
            "request_id": request_id,
            "operation": operation,
            "attempt": identity.model_dump(),
            **fields,
        }
        if key is not None:
            body["idempotency_key"] = key
        try:
            credential = await self._resolve_credential(*principal, registration.credential_ref)
            if credential is None or not credential.get_secret_value():
                raise AuthorityRefused("BUDGET_AUTHORITY_UNAVAILABLE")
            raw = await self._exchange(registration, credential, _encode(body).encode())
            reply = _WireReply.model_validate(json.loads(raw, parse_float=Decimal))
        except (
            TimeoutError,
            asyncio.TimeoutError,
            OSError,
            URLError,
            ValueError,
            ValidationError,
        ) as error:
            raise AuthorityRefused("BUDGET_AUTHORITY_UNAVAILABLE") from error
        if reply.request_id != request_id or reply.operation != operation:
            raise AuthorityRefused("BUDGET_AUTHORITY_UNAVAILABLE")
        if (
            reply.status == "DENIED"
            and reply.error is not None
            and reply.reservation is None
            and reply.dispatch_permit is None
        ):
            if reply.error.code == "AUTHORITY_UNAVAILABLE" or reply.error.retryable:
                raise AuthorityRefused("BUDGET_AUTHORITY_UNAVAILABLE")
            if reply.error.code == "BUDGET_EXHAUSTED":
                raise AuthorityRefused("BUDGET_EXHAUSTED")
            raise AuthorityRefused("AUTHORIZATION_DENIED")
        if reply.error is not None or reply.status == "DENIED":
            raise AuthorityRefused("BUDGET_AUTHORITY_UNAVAILABLE")
        return reply


def _reservation(
    reply: _WireReply, status: str, states: tuple[_ReservationState, ...]
) -> Admission:
    if (
        reply.status != status
        or reply.reservation is None
        or reply.reservation.state not in states
        or (status != "AUTHORIZED" and reply.dispatch_permit is not None)
    ):
        raise AuthorityRefused("BUDGET_AUTHORITY_UNAVAILABLE")
    try:
        return reply.reservation.snapshot()
    except ValidationError as error:
        raise AuthorityRefused("BUDGET_AUTHORITY_UNAVAILABLE") from error


def _usage(report: DeliveryReport) -> dict[str, Any]:
    measurements = report.model_dump(
        include={
            "input_tokens",
            "output_tokens",
            "reasoning_tokens",
            "cached_input_tokens",
            "total_billable_tokens",
        },
        exclude_none=True,
    )
    cost = report.cost
    return {
        "status": "MEASURED"
        if report.fully_measured
        else ("PARTIAL" if report.has_measurement else "UNAVAILABLE"),
        "cost": {"status": "MEASURED", **cost.model_dump()}
        if cost is not None
        else {"status": "UNAVAILABLE"},
        **measurements,
    }


def _encode(value: Any) -> str:
    """Render Decimal as an exact JSON number and reject non-finite floats."""
    if isinstance(value, Decimal):
        return format(value, "f")
    if isinstance(value, dict):
        return (
            "{"
            + ",".join(f"{json.dumps(key)}:{_encode(item)}" for key, item in value.items())
            + "}"
        )
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_encode(item) for item in value) + "]"
    return json.dumps(value, allow_nan=False)


async def _exchange_https(
    registration: AuthorityRegistration, token: SecretStr, body: bytes
) -> bytes:
    return await asyncio.wait_for(asyncio.to_thread(_post, registration, token, body), timeout=3)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(
        self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> None:
        return None


def _post(registration: AuthorityRegistration, token: SecretStr, body: bytes) -> bytes:
    opener = build_opener(ProxyHandler({}), _NoRedirect())
    request = Request(
        registration.endpoint,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Authorization": f"Bearer {token.get_secret_value()}",
        },
    )
    with opener.open(request, timeout=2) as response:
        maximum = 128 * 1024
        raw = cast(bytes, response.read(maximum + 1))
        if len(raw) > maximum or response.headers.get_content_type() != "application/json":
            raise ValueError("invalid budget authority response")
        return raw

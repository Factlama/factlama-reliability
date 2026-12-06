"""Shared runtime adapter for the three bounded text-judge wire formats."""

import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from typing import Any
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
from uuid import uuid4

from pydantic import SecretStr, ValidationError

from core.judge_dispatch import UnavailableReason
from core.selective_verification import JudgeInput, RenderedJudgeCall
from judges.metered_wire import (
    PermittedJudgeContent,
    ProviderRequest,
    ProviderUsage,
    normalize,
    render,
)
from schemas.judge_routing import JudgeInputEnvelopeExceeded, RegisteredJudgeProfile
from storage.judge_dispatch import (
    AttemptBounds,
    AttemptIdentity,
    Cost,
    DeliveryReport,
    EvaluationScope,
    JudgeOutcome,
    SendState,
)


@dataclass(frozen=True)
class BoundApproval:
    """An independently qualified bound bound to one exact rendered request."""

    attempt: AttemptIdentity
    rendered_digest: str
    bounds: AttemptBounds
    expires_at: datetime


@dataclass(frozen=True)
class ProviderHTTPReply:
    status: int
    payload: bytes


EgressPolicy = Callable[[JudgeInput], Awaitable[PermittedJudgeContent | None]]
BoundAuthority = Callable[[JudgeInput, ProviderRequest], Awaitable[BoundApproval | None]]
CredentialSource = Callable[[RegisteredJudgeProfile], Awaitable[SecretStr | None]]
ProfileEligibility = Callable[
    [EvaluationScope, RegisteredJudgeProfile], Awaitable[UnavailableReason | None]
]
# Registered rates return None when billing buckets cannot be priced unambiguously.
UsagePricing = Callable[[RegisteredJudgeProfile, ProviderUsage], Cost | None]
OneShotTransport = Callable[
    [RegisteredJudgeProfile, ProviderRequest, SecretStr], Awaitable[ProviderHTTPReply]
]


class MeteredTextJudge:
    def __init__(
        self,
        *,
        egress: EgressPolicy,
        hard_bounds: BoundAuthority,
        eligibility: ProfileEligibility,
        credential: CredentialSource,
        pricing: UsagePricing,
        transport: OneShotTransport | None = None,
    ) -> None:
        self._egress = egress
        self._hard_bounds = hard_bounds
        self._eligibility = eligibility
        self._credential = credential
        self._pricing = pricing
        self._transport = transport or _send_https

    async def check_eligible(
        self, scope: EvaluationScope, profile: RegisteredJudgeProfile
    ) -> UnavailableReason | None:
        if (profile.tenant_id, profile.project_id, profile.application_id) != (
            scope.tenant_id,
            scope.project_id,
            scope.application_id,
        ):
            return "AUTHORIZATION_DENIED"
        try:
            return await self._eligibility(scope, profile)
        except (asyncio.TimeoutError, OSError):
            return "PROVIDER_INELIGIBLE"

    async def prepare(self, task: JudgeInput) -> RenderedJudgeCall | None:
        try:
            permitted = await self._egress(task)
            permitted_ids = {item.evidence_id for item in task.evidence}
            if permitted is None or any(
                item.evidence_id not in permitted_ids for item in permitted.evidence
            ):
                return None
            request = render(task.profile, permitted)
            digest = sha256(request.body).hexdigest()
            approval = await self._hard_bounds(task, request)
            if (
                approval is None
                or approval.attempt != task.attempt
                or approval.rendered_digest != digest
                or approval.expires_at <= datetime.now(timezone.utc)
                or approval.bounds.max_output_tokens < task.profile.max_output_tokens
            ):
                return None
        except JudgeInputEnvelopeExceeded:
            raise
        except (asyncio.TimeoutError, OSError, ValueError):
            return None

        credential: SecretStr | None = None

        async def preflight() -> bool:
            nonlocal credential
            if approval.expires_at <= datetime.now(timezone.utc):
                return False
            try:
                credential = await self._credential(task.profile)
            except (asyncio.TimeoutError, OSError):
                return False
            return credential is not None and bool(credential.get_secret_value())

        async def send() -> DeliveryReport:
            if credential is None or approval.expires_at <= datetime.now(timezone.utc):
                return _failure(SendState.NOT_SENT, "CONFIGURATION")
            try:
                reply = await self._transport(task.profile, request, credential)
            except (TimeoutError, asyncio.TimeoutError):
                return _failure(SendState.UNKNOWN, "TIMEOUT")
            except OSError:
                return _failure(SendState.UNKNOWN, "UNAVAILABLE")
            return self._finish(task.profile, request, reply)

        return RenderedJudgeCall(
            approval.bounds,
            digest,
            send,
            preflight,
            request.evidence_ids,
            permitted.selection_version,
        )

    def _finish(
        self, profile: RegisteredJudgeProfile, request: ProviderRequest, reply: ProviderHTTPReply
    ) -> DeliveryReport:
        try:
            body = json.loads(reply.payload)
        except (ValueError, RecursionError):
            body = None
        decoded = normalize(profile, request, body)
        usage = decoded.usage
        try:
            cost = (
                self._pricing(profile, usage) if usage.total_billable_tokens is not None else None
            )
        except (ValueError, ArithmeticError):
            cost = None
        if reply.status == 429:
            error = "RATE_LIMIT"
        elif reply.status >= 500:
            error = "UNAVAILABLE"
        elif reply.status != 200 or decoded.finding is None:
            error = "INVALID_RESPONSE"
        else:
            error = None
        try:
            return DeliveryReport(
                reconciliation_id=uuid4().hex,
                send_state=SendState.SENT,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                reasoning_tokens=usage.reasoning_tokens,
                cached_input_tokens=usage.cached_input_tokens,
                total_billable_tokens=usage.total_billable_tokens,
                cost=cost,
                outcome=JudgeOutcome(
                    completed_at=datetime.now(timezone.utc),
                    provider_request_id=decoded.provider_request_id,
                    finding=decoded.finding if error is None else None,
                    error=error,
                ),
            )
        except ValidationError:
            # Preserve transport certainty. Invalid usage cannot free either dimension of the hold.
            return _failure(SendState.SENT, "INVALID_RESPONSE")


def _failure(state: SendState, error: str) -> DeliveryReport:
    return DeliveryReport.model_validate(
        {
            "reconciliation_id": uuid4().hex,
            "send_state": state,
            "outcome": {"completed_at": datetime.now(timezone.utc), "error": error},
        }
    )


async def _send_https(
    profile: RegisteredJudgeProfile, request: ProviderRequest, credential: SecretStr
) -> ProviderHTTPReply:
    return await asyncio.to_thread(_post, profile, request, credential)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(
        self, req: Request, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> None:
        return None


def _post(
    profile: RegisteredJudgeProfile, request: ProviderRequest, credential: SecretStr
) -> ProviderHTTPReply:
    secret = credential.get_secret_value()
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if profile.provider_id == "openai":
        headers["Authorization"] = f"Bearer {secret}"
    elif profile.provider_id == "anthropic":
        headers.update({"x-api-key": secret, "anthropic-version": "2023-06-01"})
    else:
        headers["x-goog-api-key"] = secret
    opener = build_opener(ProxyHandler({}), _NoRedirect())
    try:
        response = opener.open(
            Request(request.endpoint, data=request.body, method="POST", headers=headers),
            timeout=profile.deadline_ms / 1000,
        )
    except HTTPError as error:
        response = error
    with response:
        maximum = 256 * 1024
        payload = response.read(maximum + 1)
        if len(payload) > maximum or response.headers.get_content_type() != "application/json":
            payload = b""
        return ProviderHTTPReply(response.code, payload)

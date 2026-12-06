"""Exercise gate ordering and response normalization with a synthetic transport."""

import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from hashlib import sha256

import pytest
from pydantic import SecretStr

from core.selective_verification import JudgeInput
from judges.metered_adapter import BoundApproval, MeteredTextJudge, ProviderHTTPReply
from judges.metered_wire import PermittedEvidence, PermittedJudgeContent
from schemas.claims import Claim
from schemas.evidence import Evidence
from storage.judge_dispatch import AttemptBounds, AttemptIdentity, Cost, SendState
from tests.test_adr026_metered_wire import _CASES, _profile, _response


class _Ports:
    def __init__(self, *, allow: bool = True, enforce_digest: bool = True) -> None:
        self.calls: list[str] = []
        self.allow = allow
        self.enforce_digest = enforce_digest

    async def egress(self, task):
        self.calls.append("egress")
        if not self.allow:
            return None
        return PermittedJudgeContent(
            "Approved claim", (PermittedEvidence("allowed", "Approved evidence"),)
        )

    async def hard_bounds(self, task, rendered):
        self.calls.append("bounds")
        return BoundApproval(
            task.attempt,
            sha256(rendered.body).hexdigest() if self.enforce_digest else "a" * 64,
            AttemptBounds(
                max_input_tokens=100,
                max_output_tokens=task.profile.max_output_tokens,
                max_billable_tokens=100 + task.profile.max_output_tokens,
            ),
            datetime.now(timezone.utc) + timedelta(seconds=30),
        )

    async def eligible(self, scope, profile):
        return None

    async def credential(self, profile):
        self.calls.append("credential")
        return SecretStr("synthetic-provider-token")

    def pricing(self, profile, usage):
        assert usage.total_billable_tokens == 30
        return Cost(amount=Decimal("0.000003"), currency="USD", pricing_version="synthetic-v1")

    async def transport(self, profile, request, credential):
        self.calls.append("http")
        assert credential.get_secret_value() == "synthetic-provider-token"
        assert b"redact" not in request.body
        assert b"synthetic-provider-token" not in request.body
        finding = {
            "verdict": "SUPPORTED",
            "evidence_ids": ["evidence_1"],
            "rationale_code": "DIRECT_SUPPORT",
        }
        return ProviderHTTPReply(200, json.dumps(_response(profile.provider_id, finding)).encode())

    def adapter(self):
        return MeteredTextJudge(
            egress=self.egress,
            hard_bounds=self.hard_bounds,
            eligibility=self.eligible,
            credential=self.credential,
            pricing=self.pricing,
            transport=self.transport,
        )


def _task(case):
    profile = _profile(case)
    return JudgeInput(
        request_id="request",
        claim=Claim(claim_id="claim", text="redact this input"),
        question="redact this question",
        evidence=(
            Evidence(evidence_id="allowed", content="redact this evidence"),
            Evidence(evidence_id="private", content="redact this evidence too"),
        ),
        profile=profile,
        attempt=AttemptIdentity(
            tenant_id=profile.tenant_id,
            application_id=profile.application_id,
            evaluation_id="eval",
            claim_id="claim",
            attempt_id="attempt",
            profile_id=profile.profile_id,
            configuration_version=profile.configuration_version,
        ),
    )


@pytest.mark.parametrize("case", _CASES)
async def test_prepare_before_credential_and_send_with_proven_egress(case) -> None:
    ports = _Ports()
    prepared = await ports.adapter().prepare(_task(case))
    assert prepared is not None and prepared.preflight is not None
    assert prepared.evidence_ids == ("allowed",)
    assert ports.calls == ["egress", "bounds"]
    early = await prepared.send()
    assert early.send_state == SendState.NOT_SENT and ports.calls == ["egress", "bounds"]
    assert await prepared.preflight()
    report = await prepared.send()
    assert report.send_state == SendState.SENT and report.observed_tokens == 30
    assert report.outcome is not None and report.outcome.finding is not None
    assert report.outcome.finding.evidence_ids == ("allowed",)
    assert ports.calls == ["egress", "bounds", "credential", "http"]


@pytest.mark.parametrize(
    ("allow", "digest", "expected"),
    [(False, True, ["egress"]), (True, False, ["egress", "bounds"])],
)
async def test_rejected_policy_or_bound_cannot_resolve_credentials(allow, digest, expected) -> None:
    ports = _Ports(allow=allow, enforce_digest=digest)
    assert await ports.adapter().prepare(_task(_CASES[0])) is None
    assert ports.calls == expected


@pytest.mark.parametrize(
    ("write", "expected"), [(None, None), ((20, 0), "0.0129"), ((0, 20), "0.0209")]
)
async def test_anthropic_billing_buckets_reach_the_registered_exact_pricing_port(
    write, expected
) -> None:
    class AnthropicPorts(_Ports):
        async def transport(self, profile, request, credential):
            finding = {
                "verdict": "SUPPORTED",
                "evidence_ids": ["evidence_1"],
                "rationale_code": "DIRECT_SUPPORT",
            }
            reply = _response(profile.provider_id, finding)
            reply["usage"].update(
                input_tokens=0,
                cache_creation_input_tokens=20,
                cache_read_input_tokens=4,
                output_tokens=5,
            )
            if write is not None:
                reply["usage"]["cache_creation"] = {
                    "ephemeral_5m_input_tokens": write[0],
                    "ephemeral_1h_input_tokens": write[1],
                }
            return ProviderHTTPReply(200, json.dumps(reply).encode())

        def pricing(self, profile, usage):
            assert usage.uncached_input_tokens == 0
            assert usage.cache_creation_input_tokens == 20
            assert usage.cached_input_tokens == 4
            if usage.ephemeral_5m_input_tokens is None or usage.ephemeral_1h_input_tokens is None:
                return None
            assert (
                usage.ephemeral_5m_input_tokens + usage.ephemeral_1h_input_tokens
                == usage.cache_creation_input_tokens
            )
            amount = (
                usage.ephemeral_5m_input_tokens * Decimal("0.0006")
                + usage.ephemeral_1h_input_tokens * Decimal("0.0010")
                + 4 * Decimal("0.0001")
                + 5 * Decimal("0.0001")
            )
            return Cost(amount=amount, currency="USD", pricing_version="synthetic-bucket-v1")

    prepared = await AnthropicPorts().adapter().prepare(_task(_CASES[1]))
    assert prepared and prepared.preflight and await prepared.preflight()
    report = await prepared.send()
    assert report.send_state == SendState.SENT and report.total_billable_tokens == 29
    assert (report.cost.amount if report.cost else None) == (
        Decimal(expected) if expected is not None else None
    )

"""Test-only composition for the disposable ADR-026 multi-process drill."""

import asyncio
import json
import os
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

from pydantic import SecretStr
from sqlalchemy.ext.asyncio import AsyncEngine

from api.app import app
from core.judge_routing import ApplicationJudgePolicy, JudgeRegistration
from core.selective_verification import EvaluationExecution, JudgeInput, SelectiveVerifier
from judges.composition import (
    DeploymentPorts,
    ProfileReleaseApproval,
    RegisteredApplication,
    build_metered_verifier,
    profile_digest,
)
from judges.metered_adapter import BoundApproval, ProviderHTTPReply
from judges.metered_wire import (
    PermittedEvidence,
    PermittedJudgeContent,
    ProviderRequest,
    ProviderUsage,
)
from schemas.judge_routing import OpenAIJudgeOptions, OpenAIJudgeProfile, RegisteredJudgeProfile
from storage.judge_dispatch import (
    AttemptBounds,
    Cost,
    EvaluationCaps,
    EvaluationGrant,
    EvaluationScope,
)
from storage.postgres.judge_dispatch import PostgresJudgeDispatchLedger
from worker.bootstrap import run

_MODEL_ID = "offline-fixture-1970-01-01"
_COST = Cost(amount=Decimal("0.0001"), currency="USD", pricing_version="offline-v1")


async def _grant(
    row: RegisteredApplication,
    scope: EvaluationScope,
    request_digest: str,
    execution: EvaluationExecution,
) -> EvaluationGrant:
    now = datetime.now(timezone.utc)
    expiry = now + timedelta(seconds=120)
    if execution.deadline is not None:
        expiry = min(expiry, execution.deadline)
    return EvaluationGrant(
        scope=scope,
        job_id=execution.job_id,
        request_digest=request_digest,
        capability="PER_EVALUATION_ONLY",
        authorization_id="disposable-grant",
        policy_id=row.policy_id,
        policy_version=row.policy_version,
        starts_at=now,
        expires_at=expiry,
        caps=row.caps,
    )


async def _authority_credential(tenant: str, application: str, alias: str) -> SecretStr | None:
    return None


async def _egress(task: JudgeInput) -> PermittedJudgeContent | None:
    if not task.claim.text.startswith("Paris is the capital of France"):
        return None
    return PermittedJudgeContent(
        task.claim.text,
        tuple(
            PermittedEvidence(item.evidence_id, "Paris is the capital of France.")
            for item in task.evidence
        ),
    )


async def _bounds(task: JudgeInput, request: ProviderRequest) -> BoundApproval:
    return BoundApproval(
        task.attempt,
        sha256(request.body).hexdigest(),
        AttemptBounds(max_input_tokens=48, max_output_tokens=16, max_billable_tokens=64),
        datetime.now(timezone.utc) + timedelta(seconds=20),
    )


async def _eligible(scope: EvaluationScope, profile: RegisteredJudgeProfile) -> None:
    return None


async def _credential(profile: RegisteredJudgeProfile) -> SecretStr:
    return SecretStr("synthetic-only-key")


def _pricing(profile: RegisteredJudgeProfile, usage: ProviderUsage) -> Cost:
    return _COST


async def _provider(
    profile: RegisteredJudgeProfile, request: ProviderRequest, credential: SecretStr
) -> ProviderHTTPReply:
    assert credential.get_secret_value() == "synthetic-only-key"
    assert b"context-" not in request.body
    with Path(os.environ["FACTLAMA_ADR026_TEST_SENDS"]).open("a") as counts:
        counts.write("send\n")
    finding = {
        "verdict": "SUPPORTED",
        "evidence_ids": ["evidence_1"],
        "rationale_code": "DIRECT_SUPPORT",
    }
    return ProviderHTTPReply(
        200,
        json.dumps(
            {
                "status": "completed",
                "model": _MODEL_ID,
                "id": "synthetic-provider-result",
                "usage": {"input_tokens": 20, "output_tokens": 10, "total_tokens": 30},
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": json.dumps(finding)}],
                    }
                ],
            }
        ).encode(),
    )


def build_verifier(engine: AsyncEngine) -> SelectiveVerifier:
    profile = OpenAIJudgeProfile(
        tenant_id="tenant-a",
        project_id="proj-a",
        application_id="app-a",
        profile_id="offline-profile",
        configuration_version="v1",
        credential_ref="offline-key",
        provider_id="openai",
        endpoint_profile="OPENAI_RESPONSES",
        model_id=_MODEL_ID,
        prompt_version="prompt-v1",
        verdict_schema_version="v1",
        qualification_status="QUALIFIED",
        max_output_tokens=16,
        deadline_ms=5000,
        options=OpenAIJudgeOptions(response_mode="JSON_SCHEMA"),
    )
    deployed = RegisteredApplication(
        tenant_id="tenant-a",
        project_id="proj-a",
        application_id="app-a",
        routing=ApplicationJudgePolicy(enabled=True, escalation=True, allow_force=True),
        policy_id="offline-policy",
        policy_version="v1",
        capability="PER_EVALUATION_ONLY",
        max_grant_seconds=125,
        caps=EvaluationCaps(max_judge_requests=1, max_billable_tokens=100),
    )
    return build_metered_verifier(
        PostgresJudgeDispatchLedger(engine),
        profiles=[JudgeRegistration(profile)],
        applications=[deployed],
        authorities={},
        approvals=[
            ProfileReleaseApproval(
                profile_digest=profile_digest(profile),
                evidence_digest=sha256(b"disposable-test-approval").hexdigest(),
                expires_at=datetime.now(timezone.utc) + timedelta(minutes=5),
            )
        ],
        ports=DeploymentPorts(
            egress=_egress,
            hard_bounds=_bounds,
            eligibility=_eligible,
            provider_credentials=_credential,
            usage_pricing=_pricing,
            authority_credentials=_authority_credential,
            issue_evaluation_grant=_grant,
            provider_transport=_provider,
        ),
    )


app.state.selective_verifier_factory = build_verifier

if __name__ == "__main__":
    asyncio.run(run(selective_factory=build_verifier))

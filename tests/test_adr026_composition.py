"""Check release prerequisites and trusted scoped grant validation without I/O."""

from datetime import datetime, timedelta, timezone
from typing import cast

import pytest

from core.judge_dispatch import DispatchLedger
from core.judge_routing import ApplicationJudgePolicy, JudgeRegistration
from core.selective_verification import EvaluationExecution
from judges.composition import (
    DeploymentPorts,
    ProfileReleaseApproval,
    RegisteredApplication,
    RegisteredApplications,
    build_metered_verifier,
    profile_digest,
)
from storage.judge_dispatch import EvaluationCaps, EvaluationGrant, EvaluationScope
from tests.test_adr026_metered_wire import _CASES, _profile


async def _unused(*args, **kwargs):
    raise AssertionError("release validation must not invoke runtime services")


def _pricing(*args):
    raise AssertionError("release validation must not invoke runtime services")


def _release(profile, *, expires_at=None):
    return ProfileReleaseApproval(
        profile_digest=profile_digest(profile),
        evidence_digest="0" * 64,
        expires_at=expires_at or datetime.now(timezone.utc) + timedelta(minutes=5),
    )


def _application() -> RegisteredApplication:
    return RegisteredApplication(
        tenant_id="tenant-x",
        project_id="project-x",
        application_id="application-x",
        routing=ApplicationJudgePolicy(enabled=True, allow_force=True),
        policy_id="policy",
        policy_version="v1",
        capability="PER_EVALUATION_ONLY",
        max_grant_seconds=60,
        caps=EvaluationCaps(max_judge_requests=1, max_billable_tokens=150),
    )


def _ports(*, grant_issuer=None):
    return DeploymentPorts(
        egress=_unused,
        hard_bounds=_unused,
        eligibility=_unused,
        provider_credentials=_unused,
        usage_pricing=_pricing,
        authority_credentials=_unused,
        issue_evaluation_grant=grant_issuer,
    )


@pytest.mark.parametrize("proof", ["none", "expired", "another-profile"])
def test_metered_startup_requires_current_evidence_for_exact_profile(proof) -> None:
    profile = _profile(_CASES[0])
    if proof == "none":
        approvals = []
    elif proof == "expired":
        approvals = [
            _release(profile, expires_at=datetime.now(timezone.utc) - timedelta(seconds=1))
        ]
    else:
        approvals = [_release(_profile(_CASES[1]))]
    with pytest.raises(ValueError, match="current approval"):
        build_metered_verifier(
            cast(DispatchLedger, object()),
            profiles=[JudgeRegistration(profile)],
            applications=[],
            approvals=approvals,
            authorities={},
            ports=_ports(),
        )


def test_metered_startup_rejects_missing_app_authorizer_and_invalid_explicit_default(
    monkeypatch,
) -> None:
    profile = _profile(_CASES[0])
    arguments = {
        "profiles": [JudgeRegistration(profile)],
        "applications": [_application()],
        "approvals": [_release(profile)],
        "authorities": {},
    }
    with pytest.raises(ValueError, match="authenticated grant issuer"):
        build_metered_verifier(cast(DispatchLedger, object()), **arguments, ports=_ports())
    monkeypatch.setenv("FACTLAMA_RELIABILITY_DEFAULT_JUDGE_PROFILE", "")
    with pytest.raises(ValueError, match="complete registered profile reference"):
        build_metered_verifier(
            cast(DispatchLedger, object()), **arguments, ports=_ports(grant_issuer=_unused)
        )


@pytest.mark.parametrize(
    "corruption", [None, "widened", "wrong-policy", "wrong-request", "wrong-job"]
)
async def test_grant_cannot_change_scope_policy_request_or_registered_cap(corruption) -> None:
    app = _application()
    scope = EvaluationScope(
        tenant_id=app.tenant_id,
        project_id=app.project_id,
        application_id=app.application_id,
        evaluation_id="eval-id",
    )
    issued = []

    async def issuer(row, requested_scope, request_digest, execution):
        issued.append(requested_scope)
        now = datetime.now(timezone.utc)
        grant = EvaluationGrant(
            scope=requested_scope,
            job_id=execution.job_id,
            request_digest=request_digest,
            capability=row.capability,
            authorization_id="application-grant",
            policy_id=row.policy_id,
            policy_version=row.policy_version,
            starts_at=now - timedelta(seconds=1),
            expires_at=now + timedelta(seconds=30),
            caps=row.caps,
        )
        changes = {
            "wrong-policy": {"policy_version": "bad-version"},
            "widened": {"caps": EvaluationCaps(max_judge_requests=2, max_billable_tokens=150)},
            "wrong-request": {"request_digest": "a" * 64},
            "wrong-job": {"job_id": "another-job"},
        }
        return grant.model_copy(update=changes.get(corruption, {}))

    configuration = RegisteredApplications([app], issuer)
    context = await configuration.resolve(scope, "b" * 64, EvaluationExecution(), issue_grant=False)
    assert context.policy.allow_force and context.grant is None and not issued
    foreign = await configuration.resolve(
        scope.model_copy(update={"tenant_id": "foreign"}),
        "b" * 64,
        EvaluationExecution(),
        issue_grant=True,
    )
    assert not foreign.policy.enabled and not issued
    context = await configuration.resolve(scope, "b" * 64, EvaluationExecution(), issue_grant=True)
    assert (context.grant is not None) == (corruption is None)
    assert issued == [scope]

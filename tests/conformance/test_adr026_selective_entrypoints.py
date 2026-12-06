"""Synthetic ADR-026 qualification evidence through actual API and durable worker routes."""

import json
from datetime import datetime, timedelta, timezone
from hashlib import sha256

import httpx
import pytest
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncEngine

from api.app import app, authenticate, get_storage_backend
from core.judge_dispatch import JudgeDispatchCoordinator
from core.judge_routing import ApplicationJudgePolicy, JudgeRegistration, JudgeRouter
from core.selective_verification import (
    ApplicationDispatchContext,
    EvaluationExecution,
    JudgeInput,
    RenderedJudgeCall,
    SelectiveVerifier,
)
from core.verifier import Verifier
from schemas.claims import Claim
from schemas.evidence import Evidence
from schemas.judge_routing import JudgeProfileRequest, OpenAIJudgeOptions, OpenAIJudgeProfile
from schemas.verification import VerificationRequest
from storage.judge_dispatch import EvaluationCaps, EvaluationGrant, EvaluationScope
from storage.postgres.backend import PostgresStorageBackend
from storage.postgres.judge_dispatch import PostgresJudgeDispatchLedger
from storage.postgres.registry import PostgresRevocationRegistry
from storage.postgres.tables import jobs
from tests.conformance.conftest import default_deadline, make_tenant
from tests.conformance.test_adr026_dispatch_coordinator import _successful_report
from tests.conformance.test_adr026_dispatch_ledger import _bounds
from tests.conformance.test_worker_runner import _default_test_policy, _fast_settings
from tests.test_wire_output_schema import _assert_valid, _verification_result_validator
from worker.runner import process_claimed_job


class _TrustedConfiguration:
    def __init__(self, request_cap: int, *, force: bool = True) -> None:
        self.request_cap = request_cap
        self.allow_force = force
        self.calls = 0
        self.started = datetime.now(timezone.utc) - timedelta(seconds=1)

    async def resolve(
        self,
        scope: EvaluationScope,
        request_digest: str,
        execution: EvaluationExecution,
        *,
        issue_grant: bool,
    ) -> ApplicationDispatchContext:
        self.calls += 1
        return ApplicationDispatchContext(
            policy=ApplicationJudgePolicy(
                enabled=True, escalation=True, allow_force=self.allow_force
            ),
            grant=EvaluationGrant(
                scope=scope,
                request_digest=request_digest,
                job_id=execution.job_id,
                capability="PER_EVALUATION_ONLY",
                authorization_id="trusted-grant",
                policy_id="test-policy",
                policy_version="v1",
                starts_at=self.started,
                expires_at=self.started + timedelta(minutes=2),
                caps=EvaluationCaps(max_judge_requests=self.request_cap, max_billable_tokens=500),
            )
            if issue_grant
            else None,
        )


class _SyntheticJudge:
    def __init__(self) -> None:
        self.sent: list[tuple[str, str]] = []
        self.prepared: list[JudgeInput] = []

    async def check_eligible(self, scope, profile):
        return None

    async def prepare(self, task: JudgeInput) -> RenderedJudgeCall:
        self.prepared.append(task)

        async def send():
            self.sent.append((task.claim.claim_id, task.profile.profile_id))
            return _successful_report()

        return RenderedJudgeCall(_bounds(), sha256(task.claim.text.encode()).hexdigest(), send)


def _profile(key: str, *, qualified: bool = True) -> OpenAIJudgeProfile:
    return OpenAIJudgeProfile(
        tenant_id="tenant-a",
        project_id="proj-a",
        application_id="app-a",
        profile_id=key,
        configuration_version="v1",
        credential_ref=f"credential-{key}",
        provider_id="openai",
        endpoint_profile="OPENAI_RESPONSES",
        model_id="example-only-1970-01-01",
        prompt_version="prompt-v1",
        verdict_schema_version="v1",
        qualification_status="QUALIFIED" if qualified else "PROVISIONAL",
        max_output_tokens=10,
        deadline_ms=10000,
        options=OpenAIJudgeOptions(response_mode="JSON_SCHEMA"),
    )


def _reference(profile: OpenAIJudgeProfile) -> JudgeProfileRequest:
    return JudgeProfileRequest(
        profile_id=profile.profile_id,
        configuration_version=profile.configuration_version,
        credential_ref=profile.credential_ref,
    )


def _service(
    engine: AsyncEngine, configuration: _TrustedConfiguration, judge: _SyntheticJudge
) -> SelectiveVerifier:
    default = _profile("default")
    application = _profile("application", qualified=False)
    return SelectiveVerifier(
        JudgeRouter(
            [JudgeRegistration(default), JudgeRegistration(application)],
            enabled=True,
            default_profile=_reference(default),
        ),
        configuration=configuration,
        coordinator=JudgeDispatchCoordinator(PostgresJudgeDispatchLedger(engine), None),
        adapter=judge,
    )


def _request(*, force: bool = True) -> VerificationRequest:
    return VerificationRequest(
        request_id="request-a",
        project_id="proj-a",
        application_id="app-a",
        answer="Synthetic answer for two supplied factual claims.",
        claims=[
            Claim(claim_id="first", text="Paris is the capital of France."),
            Claim(claim_id="second", text="Paris is the capital of France."),
        ],
        evidence=[Evidence(evidence_id="evidence-1", content="Paris is the capital of France.")],
        application_context_version="context-v7",
        force_judge_call=force,
        judge_profile=_reference(_profile("application", qualified=False)),
        policy=_default_test_policy(),
    )


@pytest.fixture
def configured_api(monkeypatch, backend):
    monkeypatch.setitem(app.dependency_overrides, authenticate, lambda: make_tenant())
    monkeypatch.setitem(app.dependency_overrides, get_storage_backend, lambda: backend)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://fixture")


async def test_sync_forced_mixed_budget_result_uses_explicit_profile_and_keeps_baselines(
    engine: AsyncEngine,
    configured_api: httpx.AsyncClient,
    monkeypatch,
) -> None:
    judge = _SyntheticJudge()
    monkeypatch.setattr(
        app.state,
        "selective_verifier",
        _service(engine, _TrustedConfiguration(1), judge),
        raising=False,
    )
    async with configured_api as client:
        response = await client.post(
            "/v0.1/verifications", json=_request().model_dump(mode="json", exclude_none=True)
        )
    assert response.status_code == 200, response.text
    result = response.json()
    _assert_valid(_verification_result_validator(), result)
    assert judge.sent == [("first", "application")]
    assert result["status"] == "ABSTAINED" and result["abstention_reason"] == "BUDGET_EXHAUSTED"
    provenance = result["provenance"]
    assert provenance["application_context_version"] == "context-v7"
    assert provenance["judge_coverage"] == "INCOMPLETE"
    assert provenance["attempts"][0]["qualification_status"] == "PROVISIONAL"
    assert [item["assessment"]["judge"]["status"] for item in result["claims"]] == [
        "JUDGED",
        "UNAVAILABLE",
    ]
    assert [item["assessment"]["deterministic"]["verdict"] for item in result["claims"]] == [
        "SUPPORTED",
        "SUPPORTED",
    ]
    assert all(score["status"] != "MEASURED" for score in result["scores"].values())


async def test_durable_job_uses_same_selective_path_preserves_context_and_default_profile(
    engine: AsyncEngine,
    backend: PostgresStorageBackend,
    registry: PostgresRevocationRegistry,
    configured_api: httpx.AsyncClient,
) -> None:
    judge = _SyntheticJudge()
    selective = _service(engine, _TrustedConfiguration(1), judge)
    payload = _request().model_dump(mode="json", exclude_none=True, exclude={"judge_profile"})
    async with configured_api as client:
        response = await client.post(
            "/v0.1/verification-jobs", json=payload, headers={"Idempotency-Key": "test-job"}
        )
        assert response.status_code == 202, response.text
        claimed = await backend.claim_due_job("worker-adr026", timedelta(minutes=1))
        assert claimed is not None
        await process_claimed_job(
            claimed, backend, Verifier(), _fast_settings(), registry, selective=selective
        )
        job = await backend.get_job_status(make_tenant(), claimed.job_id)
        assert job is not None and job.evaluation_id is not None
        result = await backend.get_result(make_tenant(), job.evaluation_id)
    assert result is not None and result.provenance.application_context_version == "context-v7"
    assert result.provenance.judge_coverage == "INCOMPLETE"
    _assert_valid(
        _verification_result_validator(), result.model_dump(mode="json", exclude_none=True)
    )
    assert judge.sent == [("first", "default")]


async def test_disable_and_escalation_on_supported_baseline_both_skip_provider_work(
    engine: AsyncEngine,
    configured_api: httpx.AsyncClient,
    monkeypatch,
) -> None:
    judge = _SyntheticJudge()
    configuration = _TrustedConfiguration(1)
    monkeypatch.setattr(
        app.state, "selective_verifier", _service(engine, configuration, judge), raising=False
    )
    async with configured_api as client:
        disabled = _request().model_dump(mode="json", exclude_none=True)
        disabled["disable_judge_call"] = True
        response = await client.post("/v0.1/verifications", json=disabled)
        assert response.status_code == 200, response.text
        assert response.json()["provenance"]["judge_routing"]["reason"] == "REQUEST_DISABLED"
        assert configuration.calls == 0
        response = await client.post(
            "/v0.1/verifications",
            json=_request(force=False).model_dump(mode="json", exclude_none=True),
        )
        assert response.status_code == 200, response.text
        assert response.json()["provenance"]["judge_routing"]["mode"] == "ESCALATE_ON_FINDING"
        assert response.json()["provenance"]["judge_coverage"] == "NOT_REQUIRED"
    assert not judge.prepared and not judge.sent


async def test_same_sync_correlation_id_gets_fresh_evaluations_and_context_revisions(
    configured_api: httpx.AsyncClient,
) -> None:
    payload = _request().model_dump(mode="json", exclude_none=True)
    payload["disable_judge_call"] = True
    async with configured_api as client:
        first = await client.post("/v0.1/verifications", json=payload)
        assert first.status_code == 200
        payload["application_context_version"] = "context-v8"
        second = await client.post("/v0.1/verifications", json=payload)
        assert second.status_code == 200
    assert first.json()["request_id"] == second.json()["request_id"]
    assert first.json()["evaluation_id"] != second.json()["evaluation_id"]
    assert first.json()["provenance"]["application_context_version"] == "context-v7"
    assert second.json()["provenance"]["application_context_version"] == "context-v8"


async def test_reclaimed_job_keeps_pinned_profile_and_grant_after_configuration_changes(
    engine: AsyncEngine,
    backend: PostgresStorageBackend,
) -> None:
    tenant = make_tenant()
    request = _request().model_copy(update={"judge_profile": None})
    job = await backend.submit_or_get_job(
        tenant, "verification-jobs", "pinned", "digest", request, default_deadline()
    )
    first = await backend.claim_due_job("first", timedelta(minutes=1))
    assert first is not None
    judge = _SyntheticJudge()
    initial = await _service(engine, _TrustedConfiguration(1), judge).verify(
        request,
        tenant,
        execution=EvaluationExecution(
            job_id=first.job_id, fencing_token=first.fencing_token, deadline=first.deadline
        ),
    )
    assert judge.sent == [("first", "default")]
    async with engine.begin() as conn:
        await conn.execute(
            update(jobs)
            .where(jobs.c.job_id == job.job_id)
            .values(lease_expires_at=datetime.now(timezone.utc) - timedelta(seconds=1))
        )
    next_owner = await backend.claim_due_job("next", timedelta(minutes=1))
    assert next_owner is not None and next_owner.fencing_token > first.fencing_token
    new_default = _profile("new-default")
    restarted = SelectiveVerifier(
        JudgeRouter(
            [JudgeRegistration(_profile("default")), JudgeRegistration(new_default)],
            enabled=True,
            default_profile=_reference(new_default),
        ),
        configuration=_TrustedConfiguration(2),
        coordinator=JudgeDispatchCoordinator(PostgresJudgeDispatchLedger(engine), None),
        adapter=judge,
    )
    resumed = await restarted.verify(
        request,
        tenant,
        execution=EvaluationExecution(
            job_id=job.job_id, fencing_token=next_owner.fencing_token, deadline=next_owner.deadline
        ),
    )
    assert initial.evaluation_id == resumed.evaluation_id
    assert initial.provenance.judge_routing == resumed.provenance.judge_routing
    assert [attempt.attempt_id for attempt in initial.provenance.attempts] == [
        attempt.attempt_id for attempt in resumed.provenance.attempts
    ]
    assert resumed.claims[0].assessment and resumed.claims[0].assessment.judge.status == "JUDGED"
    assert (
        resumed.claims[1].assessment
        and resumed.claims[1].assessment.judge.reason == "BUDGET_EXHAUSTED"
    )
    assert judge.sent == [("first", "default")]


class _RevocableJudge(_SyntheticJudge):
    async def check_eligible(self, scope, profile):
        return "REVOKED" if self.sent else None


async def test_revoked_pinned_revision_preserves_prior_judgment_and_blocks_new_work(
    engine: AsyncEngine,
    backend: PostgresStorageBackend,
) -> None:
    tenant = make_tenant()
    request = _request().model_copy(update={"judge_profile": None})
    await backend.submit_or_get_job(
        tenant, "verification-jobs", "removed", "digest", request, default_deadline()
    )
    claimed = await backend.claim_due_job("worker", timedelta(minutes=1))
    assert claimed is not None
    execution = EvaluationExecution(
        job_id=claimed.job_id, fencing_token=claimed.fencing_token, deadline=claimed.deadline
    )
    first_judge = _RevocableJudge()
    original = await _service(engine, _TrustedConfiguration(2), first_judge).verify(
        request, tenant, execution=execution
    )
    assert first_judge.sent == [("first", "default")]
    new_default = _profile("new-default")
    new_judge = _SyntheticJudge()
    restarted = SelectiveVerifier(
        JudgeRouter(
            [JudgeRegistration(new_default)], enabled=True, default_profile=_reference(new_default)
        ),
        configuration=_TrustedConfiguration(2),
        coordinator=JudgeDispatchCoordinator(PostgresJudgeDispatchLedger(engine), None),
        adapter=new_judge,
    )
    resumed = await restarted.verify(request, tenant, execution=execution)
    assert resumed.provenance.judge_routing == original.provenance.judge_routing
    assert resumed.provenance.attempts == original.provenance.attempts
    assert resumed.claims[0].assessment and resumed.claims[0].assessment.judge.status == "JUDGED"
    assert (
        resumed.claims[1].assessment and resumed.claims[1].assessment.judge.status == "UNAVAILABLE"
    )
    assert not new_judge.prepared and not new_judge.sent


@pytest.mark.parametrize("overflow", ["count", "content", "question", "claim"])
async def test_oversized_envelope_preserves_deterministic_findings_without_funding_or_sending(
    engine: AsyncEngine, overflow: str
) -> None:
    from schemas.verification import VerificationMode

    request = _request().model_copy(update={"mode": VerificationMode.DEEP})
    updates = {
        "count": {
            "evidence": [
                Evidence(evidence_id=f"e-{i}", content="Paris is the capital of France.")
                for i in range(17)
            ]
        },
        "content": {"evidence": [Evidence(evidence_id="very-long", content="word " * 3300)]},
        "question": {"question": "q" * 4097},
        "claim": {"claims": [Claim(claim_id="long-claim", text="word " * 1700)]},
    }
    judge = _SyntheticJudge()
    result = await _service(engine, _TrustedConfiguration(1), judge).verify(
        request.model_copy(update=updates[overflow]), make_tenant()
    )
    assert result.provenance.judge_coverage == "INCOMPLETE"
    assert result.claims and all(
        item.assessment and item.assessment.judge.reason == "INPUT_ENVELOPE_EXCEEDED"
        for item in result.claims
    )
    assert not judge.prepared and not judge.sent and not result.provenance.attempts
    assert result.provenance.budget_capability is None
    _assert_valid(
        _verification_result_validator(), result.model_dump(mode="json", exclude_none=True)
    )


async def test_worker_resume_projects_the_exact_prior_egress_selection(
    engine: AsyncEngine, backend: PostgresStorageBackend
) -> None:
    from dataclasses import replace

    class OrderedJudge(_SyntheticJudge):
        selection = ("evidence-3", "evidence-1")

        async def prepare(self, task):
            rendered = await super().prepare(task)
            return replace(
                rendered, evidence_ids=self.selection, selection_version="egress-policy-v2"
            )

    original = _request()
    request = original.model_copy(
        update={
            "claims": original.claims[:1],
            "evidence": [
                Evidence(evidence_id=f"evidence-{i}", content="Paris is the capital of France.")
                for i in (1, 2, 3)
            ],
        }
    )
    tenant = make_tenant()
    await backend.submit_or_get_job(
        tenant, "verification-jobs", "selection", "digest", request, default_deadline()
    )
    claimed = await backend.claim_due_job("worker-selection", timedelta(minutes=1))
    assert claimed
    execution = EvaluationExecution(
        job_id=claimed.job_id, fencing_token=claimed.fencing_token, deadline=claimed.deadline
    )
    active = OrderedJudge()
    config = _TrustedConfiguration(1)
    first = await _service(engine, config, active).verify(request, tenant, execution=execution)
    attempt = first.provenance.attempts[0]
    assert attempt.evidence_selection is not None
    assert attempt.evidence_selection.evidence_ids == ("evidence-3", "evidence-1")
    assert attempt.evidence_selection.version == "egress-policy-v2"
    stored = await PostgresJudgeDispatchLedger(engine).get(
        EvaluationScope(
            tenant_id=tenant.tenant_id,
            project_id=request.project_id,
            application_id=request.application_id,
            evaluation_id=first.evaluation_id,
        ),
        attempt.attempt_id,
    )
    assert stored and stored.plan.evidence_selection == attempt.evidence_selection
    assert "Paris" not in stored.plan.model_dump_json()
    fresh = OrderedJudge()
    fresh.selection = ("evidence-2",)
    resumed = await _service(engine, config, fresh).verify(request, tenant, execution=execution)
    assert resumed.provenance.attempts == first.provenance.attempts
    assert not fresh.prepared and not fresh.sent
    _assert_valid(
        _verification_result_validator(), resumed.model_dump(mode="json", exclude_none=True)
    )


async def test_deterministic_worker_job_commits_while_recovery_is_parked(
    backend: PostgresStorageBackend,
    registry: PostgresRevocationRegistry,
) -> None:
    import asyncio

    from worker.runner import run_poll_loop

    active, stopped, stop = asyncio.Event(), asyncio.Event(), asyncio.Event()

    class ParkedRecovery(SelectiveVerifier):
        async def recover_dispatches(self, *, after):
            active.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

    tenant = make_tenant()
    request = _request().model_copy(update={"disable_judge_call": True})
    job = await backend.submit_or_get_job(
        tenant, "verification-jobs", "independent-recovery", "digest", request, default_deadline()
    )
    running = asyncio.create_task(
        run_poll_loop(
            backend,
            Verifier(),
            _fast_settings(),
            stop,
            registry,
            selective=ParkedRecovery(JudgeRouter(())),
        )
    )

    async def completed():
        while True:
            status = await backend.get_job_status(tenant, job.job_id)
            if status is not None and status.evaluation_id is not None:
                return
            await asyncio.sleep(0.01)

    try:
        await asyncio.wait_for(active.wait(), timeout=2)
        await asyncio.wait_for(completed(), timeout=2)
        assert not stopped.is_set()
    finally:
        stop.set()
        await asyncio.wait_for(running, timeout=2)
    assert stopped.is_set()


async def test_membership_terms_are_scoped_by_authenticated_principal_and_pinned_on_resume(
    engine: AsyncEngine, backend: PostgresStorageBackend
) -> None:
    from dataclasses import replace

    from api.auth import TenantCredentialStore
    from judges.composition import RegisteredApplication, RegisteredApplications
    from storage.errors import JobConflict
    from storage.judge_dispatch import (
        AuthorityTerms,
        BudgetSubject,
        EvaluationCaps,
        WindowRequirement,
    )

    registration = RegisteredApplication(
        tenant_id="tenant-a",
        project_id="proj-a",
        application_id="app-a",
        routing=ApplicationJudgePolicy(enabled=True, escalation=True, allow_force=True),
        policy_id="member-policy",
        policy_version="v1",
        capability="AGGREGATE_AUTHORITY",
        max_grant_seconds=60,
        caps=EvaluationCaps(max_judge_requests=2, max_billable_tokens=200),
        resolve_principal_terms=True,
    )
    request = _request()
    identities = {
        "credential-a": ("USER", "member-a"),
        "credential-b": ("USER", "member-b"),
        "credential-work": ("SERVICE", "background-work"),
    }
    credential_store = TenantCredentialStore.from_json(
        json.dumps(
            {
                secret: {
                    "tenant_id": "tenant-a",
                    "project_id": "proj-a",
                    "application_id": "app-a",
                    "execution_storage_grant": "DURABLE_ENCRYPTED",
                    "judge_budget_principal": {"kind": kind, "principal_ref": ref},
                }
                for secret, (kind, ref) in identities.items()
            }
        )
    )
    seen = []

    async def membership(row, scope, principal):
        assert scope.tenant_id == row.tenant_id and scope.application_id == row.application_id
        seen.append((principal.kind, principal.principal_ref))
        subjects = [BudgetSubject(scope="APPLICATION", subject_ref="app-a")]
        if principal.kind == "USER":
            subjects.extend(
                (
                    BudgetSubject(scope="USER", subject_ref=principal.principal_ref),
                    BudgetSubject(
                        scope="ORGANIZATION", subject_ref=f"org-{principal.principal_ref}"
                    ),
                )
            )
        else:
            subjects.append(BudgetSubject(scope="ORGANIZATION", subject_ref="service-org"))
        return AuthorityTerms(
            policy_id=row.policy_id,
            policy_version=row.policy_version,
            subjects=tuple(subjects),
            required_windows=tuple(
                WindowRequirement(
                    scope=item.scope,
                    subject_ref=item.subject_ref,
                    requirement_id=f"{item.scope}-daily",
                    window_kind="CALENDAR_DAY",
                )
                for item in subjects
            ),
        )

    config = RegisteredApplications([registration], None, membership)
    ledger = PostgresJudgeDispatchLedger(engine)
    profile = _profile("application", qualified=False)
    router = JudgeRouter([JudgeRegistration(profile)], enabled=True)
    service = SelectiveVerifier(
        router,
        configuration=config,
        coordinator=JudgeDispatchCoordinator(ledger, None),
        adapter=_SyntheticJudge(),
    )
    for api_key in identities:
        tenant = credential_store.authenticate(api_key)
        assert tenant is not None
        await backend.submit_or_get_job(
            tenant,
            "verification-jobs",
            f"job-{api_key}",
            "same-canonical-digest",
            request,
            default_deadline(),
        )
    other = credential_store.authenticate("credential-b")
    assert other is not None
    with pytest.raises(JobConflict):
        await backend.submit_or_get_job(
            other,
            "verification-jobs",
            "job-credential-a",
            "same-canonical-digest",
            request,
            default_deadline(),
        )
    executed = []
    for _ in identities:
        claimed = await backend.claim_due_job("first-owner", timedelta(minutes=1))
        assert claimed and claimed.tenant.judge_budget_principal is not None
        execution = EvaluationExecution(
            job_id=claimed.job_id, fencing_token=claimed.fencing_token, deadline=claimed.deadline
        )
        result = await service.verify(claimed.request, claimed.tenant, execution=execution)
        scope = EvaluationScope(
            tenant_id=result.tenant_id,
            project_id=result.project_id,
            application_id=result.application_id,
            evaluation_id=result.evaluation_id,
        )
        grant = await ledger.get_grant(scope)
        pinned = await ledger.get_pinned(scope, grant.request_digest)
        assert pinned and pinned.authority_terms
        executed.append((claimed, scope, pinned))
    assert set(seen) == set(identities.values()) and len(seen) == 3
    actors = {
        claimed.tenant.judge_budget_principal.principal_ref: {
            item.subject_ref for item in pinned.authority_terms.subjects
        }
        for claimed, _, pinned in executed
    }
    assert actors == {
        "member-a": {"app-a", "member-a", "org-member-a"},
        "member-b": {"app-a", "member-b", "org-member-b"},
        "background-work": {"app-a", "service-org"},
    }
    original, scope, pinned = executed[0]
    async with engine.begin() as conn:
        await conn.execute(
            update(jobs)
            .where(jobs.c.job_id == original.job_id)
            .values(lease_expires_at=datetime.now(timezone.utc) - timedelta(seconds=1))
        )
    resumed = await backend.claim_due_job("replacement-owner", timedelta(minutes=1))
    assert (
        resumed
        and resumed.job_id == original.job_id
        and resumed.fencing_token > original.fencing_token
    )
    assert resumed.tenant.judge_budget_principal == original.tenant.judge_budget_principal
    await service.verify(
        resumed.request,
        resumed.tenant,
        execution=EvaluationExecution(
            job_id=resumed.job_id,
            fencing_token=resumed.fencing_token,
            deadline=resumed.deadline,
        ),
    )
    assert len(seen) == 3
    assert await ledger.get_pinned(scope, pinned.request_digest) == pinned

    app_only = AuthorityTerms(
        policy_id="member-policy",
        policy_version="v1",
        subjects=(BudgetSubject(scope="APPLICATION", subject_ref="app-a"),),
        required_windows=(
            WindowRequirement(
                scope="APPLICATION",
                subject_ref="app-a",
                requirement_id="app-daily",
                window_kind="CALENDAR_DAY",
            ),
        ),
    )
    nonmember = RegisteredApplications(
        [replace(registration, authority_terms=app_only, resolve_principal_terms=False)], None
    )
    standalone = await nonmember.resolve(
        scope, pinned.request_digest, EvaluationExecution(), issue_grant=True
    )
    assert standalone.grant and standalone.authority_terms == app_only


async def test_legacy_encrypted_job_with_noncanonical_ids_terminalizes_without_stalling_queue(
    backend: PostgresStorageBackend,
) -> None:
    tenant = make_tenant()
    valid = _request()
    legacy = valid.model_copy(
        update={"evidence": [Evidence(evidence_id="", content="Old fixture evidence")]}
    )
    bad = await backend.submit_or_get_job(
        tenant, "verification-jobs", "legacy-id", "legacy-hash", legacy, default_deadline()
    )
    healthy = await backend.submit_or_get_job(
        tenant, "verification-jobs", "canonical-id", "canonical-hash", valid, default_deadline()
    )
    assert await backend.claim_due_job("worker", timedelta(minutes=1)) is None
    rejected = await backend.get_job_status(tenant, bad.job_id)
    assert rejected is not None and rejected.state.value == "FAILED"
    claimed = await backend.claim_due_job("worker", timedelta(minutes=1))
    assert claimed is not None and claimed.job_id == healthy.job_id

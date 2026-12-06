"""ADR-014/G5 revocation must gate the selective worker path too.

Review finding (2026-12-04): `worker.runner.process_claimed_job` returned
early for the selective path *before* the pre-dispatch revocation gate,
and `_commit` skipped its recheck whenever `provenance.judge_routing` was
set -- so a request carrying `disable_judge_call` made zero registry calls
and committed a normal PASS against a revoked baseline evaluator.

Follow-up review (2026-12-05): a registry whose answer never changes
cannot reach the commit-time half on its own. `_FlippingRegistry` below
answers `False` before dispatch and `True` at commit -- the mid-flight
revocation -- and the committed result is checked against the canonical
semantic validator, which rejected that shape until
`contracts/validate.py` accepted a withdrawn aggregate.

Scope of what these tests exercise: an in-memory job backend and registry
double, and the real `local_selective_verifier()` with its real
`Verifier`. They prove which identity each gate asks about, what gets
committed, and that the committed document is contract-valid. Real lease
fencing, atomicity and the PostgreSQL commit path stay covered by
`tests/conformance/test_worker_runner.py`.
"""

import importlib.util
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType

import pytest

from core import provider_identity
from core.selective_verification import local_selective_verifier
from core.verifier import Verifier
from schemas.policy import ExecutionStorageMode
from schemas.tenancy import TenantContext
from schemas.verification import (
    AbstentionReason,
    OverallVerdict,
    ResultStatus,
    VerificationRequest,
    VerificationResult,
)
from storage.models import ClaimedJob, OutboxEvent
from worker.runner import process_claimed_job
from worker.settings import WorkerSettings


class _Registry:
    """Revokes exactly the identities it was seeded with, and records every
    identity it was asked about."""

    def __init__(self, *revoked: tuple[str, str, str]) -> None:
        self._revoked = set(revoked)
        self.asked: list[tuple[str, str, str]] = []

    async def is_revoked(
        self, provider_id: str, pinned_model_id: str, configuration_version: str
    ) -> bool:
        identity = (provider_id, pinned_model_id, configuration_version)
        self.asked.append(identity)
        return identity in self._revoked

    async def revoke(
        self, provider_id: str, pinned_model_id: str, configuration_version: str
    ) -> None:
        self._revoked.add((provider_id, pinned_model_id, configuration_version))


class _FlippingRegistry(_Registry):
    """Not revoked when dispatch is decided, revoked by the time the result
    is committed -- the race `_commit`'s recheck exists for, and the one a
    constant answer cannot produce."""

    async def is_revoked(
        self, provider_id: str, pinned_model_id: str, configuration_version: str
    ) -> bool:
        first = not self.asked
        self.asked.append((provider_id, pinned_model_id, configuration_version))
        return not first


def _canonical_validator() -> ModuleType | None:
    """The architecture repo's own `contracts/validate.py` -- the authority
    on the semantic rules no JSON Schema expresses. Resolved the same way
    `tests/test_wire_output_schema.py` resolves `contracts/v0.1`."""
    env = os.environ.get("FACTLAMA_CONTRACTS_DIR")
    contracts = (
        Path(env).parent
        if env
        else Path(__file__).resolve().parents[2] / "factlama-architecture" / "contracts"
    )
    script = contracts / "validate.py"
    if not script.is_file():
        return None
    spec = importlib.util.spec_from_file_location("canonical_contract_validate", script)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(contracts))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(contracts))
    return module


class _Backend:
    def __init__(self) -> None:
        self.committed: OutboxEvent | None = None
        self.committed_result: VerificationResult | None = None
        self.terminal: tuple[str, str] | None = None

    async def is_cancellation_requested(self, job_id: str) -> bool:
        return False

    async def commit_evaluation_and_outbox(
        self, job_id, fencing_token, result, event, *, governed_request_json=None
    ) -> None:
        self.committed = event
        self.committed_result = result

    async def fail_job_terminal(
        self, job_id, fencing_token, code, detail, *, governed_request_json=None
    ) -> None:
        self.terminal = (code, detail)


def _claimed(**request_fields: object) -> ClaimedJob:
    request = VerificationRequest(
        request_id="req-adr026-revocation",
        project_id="proj-a",
        application_id="app-a",
        answer="Paris is the capital of France.",
        evidence=[{"evidence_id": "e1", "content": "Paris is the capital of France."}],
        **request_fields,
    )
    now = datetime.now(timezone.utc)
    return ClaimedJob(
        job_id="job-adr026-revocation",
        request=request,
        fencing_token=1,
        attempt_count=1,
        tenant=TenantContext(
            tenant_id="tenant-a",
            project_id="proj-a",
            application_id="app-a",
            execution_storage_grant=ExecutionStorageMode.NO_PERSISTENCE,
        ),
        deadline=now + timedelta(seconds=30),
        input_expires_at=now + timedelta(seconds=30),
        lease_expires_at=now + timedelta(seconds=30),
    )


def _settings() -> WorkerSettings:
    """Built without reading the environment -- this module's backend is a
    double, so there is no database URL to supply."""
    settings = WorkerSettings.__new__(WorkerSettings)
    settings.database_url = "unused-in-this-test"
    settings.worker_id = "worker-test"
    settings.lease_duration_seconds = 60.0
    settings.poll_interval_seconds = 0.01
    settings.max_attempts = 1
    settings.backoff_base_seconds = 0.01
    settings.backoff_max_seconds = 0.02
    settings.backoff_jitter_fraction = 0.0
    settings.outbox_batch_size = 20
    settings.outbox_lease_seconds = 60.0
    settings.outbox_poll_interval_seconds = 0.01
    return settings


def _baseline_identity() -> tuple[str, str, str]:
    return provider_identity.registry_identity(
        local_selective_verifier().deterministic.model_provider
    )


@pytest.mark.asyncio
async def test_revoked_baseline_abstains_the_selective_path_instead_of_committing_a_verdict() -> (
    None
):
    backend = _Backend()
    registry = _Registry(_baseline_identity())

    await process_claimed_job(
        _claimed(disable_judge_call=True),
        backend,
        Verifier(),
        _settings(),
        registry,
    )

    # The refusal itself, not merely the absence of a PASS: a revoked
    # baseline must surface as the REVOKED abstention ADR-014 requires.
    assert backend.committed_result is not None
    assert backend.committed_result.status is ResultStatus.ABSTAINED
    assert backend.committed_result.verdict is OverallVerdict.ABSTAIN
    assert backend.committed_result.abstention_reason is AbstentionReason.REVOKED
    # Both halves of the G5 gate ran, and both asked about the provider
    # this path actually evaluates with.
    assert registry.asked == [_baseline_identity(), _baseline_identity()]


@pytest.mark.asyncio
async def test_selective_path_still_commits_when_the_baseline_is_not_revoked() -> None:
    backend = _Backend()
    registry = _Registry()

    await process_claimed_job(
        _claimed(disable_judge_call=True),
        backend,
        Verifier(),
        _settings(),
        registry,
    )

    assert backend.committed_result is not None
    assert backend.committed_result.status is ResultStatus.COMPLETED
    assert backend.committed_result.abstention_reason is None
    assert backend.committed is not None
    assert backend.committed.judge_summary is not None
    assert registry.asked == [_baseline_identity(), _baseline_identity()]


@pytest.mark.asyncio
async def test_an_unrelated_revoked_identity_does_not_block_the_selective_path() -> None:
    backend = _Backend()
    registry = _Registry(("some-other-provider", "some-model", "v9"))

    await process_claimed_job(
        _claimed(force_judge_call=True),
        backend,
        Verifier(),
        _settings(),
        registry,
    )

    assert backend.committed_result is not None
    assert backend.committed_result.status is ResultStatus.COMPLETED


@pytest.mark.asyncio
async def test_a_mid_flight_revocation_withdraws_the_verdict_and_keeps_the_staged_history() -> None:
    """Not revoked before dispatch, revoked at commit: the evaluation really
    ran, so its stages stay exactly as they happened and only the aggregate
    is withdrawn."""
    backend = _Backend()
    registry = _FlippingRegistry()

    await process_claimed_job(
        _claimed(disable_judge_call=True),
        backend,
        Verifier(),
        _settings(),
        registry,
    )

    # Both gates ran, and the second one is what changed the outcome.
    assert registry.asked == [_baseline_identity(), _baseline_identity()]
    committed = backend.committed_result
    assert committed is not None
    assert committed.status is ResultStatus.ABSTAINED
    assert committed.verdict is OverallVerdict.ABSTAIN
    assert committed.abstention_reason is AbstentionReason.REVOKED
    # The staged history the withdrawal is about must survive it intact.
    assert committed.provenance.judge_routing is not None
    assert committed.provenance.judge_coverage == "NOT_REQUIRED"
    assert [claim.assessment is not None for claim in committed.claims] == [True]
    # Nothing still invites a caller to trust the withdrawn verdict.
    assert all(score.status.value != "MEASURED" for score in committed.scores.values())
    # The committed document is what Observability and every consumer see,
    # so it must satisfy the canonical contract -- structural schema and
    # the semantic rules together, exactly as `contracts/validate.py`
    # checks its own fixtures. This is the shape that validator rejected
    # until it accepted a withdrawn aggregate.
    canonical = _canonical_validator()
    if canonical is None:
        pytest.skip("contracts/validate.py not found next to this checkout")
    document = committed.model_dump(mode="json", exclude_none=True)
    validator = canonical._validator_for("verification_result", canonical._load_registry())
    assert [error.message for error in validator.iter_errors(document)] == []
    assert canonical._semantic_errors_verification_result(document) == []
    assert validator.is_valid(document)

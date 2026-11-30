"""ADR-024 Phase 3: end-to-end proof that a real `Verifier.verify()` call's
output, run through `core.interaction_capture.build_interaction_snapshots`,
round-trips through the real, encrypted `PostgresStorageBackend` --
distinct from `tests/conformance/test_worker_runner.py`'s own coverage of
the same wiring via the async `process_claimed_job` path (this exercises
the synchronous `verify()`/`finalize()` code path directly, which never
goes through `dispatch_claims`'s bounded-retry loop or `worker.runner`'s
own `_commit`).
"""

from core.interaction_capture import build_interaction_snapshots
from core.verifier import Verifier
from judges.port import CancellationToken, JudgeProvider, JudgeRequest, JudgeResult
from schemas.claims import Claim, ClaimVerdict, RationaleCode
from schemas.evidence import Evidence
from schemas.policy import CaptureMode
from schemas.verification import VerificationRequest
from storage.postgres.backend import PostgresStorageBackend
from tests.conformance.conftest import make_tenant


class _SupportedProvider(JudgeProvider):
    def __init__(self, evidence_id: str) -> None:
        self._evidence_id = evidence_id

    @property
    def name(self) -> str:
        return "integration-test-provider"

    def evaluate(
        self, request: JudgeRequest, deadline: float, cancellation: CancellationToken
    ) -> JudgeResult:
        return JudgeResult(
            verdict=ClaimVerdict.SUPPORTED,
            evidence_ids=[self._evidence_id],
            rationale_code=RationaleCode.DIRECT_SUPPORT,
        )


async def test_sync_verify_output_round_trips_through_real_interaction_store(
    backend: PostgresStorageBackend,
) -> None:
    tenant = make_tenant(interaction_store_capture_grant=CaptureMode.FULL)
    request = VerificationRequest(
        request_id="req-capture-integration-1",
        project_id=tenant.project_id,
        application_id=tenant.application_id,
        answer="placeholder -- explicit claims are used unchanged",
        claims=[Claim(claim_id="c1", text="Acme was founded in 2018.")],
        evidence=[Evidence(evidence_id="doc-1", content="Acme was founded in 2018.")],
    )
    result = Verifier(model_provider=_SupportedProvider("doc-1")).verify(
        request, tenant_id=tenant.tenant_id
    )

    snapshots = build_interaction_snapshots(request, result)
    assert len(snapshots) == 1
    claim_id, snapshot = snapshots[0]

    await backend.write_interaction_snapshot(
        tenant,
        evaluation_id=result.evaluation_id,
        claim_id=claim_id,
        project_id=request.project_id,
        application_id=request.application_id,
        snapshot=snapshot,
        requested_capture_mode=CaptureMode.FULL,
    )

    read_back = await backend.read_interaction_snapshot(
        tenant, evaluation_id=result.evaluation_id, claim_id=claim_id
    )
    assert read_back is not None
    assert read_back.claim_text == "Acme was founded in 2018."
    assert read_back.final_verdict == ClaimVerdict.SUPPORTED
    assert read_back.final_evidence_ids == ["doc-1"]
    assert read_back.attempts[0].evidence_sent[0].evidence.content == "Acme was founded in 2018."
    assert read_back.attempts[0].evidence_cited_ids == ["doc-1"]

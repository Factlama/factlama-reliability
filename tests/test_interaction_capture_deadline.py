"""ADR-024 Phase 3 followup review (additional code-inspection finding): a
stalled InteractionStore write must not hold the caller indefinitely --
`storage.interaction_capture.capture_interactions` must bound every write
with a real deadline, not merely catch exceptions from writes that
eventually fail.
"""

import asyncio

import storage.interaction_capture as interaction_capture_module
from core.verifier import Verifier
from judges.port import JudgeResult
from schemas.claims import ClaimVerdict, RationaleCode
from schemas.evidence import Evidence
from schemas.policy import CaptureMode, InteractionStorePolicy, Policy
from storage.interaction_capture import capture_interactions
from tests.conformance.conftest import make_tenant
from tests.test_interaction_capture import _request, _ScriptedProvider


class _StallingBackend:
    async def write_interaction_snapshot(self, *args: object, **kwargs: object) -> None:
        await asyncio.sleep(3600)


async def test_a_stalled_write_is_abandoned_within_the_capture_deadline(monkeypatch) -> None:
    monkeypatch.setattr(interaction_capture_module, "_CAPTURE_WRITE_TIMEOUT_SECONDS", 0.05)

    tenant = make_tenant()
    request = _request(
        claims=[{"claim_id": "c1", "text": "A claim."}],
        evidence=[Evidence(evidence_id="doc-1", content="Evidence.")],
        policy=Policy(
            id="capture", interaction_store=InteractionStorePolicy(mode=CaptureMode.FULL)
        ),
    )
    provider = _ScriptedProvider(
        {
            "c1": JudgeResult(
                verdict=ClaimVerdict.UNSUPPORTED, rationale_code=RationaleCode.NO_SUPPORT
            )
        }
    )
    result = Verifier(model_provider=provider).verify(request, tenant_id=tenant.tenant_id)

    await asyncio.wait_for(
        capture_interactions(_StallingBackend(), tenant, request, result), timeout=2.0
    )

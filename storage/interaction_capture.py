"""ADR-024 Phase 3: shared best-effort InteractionStore capture, called by
both the sync API route (`api/app.py`) and the async worker (`worker/runner.py`)
after their respective evaluation has already been computed/committed.

Lives here (not `core`) so neither `api` nor `worker` has to import the
other to share this logic -- both are declared peer top-level orchestration
layers (`pyproject.toml`'s import-linter contracts) and neither may import
the other. `storage` already depends on `core` throughout
(`storage.postgres.backend`), so a thin orchestration module here that
calls `core.interaction_capture.build_interaction_snapshots` and then
`StorageBackend.write_interaction_snapshot` is consistent with that existing
layering, while keeping `core` itself storage-free.
"""

import asyncio
import logging

from core.interaction_capture import build_interaction_snapshots
from core.interaction_storage import InteractionStorageConfigurationError
from schemas.claims import ClaimVerification
from schemas.policy import CaptureMode, Policy, resolve_effective_interaction_capture_mode
from schemas.tenancy import TenantContext
from schemas.verification import VerificationRequest, VerificationResult
from storage.backend import StorageBackend
from storage.errors import (
    InteractionCaptureNotAuthorized,
    InteractionSnapshotConflict,
    InteractionSnapshotCorrupted,
)

logger = logging.getLogger(__name__)

# ADR-024 Phase 3 followup review (additional code-inspection finding): a
# stalled storage write must not hold the synchronous response, or the
# worker, indefinitely -- catching exceptions alone only handles a write
# that eventually fails, not one that never returns at all. Bounds every
# individual write, not the whole capture pass, so one claim's slow/stuck
# write cannot also starve every other claim's otherwise-healthy write of
# a chance to run.
_CAPTURE_WRITE_TIMEOUT_SECONDS = 10.0


async def capture_interactions(
    backend: StorageBackend,
    tenant: TenantContext,
    request: VerificationRequest,
    result: VerificationResult,
    *,
    attempt_claim_verifications: list[list[ClaimVerification]] | None = None,
) -> None:
    """Best-effort InteractionStore capture for every claim in `result`.
    Callers must call this only after their own evaluation is already
    durably committed (or, for the synchronous API, already fully computed
    and about to be returned) -- nothing in this function may change a
    verdict, and no failure here may ever propagate to the caller.

    Resolves the effective capture mode (the request's own
    `policy.interaction_store.mode`, intersected against the tenant's
    trusted `interaction_store_capture_grant`) once; skips building or
    writing anything at all when that resolves to `NONE`/`METADATA_ONLY`
    -- the ordinary case for a tenant that has not opted in, so no wasted
    work and no misleading warning log for an expected no-op.

    `attempt_claim_verifications` is passed straight through to
    `core.interaction_capture.build_interaction_snapshots` -- see that
    function's own docstring (ADR-024 Phase 3 followup review finding 3):
    the async worker's bounded-retry reconciliation discards a failed
    attempt's `ContributingJudgment` once a later attempt succeeds, so the
    pre-merge, per-round judgments must be supplied here to preserve it in
    the captured snapshot. Omitted (the default) for the synchronous API,
    which never retries.

    Every per-claim write is wrapped in its own try/except and its own
    bounded deadline (`_CAPTURE_WRITE_TIMEOUT_SECONDS`): one claim's
    conflict/authorization/configuration/corruption/timeout failure must
    never abort the rest. No log line here ever includes an exception's
    own text or a content value -- only a bounded, fixed description and
    the exception's type name (ADR-024 Phase 3 followup review finding 1:
    a `ValidationError`'s own string form embeds the rejected raw input,
    so logging it directly -- `logger.exception`/`exc_info=True`/`str(exc)`
    -- would leak content this function may have no authority to persist
    in the first place, e.g. under `REDACTED`).
    """
    requested = (request.policy or Policy(id="default")).interaction_store.mode
    effective = resolve_effective_interaction_capture_mode(
        requested=requested, tenant_grant=tenant.interaction_store_capture_grant
    )
    if effective in (CaptureMode.NONE, CaptureMode.METADATA_ONLY):
        return
    try:
        snapshots = build_interaction_snapshots(
            request, result, attempt_claim_verifications=attempt_claim_verifications
        )
    except Exception as exc:
        logger.error(
            "Evaluation %s: failed to build InteractionStore snapshots (%s); no content captured",
            result.evaluation_id,
            type(exc).__name__,
        )
        return
    for claim_id, snapshot in snapshots:
        try:
            await asyncio.wait_for(
                backend.write_interaction_snapshot(
                    tenant,
                    evaluation_id=result.evaluation_id,
                    claim_id=claim_id,
                    project_id=request.project_id,
                    application_id=request.application_id,
                    snapshot=snapshot,
                    requested_capture_mode=requested,
                ),
                timeout=_CAPTURE_WRITE_TIMEOUT_SECONDS,
            )
        except (
            InteractionCaptureNotAuthorized,
            InteractionSnapshotConflict,
            InteractionSnapshotCorrupted,
            InteractionStorageConfigurationError,
        ) as exc:
            logger.warning(
                "Evaluation %s claim %s: InteractionStore write rejected (%s)",
                result.evaluation_id,
                claim_id,
                type(exc).__name__,
            )
        except TimeoutError:
            logger.error(
                "Evaluation %s claim %s: InteractionStore write exceeded %.0fs; abandoned",
                result.evaluation_id,
                claim_id,
                _CAPTURE_WRITE_TIMEOUT_SECONDS,
            )
        except Exception as exc:
            logger.error(
                "Evaluation %s claim %s: unexpected InteractionStore write failure (%s)",
                result.evaluation_id,
                claim_id,
                type(exc).__name__,
            )

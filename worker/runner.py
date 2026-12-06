"""The worker's job-processing loop (G5, `docs/async-evaluation.md`):
claim a due job, run bounded dispatch/retry, reconcile cross-attempt
disagreement, then commit a terminal outcome.

States (`docs/async-evaluation.md`): `QUEUED -> RUNNING ->
SUCCEEDED|FAILED|CANCELLED`. `SUCCEEDED` covers a factual
`COMPLETED`/`ABSTAINED`/`DISPUTED` result alike -- `FAILED` is always
operational (a typed error), never a factual verdict (API.md).
"""

import asyncio
import contextlib
import logging
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from core import provider_identity
from core.budgets import check_request_budget
from core.compliance import is_provider_compliant
from core.evaluation_logging import log_evaluation
from core.governance import apply_capture_mode, governed_request_payload
from core.routing_profiles import routing_profile_for
from core.selective_verification import (
    EvaluationExecution,
    SelectiveVerifier,
    explicit_judge_controls,
    local_selective_verifier,
)
from core.verifier import Verifier
from judges.port import JudgeErrorCode
from schemas.claims import ClaimVerification
from schemas.policy import Policy
from schemas.tenancy import TenantContext
from schemas.verification import (
    AbstentionReason,
    Attempt,
    VerificationRequest,
    VerificationResult,
    Violation,
)
from storage.backend import StorageBackend
from storage.errors import EvaluationConflict, ExecutionInputExpired, LeaseExpired
from storage.interaction_capture import capture_interactions
from storage.models import ClaimedJob
from storage.registry import RevocationRegistry
from worker.outbox import build_outbox_event
from worker.reconciliation import merge_claim_verifications
from worker.retry_policy import compute_backoff_seconds, is_retryable
from worker.settings import WorkerSettings

logger = logging.getLogger(__name__)


class _CancelledMidDispatch(Exception):
    """Internal signal only: cancellation was observed between attempts."""


def _governed_request_json(request: VerificationRequest) -> dict[str, Any]:
    """The request's own effective capture mode, applied to its own
    content -- same resolution `_commit` already uses for the result
    side. Computed fresh at each terminal-transition call site rather than
    threaded as a parameter, since every call site already has `request`
    in scope and this keeps the governance policy visibly colocated with
    where it is about to take effect."""
    capture_mode = (request.policy or Policy(id="default")).capture.mode
    return governed_request_payload(request, capture_mode)


async def process_claimed_job(
    claimed: ClaimedJob,
    backend: StorageBackend,
    verifier: Verifier,
    settings: WorkerSettings,
    registry: RevocationRegistry,
    *,
    selective: SelectiveVerifier | None = None,
) -> None:
    """Run one claimed job to a terminal outcome and commit it.

    Never raises for an ordinary business or operational outcome -- every
    path ends in `commit_evaluation_and_outbox` or `fail_job_terminal`. A
    `storage.errors.LeaseExpired` anywhere (this claim was reclaimed by
    another worker, or expired mid-processing) is logged and swallowed:
    there is nothing more this call can usefully do once that happens, and
    the reclaiming worker owns the job now.
    """
    request = claimed.request
    fencing_token = claimed.fencing_token
    started_at = datetime.now(timezone.utc)
    # Deterministic for this durable job across retries, with standard
    # widths for Observability's correlation columns.
    trace_id = (
        request.trace_id or uuid.uuid5(uuid.NAMESPACE_URL, f"factlama:{claimed.job_id}:trace").hex
    )
    span_id = (
        request.span_id
        or uuid.uuid5(uuid.NAMESPACE_URL, f"factlama:{claimed.job_id}:span").hex[:16]
    )

    try:
        if await backend.is_cancellation_requested(claimed.job_id):
            await backend.fail_job_terminal(
                claimed.job_id,
                fencing_token,
                "CANCELLED",
                "cancelled before dispatch",
                governed_request_json=_governed_request_json(request),
            )
            return

        if selective is None and explicit_judge_controls(request):
            selective = local_selective_verifier()
        if selective is not None:
            # EXECUTION_PLAN.md's G5 gate and ADR-014 apply to this path
            # exactly as they do to the local path below -- the baseline
            # evaluator still runs here, and a request-supplied judge
            # control must not be able to skip its revocation check. The
            # identity gated is the selective verifier's *own*
            # deterministic provider, which is what this path dispatches
            # through; `verifier` is not used for the baseline here.
            baseline = selective.deterministic
            baseline_identity = provider_identity.registry_identity(baseline.model_provider)
            if await registry.is_revoked(*baseline_identity):
                logger.warning(
                    "Job %s abstained before dispatch: baseline provider '%s' is revoked",
                    claimed.job_id,
                    baseline.model_provider.name,
                )
                result = baseline.abstained_result(
                    claimed.tenant.tenant_id,
                    started_at,
                    request,
                    reason=AbstentionReason.REVOKED,
                    error_label=JudgeErrorCode.REVOKED.value,
                    claim_count=len(
                        list(request.claims)
                        if request.claims
                        else baseline.claim_extractor.extract(request.answer)
                    ),
                    trace_id=trace_id,
                    span_id=span_id,
                )
            else:
                result = await selective.verify(
                    request,
                    claimed.tenant,
                    execution=EvaluationExecution(
                        job_id=claimed.job_id,
                        fencing_token=fencing_token,
                        deadline=claimed.deadline,
                        trace_id=trace_id,
                        span_id=span_id,
                    ),
                )
            await _commit(
                backend,
                registry,
                baseline,
                claimed.job_id,
                fencing_token,
                result,
                tenant=claimed.tenant,
                tenant_id=claimed.tenant.tenant_id,
                started_at=started_at,
                request=request,
                claim_count=len(result.claims),
                trace_id=trace_id,
                span_id=span_id,
            )
            return

        policy = request.policy or Policy(id="default")
        claims = (
            list(request.claims)
            if request.claims
            else verifier.claim_extractor.extract(request.answer)
        )

        routing_profile = routing_profile_for(request.mode)
        budget_violation = check_request_budget(
            len(claims),
            len(request.evidence),
            max_claims=routing_profile.max_claims,
            max_evidence=routing_profile.max_evidence_per_claim,
        )
        if budget_violation is not None:
            logger.warning("Job %s abstained before dispatch: %s", claimed.job_id, budget_violation)
            result = verifier.abstained_result(
                claimed.tenant.tenant_id,
                started_at,
                request,
                reason=AbstentionReason.BUDGET_EXHAUSTED,
                error_label=JudgeErrorCode.BUDGET_EXHAUSTED.value,
                claim_count=len(claims),
                trace_id=trace_id,
                span_id=span_id,
            )
            await _commit(
                backend,
                registry,
                verifier,
                claimed.job_id,
                fencing_token,
                result,
                tenant=claimed.tenant,
                tenant_id=claimed.tenant.tenant_id,
                started_at=started_at,
                request=request,
                claim_count=len(claims),
                trace_id=trace_id,
                span_id=span_id,
            )
            return

        if not is_provider_compliant(
            verifier.model_provider.compliance_tags, policy.required_provider_compliance
        ):
            logger.warning(
                "Job %s abstained before dispatch: provider '%s' does not satisfy "
                "policy's required_provider_compliance=%s",
                claimed.job_id,
                verifier.model_provider.name,
                policy.required_provider_compliance,
            )
            result = verifier.abstained_result(
                claimed.tenant.tenant_id,
                started_at,
                request,
                reason=AbstentionReason.NO_COMPLIANT_PROVIDER,
                error_label=JudgeErrorCode.NO_COMPLIANT_PROVIDER.value,
                claim_count=len(claims),
                trace_id=trace_id,
                span_id=span_id,
            )
            await _commit(
                backend,
                registry,
                verifier,
                claimed.job_id,
                fencing_token,
                result,
                tenant=claimed.tenant,
                tenant_id=claimed.tenant.tenant_id,
                started_at=started_at,
                request=request,
                claim_count=len(claims),
                trace_id=trace_id,
                span_id=span_id,
            )
            return

        # EXECUTION_PLAN.md's G5 gate: "a baseline REVOKED abstention reason
        # belongs here too, checked against G4's minimal registry entry
        # before dispatch and before result commit -- not the full audited
        # lifecycle, which is G10's." This is the "before dispatch" half;
        # `_commit` rechecks immediately before persisting, since bounded
        # retries below can span real wall-clock time a revocation could
        # land inside.
        if await registry.is_revoked(*provider_identity.registry_identity(verifier.model_provider)):
            logger.warning(
                "Job %s abstained before dispatch: provider '%s' is revoked",
                claimed.job_id,
                verifier.model_provider.name,
            )
            result = verifier.abstained_result(
                claimed.tenant.tenant_id,
                started_at,
                request,
                reason=AbstentionReason.REVOKED,
                error_label=JudgeErrorCode.REVOKED.value,
                claim_count=len(claims),
                trace_id=trace_id,
                span_id=span_id,
            )
            await _commit(
                backend,
                registry,
                verifier,
                claimed.job_id,
                fencing_token,
                result,
                tenant=claimed.tenant,
                tenant_id=claimed.tenant.tenant_id,
                started_at=started_at,
                request=request,
                claim_count=len(claims),
                trace_id=trace_id,
                span_id=span_id,
            )
            return

        (
            attempt_claim_verifications,
            all_attempts,
            calibration_class,
            judge_boundary_violations,
            usage_budget_violation,
        ) = await _dispatch_with_bounded_retries(claimed, claims, backend, verifier, settings)

        if not attempt_claim_verifications:
            # The overall deadline was already past before any attempt
            # could even be dispatched -- this is an operational timeout,
            # not "zero checkable claims" (determine_status would
            # otherwise mislabel it that way from an empty claim_verifications
            # list alone).
            logger.warning(
                "Job %s: overall deadline exceeded before any attempt could be dispatched",
                claimed.job_id,
            )
            await backend.fail_job_terminal(
                claimed.job_id,
                fencing_token,
                JudgeErrorCode.TIMEOUT.value,
                "overall job deadline exceeded before any attempt could be dispatched",
                governed_request_json=_governed_request_json(request),
            )
            return

        merged_claims, disagreement_violations = merge_claim_verifications(
            attempt_claim_verifications
        )

        result = verifier.finalize(
            request=request,
            tenant_id=claimed.tenant.tenant_id,
            started_at=started_at,
            trace_id=trace_id,
            span_id=span_id,
            claims=claims,
            claim_verifications=merged_claims,
            attempts=all_attempts,
            calibration_class=calibration_class,
            judge_boundary_violations=judge_boundary_violations + disagreement_violations,
            usage_budget_violation=usage_budget_violation,
        )
        await _commit(
            backend,
            registry,
            verifier,
            claimed.job_id,
            fencing_token,
            result,
            tenant=claimed.tenant,
            tenant_id=claimed.tenant.tenant_id,
            started_at=started_at,
            request=request,
            claim_count=len(claims),
            trace_id=trace_id,
            span_id=span_id,
            attempt_claim_verifications=attempt_claim_verifications,
        )

    except _CancelledMidDispatch:
        logger.info("Job %s cancelled mid-dispatch", claimed.job_id)
        await _fail_terminal_best_effort(
            backend,
            claimed.job_id,
            fencing_token,
            "CANCELLED",
            "cancelled mid-dispatch",
            governed_request_json=_governed_request_json(request),
        )
    except LeaseExpired:
        logger.warning("Job %s: lease lost during processing", claimed.job_id)
    except Exception:
        logger.exception("Job %s: unexpected worker failure", claimed.job_id)
        await _fail_terminal_best_effort(
            backend,
            claimed.job_id,
            fencing_token,
            "INTERNAL",
            "unexpected worker failure",
            governed_request_json=_governed_request_json(request),
        )


async def _dispatch_with_bounded_retries(
    claimed: ClaimedJob,
    claims: list,
    backend: StorageBackend,
    verifier: Verifier,
    settings: WorkerSettings,
) -> tuple[list[list[ClaimVerification]], list[Attempt], str | None, list[Violation], str | None]:
    """Bounded retry loop (`docs/async-evaluation.md`): up to
    `settings.max_attempts` full re-dispatches of every claim, stopping
    early once an attempt has no retryable failures. Returns each attempt's
    `claim_verifications` (for `worker.reconciliation` to merge), every
    attempt's `Attempt` records concatenated in order, the most recent
    calibration class and judge-boundary violations, and the most recent
    usage-budget violation (each attempt tracks its own request-scoped
    budget independently, per ADR-012's per-request scope)."""
    attempt_claim_verifications: list[list[ClaimVerification]] = []
    all_attempts: list[Attempt] = []
    calibration_class: str | None = None
    judge_boundary_violations: list[Violation] = []
    usage_budget_violation: str | None = None
    fencing_token = claimed.fencing_token

    for attempt_number in range(1, settings.max_attempts + 1):
        if await backend.is_cancellation_requested(claimed.job_id):
            raise _CancelledMidDispatch

        # A5 of the 2026-10-14 ADR-020 review: bound dispatch by the
        # earlier of the job's overall deadline and its execution input's
        # own absolute expiry -- a result this worker could never actually
        # commit (input already expired) is not worth dispatching a paid
        # provider call for in the first place. `input_expires_at` never
        # exceeds `deadline` by construction (A7's fix to
        # `submit_or_get_job`), so this is a tightening, never a loosening,
        # of the existing deadline bound.
        effective_deadline = min(claimed.deadline, claimed.input_expires_at)
        remaining = (effective_deadline - datetime.now(timezone.utc)).total_seconds()
        if remaining <= 0:
            logger.warning(
                "Job %s: overall deadline or execution-input expiry reached before attempt %d",
                claimed.job_id,
                attempt_number,
            )
            break

        # F3 of the 2026-10-13 G0-G6 code review: this check above only
        # gates whether a *new* attempt starts -- `dispatch_claims()` used
        # to apply its own fresh default budget regardless, so a slow call
        # starting with little of `claimed.deadline` left could still
        # commit as a trusted late success. Converting the job's real
        # remaining wall-clock budget to a `time.monotonic()` deadline and
        # passing it through closes that: `dispatch_claims()`'s own
        # post-call "provider returned after its deadline" rejection
        # (`core/verifier.py`) now actually sees the tighter of the two.
        overall_deadline = time.monotonic() + remaining
        (
            claim_verifications,
            attempts,
            this_calibration_class,
            this_judge_boundary_violations,
            this_usage_budget_violation,
        ) = verifier.dispatch_claims(
            claims, claimed.request.evidence, overall_deadline=overall_deadline
        )

        attempt_claim_verifications.append(claim_verifications)
        all_attempts.extend(attempts)
        if this_calibration_class is not None:
            calibration_class = this_calibration_class
        judge_boundary_violations = this_judge_boundary_violations
        usage_budget_violation = this_usage_budget_violation

        if not is_retryable(attempts) or attempt_number == settings.max_attempts:
            break

        fencing_token, lease_held = await _renew_lease(
            backend, claimed.job_id, fencing_token, settings
        )
        if not lease_held:
            break

        delay = compute_backoff_seconds(
            attempt_number,
            settings.backoff_base_seconds,
            settings.backoff_max_seconds,
            settings.backoff_jitter_fraction,
        )
        logger.info(
            "Job %s: attempt %d had retryable failures, backing off %.2fs",
            claimed.job_id,
            attempt_number,
            delay,
        )
        await asyncio.sleep(delay)

    return (
        attempt_claim_verifications,
        all_attempts,
        calibration_class,
        judge_boundary_violations,
        usage_budget_violation,
    )


async def _renew_lease(
    backend: StorageBackend, job_id: str, fencing_token: int, settings: WorkerSettings
) -> tuple[int, bool]:
    """Renew the lease before a backoff wait so it does not expire out from
    under a still-in-progress job. Returns `(fencing_token, held)` --
    `renew_lease` never changes the token itself (only `claim_due_job`
    does), so the token is echoed back unchanged; `held` is `False` once
    another worker has already reclaimed the job."""
    try:
        await backend.renew_lease(
            job_id, fencing_token, timedelta(seconds=settings.lease_duration_seconds)
        )
        return fencing_token, True
    except LeaseExpired:
        logger.warning("Job %s: lease lost while renewing before a retry", job_id)
        return fencing_token, False


async def _commit(
    backend: StorageBackend,
    registry: RevocationRegistry,
    verifier: Verifier,
    job_id: str,
    fencing_token: int,
    result: VerificationResult,
    *,
    tenant: TenantContext,
    tenant_id: str,
    started_at: datetime,
    request: VerificationRequest,
    claim_count: int,
    trace_id: str,
    span_id: str,
    attempt_claim_verifications: list[list[ClaimVerification]] | None = None,
) -> None:
    """Commit `result`, but only after two persistence-time gates.

    First, rechecking revocation immediately before persisting
    (`evaluator-registry.md`: "rechecked before result commit"). A provider
    revoked mid-dispatch -- bounded retries above can span real wall-clock
    time -- must not have its already-computed factual verdict committed;
    `result`'s factual status/verdict is overridden to a REVOKED abstention
    in that case, via `Verifier.override_with_post_dispatch_abstention()`,
    which preserves the real attempts/usage already gathered rather than
    discarding them (unlike `abstained_result()`, which is for a genuinely
    pre-dispatch gate with nothing real yet to preserve).
    `process_claimed_job`'s own pre-dispatch check is what avoids the
    wasted dispatch in the common case; this recheck is what closes the
    race that check alone cannot. `verifier` must therefore be the
    evaluator that actually produced `result`: the selective path passes
    its own baseline `Verifier` (`SelectiveVerifier.deterministic`), since
    gating on an evaluator this result never ran through would check the
    wrong identity.

    Second, applying `request.policy`'s `CaptureMode` (`core.governance`,
    ADR-008) to a *separate* copy (`governed_result`) used only for the
    committed `VerificationResult`/outbox event -- never to the caller's own
    in-memory copy (CONTRACTS.md: "The immediate response may contain claim
    text even when persistence is metadata-only"), and, just as
    deliberately, never to `result` itself: ADR-024 Phase 3's InteractionStore
    capture (below) is gated by its own, independent
    `policy.interaction_store.mode`/`tenant.interaction_store_capture_grant`
    pair, not by `capture.mode` -- building snapshots from the
    `capture.mode`-governed copy would wrongly couple two ADRs that are
    deliberately kept independent (ADR-024's own `CaptureMode` doc comment).
    A post-dispatch REVOKED override (above) still preserves `result.claims`/
    `result.provenance.attempts` unchanged (only the overall status/verdict/
    scores are invalidated) -- real dispatch happened and is faithfully
    captured even when its overall verdict is withdrawn.

    `attempt_claim_verifications` (the per-round, pre-merge
    `ClaimVerification` lists from `_dispatch_with_bounded_retries`, when
    this job actually dispatched) is passed straight through to
    `storage.interaction_capture.capture_interactions` -- ADR-024 Phase 3
    followup review finding 3: `worker.reconciliation.
    merge_claim_verifications` discards a failed attempt's
    `ContributingJudgment` once a later attempt for the same claim
    succeeds, and the global `Attempt` it left in `result.provenance.
    attempts` carries no `claim_id` to recover that link from afterward --
    only the pre-merge data still has it. `None` for every pre-dispatch
    abstention call site (nothing was ever dispatched there).
    """
    identity = provider_identity.registry_identity(verifier.model_provider)
    if await registry.is_revoked(*identity):
        logger.warning(
            "Job %s: provider %s revoked before commit; overriding with a REVOKED abstention",
            job_id,
            identity,
        )
        result = verifier.override_with_post_dispatch_abstention(
            result, reason=AbstentionReason.REVOKED, request=request
        )
    capture_mode = (request.policy or Policy(id="default")).capture.mode
    governed_result = apply_capture_mode(result, capture_mode)
    event = build_outbox_event(governed_result)
    try:
        await backend.commit_evaluation_and_outbox(
            job_id,
            fencing_token,
            governed_result,
            event,
            governed_request_json=governed_request_payload(request, capture_mode),
        )
        log_evaluation(governed_result, "DURABLE_WORKER")
        await capture_interactions(
            backend,
            tenant,
            request,
            result,
            attempt_claim_verifications=attempt_claim_verifications,
        )
    except LeaseExpired:
        logger.warning(
            "Job %s: lease lost before commit; result discarded, another worker owns it now",
            job_id,
        )
    except EvaluationConflict:
        # ADR-019 SS4.4: a byte-identical retry of the *same* logical
        # completion succeeds silently (storage de-dupes it); a second,
        # independently-computed completion for an already-SUCCEEDED job
        # (duplicate delivery of the same claimed work item) is rejected
        # here instead -- the first completion already stands, so this
        # one's result is simply discarded, not treated as a worker bug.
        logger.warning(
            "Job %s: already succeeded under a different evaluation; discarding this "
            "duplicate completion",
            job_id,
        )
    except ExecutionInputExpired:
        # A5 of the 2026-10-14 ADR-020 review: the input expired (and may
        # already have been purged) between claim and commit -- bounded
        # retries/backoff can span real wall-clock time. The factual
        # result just computed is discarded (never committed as a trusted
        # PASS/FAIL/ABSTAIN); the job itself is still moved to a terminal
        # state here, using the same still-valid fencing token, rather
        # than left RUNNING until its lease expires and a future
        # `claim_due_job` reclaim discovers the same expired input the
        # slower way.
        logger.warning(
            "Job %s: execution input expired or was destroyed before commit; "
            "discarding the computed result and failing the job operationally",
            job_id,
        )
        await _fail_terminal_best_effort(
            backend,
            job_id,
            fencing_token,
            "EXECUTION_INPUT_EXPIRED",
            "execution input expired or was destroyed before completion could be committed",
            governed_request_json=governed_request_payload(request, capture_mode),
            # P2 of the 2026-10-14 ADR-020 closure review: the dispatch
            # already happened -- `result.provenance.attempts`/
            # `usage_summary` are real, and neither carries claim/evidence
            # content (provider/model identity, qualification, outcome,
            # token counts only) -- preserve them on the operational
            # failure rather than losing them outright just because the
            # factual verdict itself cannot be trusted/committed.
            terminal_provenance_json={
                "attempts": [a.model_dump(mode="json") for a in result.provenance.attempts],
                "usage_summary": result.usage_summary.model_dump(mode="json"),
            },
        )


async def _fail_terminal_best_effort(
    backend: StorageBackend,
    job_id: str,
    fencing_token: int,
    error_code: str,
    error_message: str,
    *,
    governed_request_json: dict[str, Any] | None = None,
    terminal_provenance_json: dict[str, Any] | None = None,
) -> None:
    try:
        await backend.fail_job_terminal(
            job_id,
            fencing_token,
            error_code,
            error_message,
            governed_request_json=governed_request_json,
            terminal_provenance_json=terminal_provenance_json,
        )
    except LeaseExpired:
        logger.warning("Job %s: lease already lost; cannot record terminal failure", job_id)


async def run_poll_loop(
    backend: StorageBackend,
    verifier: Verifier,
    settings: WorkerSettings,
    stop_event: asyncio.Event,
    registry: RevocationRegistry,
    *,
    selective: SelectiveVerifier | None = None,
) -> None:
    """The worker's main loop: claim a due job, process it to a terminal
    outcome, repeat; sleep `poll_interval_seconds` whenever nothing is due.
    Runs until `stop_event` is set."""
    lease_duration = timedelta(seconds=settings.lease_duration_seconds)
    recovery = (
        asyncio.create_task(
            _run_dispatch_recovery(selective, settings.poll_interval_seconds, stop_event)
        )
        if selective is not None
        else None
    )
    try:
        while not stop_event.is_set():
            claimed = await backend.claim_due_job(settings.worker_id, lease_duration)
            if claimed is None:
                await _sleep_or_stop(settings.poll_interval_seconds, stop_event)
                continue
            await process_claimed_job(
                claimed, backend, verifier, settings, registry, selective=selective
            )
    finally:
        if recovery is not None:
            recovery.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await recovery


async def _run_dispatch_recovery(
    selective: SelectiveVerifier, poll_interval_seconds: float, stop_event: asyncio.Event
) -> None:
    cursor = ""
    while not stop_event.is_set():
        try:
            cursor = await selective.recover_dispatches(after=cursor) or ""
        except Exception:
            # Retry the same durable page on the next pass. Polling jobs is independent.
            logger.warning("Judge dispatch recovery page interrupted")
        await _sleep_or_stop(poll_interval_seconds, stop_event)


async def _sleep_or_stop(seconds: float, stop_event: asyncio.Event) -> None:
    with contextlib.suppress(asyncio.TimeoutError):
        await asyncio.wait_for(stop_event.wait(), timeout=seconds)

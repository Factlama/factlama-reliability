"""The shared verification flow for an ADR-026-enabled application."""

import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from functools import partial
from hashlib import sha256
from typing import Protocol
from uuid import NAMESPACE_URL, uuid4, uuid5

from core.judge_dispatch import (
    JudgeDispatchCoordinator,
    PreparedJudgeCall,
    UnavailableReason,
    within_deadline,
)
from core.judge_routing import ApplicationJudgePolicy, JudgeRoute, JudgeRouter
from core.routing_profiles import routing_profile_for
from core.scoring import aggregate_calibration, derive_calibration_class
from core.verifier import EVALUATOR_ID, EVALUATOR_VERSION, Verifier
from schemas.claims import (
    Claim,
    ClaimAssessment,
    ClaimFinding,
    ClaimVerdict,
    ClaimVerification,
    ContributingJudgment,
    JudgeStage,
)
from schemas.evidence import Evidence
from schemas.judge_routing import (
    EVIDENCE_SELECTION_VERSION,
    JudgeCoverage,
    JudgeEvidenceSelection,
    JudgeInputEnvelopeExceeded,
    JudgeRoutingDecision,
    JudgeTrigger,
    RegisteredJudgeProfile,
    judge_input_exceeds_envelope,
)
from schemas.tenancy import JudgeBudgetPrincipal, TenantContext
from schemas.verification import (
    Attempt,
    AttemptOutcome,
    BudgetCapabilitySelection,
    Cost,
    QualificationStatus,
    Usage,
    VerificationRequest,
    VerificationResult,
)
from storage.judge_dispatch import (
    AttemptBounds,
    AttemptIdentity,
    AttemptPlan,
    AuthorityTerms,
    DeliveryReport,
    DispatchAttempt,
    EvaluationGrant,
    EvaluationScope,
    PinnedEvaluation,
)


@dataclass(frozen=True)
class EvaluationExecution:
    job_id: str | None = None
    fencing_token: int = 1
    deadline: datetime | None = None
    trace_id: str | None = None
    span_id: str | None = None
    budget_principal: JudgeBudgetPrincipal | None = None


@dataclass(frozen=True)
class ApplicationDispatchContext:
    policy: ApplicationJudgePolicy = field(default_factory=ApplicationJudgePolicy)
    grant: EvaluationGrant | None = None
    authority_terms: AuthorityTerms | None = None
    unavailable: UnavailableReason | None = None


class ApplicationDispatchConfiguration(Protocol):
    async def resolve(
        self,
        scope: EvaluationScope,
        request_digest: str,
        execution: EvaluationExecution,
        *,
        issue_grant: bool,
    ) -> ApplicationDispatchContext: ...


@dataclass(frozen=True)
class JudgeInput:
    request_id: str
    claim: Claim
    question: str | None
    evidence: tuple[Evidence, ...]
    profile: RegisteredJudgeProfile
    attempt: AttemptIdentity


@dataclass(frozen=True)
class RenderedJudgeCall:
    bounds: AttemptBounds
    digest: str
    send: Callable[[], Awaitable[DeliveryReport]]
    preflight: Callable[[], Awaitable[bool]] | None = None
    evidence_ids: tuple[str, ...] | None = None
    selection_version: str = EVIDENCE_SELECTION_VERSION


class JudgeAdapter(Protocol):
    async def prepare(self, task: JudgeInput) -> RenderedJudgeCall | None: ...
    async def check_eligible(
        self, scope: EvaluationScope, profile: RegisteredJudgeProfile
    ) -> UnavailableReason | None: ...


class SelectiveVerifier:
    def __init__(
        self,
        router: JudgeRouter,
        *,
        configuration: ApplicationDispatchConfiguration | None = None,
        coordinator: JudgeDispatchCoordinator | None = None,
        adapter: JudgeAdapter | None = None,
        deterministic: Verifier | None = None,
        max_attempts_per_claim: int = 1,
    ) -> None:
        if not 1 <= max_attempts_per_claim <= 3:
            raise ValueError("invalid judge retry limit")
        self._router = router
        self._configuration = configuration
        self._coordinator = coordinator
        self._adapter = adapter
        self._deterministic = deterministic or Verifier()
        self._max_attempts = max_attempts_per_claim

    @property
    def deterministic(self) -> Verifier:
        """The baseline evaluator this path actually runs.

        Callers that gate on the evaluator's own identity -- ADR-014's
        revocation registry in `worker.runner` -- must check *this*
        provider, not whatever `Verifier` they happen to hold: the
        selective path never dispatches through theirs.
        """
        return self._deterministic

    async def verify(
        self,
        request: VerificationRequest,
        tenant: TenantContext,
        *,
        execution: EvaluationExecution | None = None,
    ) -> VerificationResult:
        execution = execution or EvaluationExecution()
        execution = replace(execution, budget_principal=tenant.judge_budget_principal)
        # The baseline is local and contains every available deterministic finding.
        baseline = await asyncio.to_thread(self._deterministic.verify, request, tenant.tenant_id)
        evaluation_id = "eval_" + (
            _stable_id(
                tenant.tenant_id,
                request.project_id,
                request.application_id,
                "worker",
                execution.job_id,
            )
            if execution.job_id is not None
            else uuid4().hex
        )
        if not baseline.claims:
            return baseline.model_copy(update={"evaluation_id": evaluation_id})
        scope = EvaluationScope(
            tenant_id=tenant.tenant_id,
            project_id=request.project_id,
            application_id=request.application_id,
            evaluation_id=evaluation_id,
        )
        digest = sha256(
            json.dumps(
                request.model_dump(mode="json", exclude_none=True),
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        completion_deadline = baseline.provenance.started_at + timedelta(
            seconds=routing_profile_for(request.mode).request_deadline_seconds
        )
        if execution.deadline is not None:
            completion_deadline = min(completion_deadline, execution.deadline)
        route, context = await self._select_execution(
            tenant, request, scope, digest, execution, baseline.claims, completion_deadline
        )
        original_claims = list(request.claims) or self._deterministic.claim_extractor.extract(
            request.answer
        )
        by_id = {claim.claim_id: claim for claim in original_claims}
        modeled: list[ClaimVerification] = []
        attempts: list[Attempt] = []
        for claim in baseline.claims:
            evidence = _selected_evidence(claim, request.evidence)
            stage, attempted = await self._judge_claim(
                route,
                scope,
                request,
                by_id[claim.claim_id],
                claim,
                evidence,
                context,
                execution.fencing_token,
                completion_deadline,
            )
            modeled.append(_project(claim, bool(evidence), stage))
            attempts.extend(attempted)
        coverage = _coverage(modeled)
        # ADR-026 finding 4: `attempts` below stays the LLM dispatch list
        # that budget reconciliation counts, so the baseline attempt behind
        # every claim is recorded separately -- linked to its claim, under
        # its original attempt ID. A superseded one stays recorded for
        # audit; `contributing_attempts` decides which ones actually
        # supplied the final findings, and scores and the outbox event both
        # read that one definition.
        by_attempt = {item.attempt_id: item for item in baseline.provenance.attempts}
        deterministic = [
            by_attempt[judgment.attempt_id].model_copy(update={"claim_id": claim.claim_id})
            for claim in baseline.claims
            for judgment in claim.contributing_judgments
            if judgment.attempt_id in by_attempt
        ]
        calibration_class, withhold = aggregate_calibration(modeled, attempts, deterministic)
        return await asyncio.to_thread(
            self._deterministic.finalize,
            request=request,
            tenant_id=tenant.tenant_id,
            started_at=min(
                [baseline.provenance.started_at, *(attempt.started_at for attempt in attempts)]
            ),
            trace_id=execution.trace_id or baseline.trace_id or _stable_id(evaluation_id, "trace"),
            span_id=execution.span_id or baseline.span_id or _stable_id(evaluation_id, "span")[:16],
            claims=original_claims,
            claim_verifications=modeled,
            attempts=attempts,
            calibration_class=calibration_class,
            judge_boundary_violations=[],
            usage_budget_violation="BUDGET_EXHAUSTED"
            if any(
                c.assessment and c.assessment.judge.reason == "BUDGET_EXHAUSTED" for c in modeled
            )
            else None,
            evaluation_id=evaluation_id,
            judge_routing=route.decision,
            judge_coverage=coverage,
            budget_capability=_attribution(context.grant) if route.profile is not None else None,
            deterministic_attempts=deterministic,
            withhold_measured_scores=withhold,
        )

    async def _select_execution(
        self,
        tenant: TenantContext,
        request: VerificationRequest,
        scope: EvaluationScope,
        digest: str,
        execution: EvaluationExecution,
        baseline: list[ClaimVerification],
        deadline: datetime,
    ) -> tuple[JudgeRoute, ApplicationDispatchContext]:
        coordinator = self._coordinator
        context = ApplicationDispatchContext()
        pinned = None
        configuration = self._configuration
        try:
            if coordinator is not None and execution.job_id is not None:
                pinned = await within_deadline(
                    deadline, lambda: coordinator.get_pinned(scope, digest)
                )
            if (
                configuration is not None
                and self._router.enabled
                and not request.disable_judge_call
            ):
                context = await within_deadline(
                    deadline,
                    lambda: configuration.resolve(scope, digest, execution, issue_grant=False),
                )
        except (OSError, asyncio.TimeoutError):
            if pinned is None:
                return JudgeRoute(
                    JudgeRoutingDecision(mode="DETERMINISTIC_ONLY", reason="NO_APPROVED_ROUTE")
                ), context
        if pinned is not None:
            return JudgeRoute(pinned.routing, pinned.profile), ApplicationDispatchContext(
                policy=context.policy,
                grant=pinned.grant,
                authority_terms=pinned.authority_terms,
                unavailable=context.unavailable,
            )
        route = self._router.resolve(tenant, request, context.policy)
        if (
            configuration is not None
            and route.profile is not None
            and any(_needs_grant(claim, request, route) for claim in baseline)
        ):
            try:
                approval_deadline = min(
                    deadline,
                    datetime.now(timezone.utc) + timedelta(milliseconds=route.profile.deadline_ms),
                )
                context = await within_deadline(
                    approval_deadline,
                    lambda: configuration.resolve(scope, digest, execution, issue_grant=True),
                )
            except (asyncio.TimeoutError, TimeoutError):
                context = replace(context, unavailable="CANCELLED")
            except OSError:
                context = replace(context, unavailable="BUDGET_AUTHORITY_UNAVAILABLE")
        grant = context.grant
        if grant is not None and (
            grant.scope != scope
            or grant.request_digest != digest
            or grant.job_id != execution.job_id
        ):
            grant = None
        if coordinator is not None and execution.job_id is not None:
            candidate = PinnedEvaluation(
                scope=scope,
                request_digest=digest,
                job_id=execution.job_id,
                routing=route.decision,
                profile=route.profile,
                grant=grant,
                authority_terms=context.authority_terms,
            )
            try:
                pinned = await within_deadline(
                    deadline,
                    lambda: coordinator.pin_evaluation(
                        candidate, fencing_token=execution.fencing_token
                    ),
                )
            except (asyncio.TimeoutError, TimeoutError):
                return route, replace(context, grant=None, unavailable="CANCELLED")
            return JudgeRoute(pinned.routing, pinned.profile), ApplicationDispatchContext(
                policy=context.policy,
                grant=pinned.grant,
                authority_terms=pinned.authority_terms,
                unavailable=context.unavailable,
            )
        return route, replace(context, grant=grant)

    async def _judge_claim(
        self,
        route: JudgeRoute,
        scope: EvaluationScope,
        request: VerificationRequest,
        claim: Claim,
        baseline: ClaimVerification,
        evidence: tuple[Evidence, ...],
        context: ApplicationDispatchContext,
        fencing_token: int,
        deadline: datetime,
    ) -> tuple[JudgeStage, list[Attempt]]:
        initial_stage, trigger = _stage_without_dispatch(baseline.verdict, bool(evidence), route)
        if initial_stage is not None or trigger is None:
            assert initial_stage is not None
            return initial_stage, []
        profile, coordinator, adapter = route.profile, self._coordinator, self._adapter
        if profile is None or coordinator is None:
            return JudgeStage(
                status="UNAVAILABLE", trigger=trigger, reason="DISPATCH_NOT_AUTHORIZED"
            ), []

        async def eligible() -> UnavailableReason | None:
            if adapter is None or not self._router.still_eligible(route, context.policy):
                return "AUTHORIZATION_DENIED"
            return await adapter.check_eligible(scope, profile)

        history: list[Attempt] = []
        for index in range(self._max_attempts):
            identity = AttemptIdentity(
                tenant_id=scope.tenant_id,
                application_id=scope.application_id,
                evaluation_id=scope.evaluation_id,
                claim_id=claim.claim_id,
                attempt_id=_stable_id(scope.evaluation_id, claim.claim_id, str(index)),
                profile_id=profile.profile_id,
                configuration_version=profile.configuration_version,
            )
            try:
                prior = await within_deadline(
                    deadline, partial(coordinator.get_send, scope, identity.attempt_id)
                )
            except (asyncio.TimeoutError, TimeoutError):
                return _unavailable(trigger, "CANCELLED"), history
            if prior is not None:
                stage, attempt = _attempt_stage(prior, profile, trigger)
                history.append(attempt)
                if _definitive_or_uncertain(stage):
                    return stage, history
                continue
            if _exceeds_envelope(claim.text, request.question, evidence):
                return _envelope_unavailable(trigger), history
            grant = context.grant
            if grant is None or adapter is None:
                return _unavailable(trigger, context.unavailable or "AUTHORIZATION_DENIED"), history
            attempt_deadline = min(
                deadline,
                grant.expires_at,
                datetime.now(timezone.utc) + timedelta(milliseconds=profile.deadline_ms),
            )
            try:
                denial = await within_deadline(attempt_deadline, eligible)
                if denial is not None:
                    return _unavailable(trigger, denial), history
                task = JudgeInput(
                    request_id=request.request_id,
                    claim=claim,
                    question=request.question,
                    evidence=evidence,
                    profile=profile,
                    attempt=identity,
                )
                rendered = await within_deadline(attempt_deadline, partial(adapter.prepare, task))
            except (asyncio.TimeoutError, TimeoutError):
                return _unavailable(trigger, "CANCELLED"), history
            except JudgeInputEnvelopeExceeded:
                return _envelope_unavailable(trigger), history
            if rendered is None:
                return JudgeStage(
                    status="UNAVAILABLE", trigger=trigger, reason="NO_COMPLIANT_PROVIDER"
                ), history
            selection = JudgeEvidenceSelection(
                version=rendered.selection_version,
                evidence_ids=rendered.evidence_ids
                if rendered.evidence_ids is not None
                else tuple(item.evidence_id for item in evidence),
            )
            result = await coordinator.dispatch(
                grant,
                PreparedJudgeCall(
                    plan=AttemptPlan(
                        scope=scope,
                        identity=identity,
                        bounds=rendered.bounds,
                        rendered_digest=rendered.digest,
                        evidence_selection=selection,
                        authority_terms=context.authority_terms,
                    ),
                    evidence_ids=frozenset(selection.evidence_ids),
                    send=rendered.send,
                    deadline=attempt_deadline,
                    preflight=rendered.preflight,
                ),
                fencing_token=fencing_token,
                check_eligible=eligible,
            )
            if result.attempt is None:
                return _unavailable(trigger, result.unavailable or "AUTHORIZATION_DENIED"), history
            stage, attempt = _attempt_stage(result.attempt, profile, trigger)
            history.append(attempt)
            if _definitive_or_uncertain(stage):
                return stage, history
        return stage, history

    async def recover_dispatches(self, *, after: str = "") -> str | None:
        if self._coordinator is None:
            return None
        return await self._coordinator.recover_page(after=after, limit=8)


_DISABLED_VERIFIER = SelectiveVerifier(JudgeRouter(()))


def explicit_judge_controls(request: VerificationRequest) -> bool:
    return (
        request.force_judge_call is not None
        or request.disable_judge_call is not None
        or request.judge_profile is not None
    )


def local_selective_verifier() -> SelectiveVerifier:
    return _DISABLED_VERIFIER


def _stage_without_dispatch(
    verdict: ClaimVerdict,
    usable: bool,
    route: JudgeRoute,
) -> tuple[JudgeStage | None, JudgeTrigger | None]:
    decision = route.decision
    forced = decision.mode == "FORCE_LLM"
    escalated = (
        decision.mode == "ESCALATE_ON_FINDING" or decision.reason == "PROFILE_SELECTION_FAILED"
    )
    if verdict == ClaimVerdict.NOT_APPLICABLE:
        return JudgeStage(status="NOT_REQUIRED", reason="NOT_APPLICABLE"), None
    if not forced and not escalated:
        return JudgeStage(status="NOT_REQUIRED", reason="DETERMINISTIC_ONLY"), None
    if not forced and verdict == ClaimVerdict.SUPPORTED:
        return JudgeStage(status="NOT_REQUIRED", reason="BASELINE_SUPPORTED"), None
    trigger: JudgeTrigger = "FORCED" if forced else "ESCALATED"
    if not usable:
        return JudgeStage(
            status="UNAVAILABLE" if forced else "NOT_REQUIRED",
            reason="NO_USABLE_EVIDENCE",
            trigger=trigger if forced else None,
        ), None
    if decision.profile_selection is not None and decision.profile_selection.error is not None:
        return JudgeStage(
            status="UNAVAILABLE", trigger=trigger, reason=decision.profile_selection.error
        ), None
    return None, trigger


def _selected_evidence(
    baseline: ClaimVerification, evidence: list[Evidence]
) -> tuple[Evidence, ...]:
    cited = set(baseline.evidence_ids)
    permitted = [item for item in evidence if item.content]
    permitted.sort(key=lambda item: item.evidence_id not in cited)
    return tuple(permitted)


def _needs_grant(claim: ClaimVerification, request: VerificationRequest, route: JudgeRoute) -> bool:
    evidence = _selected_evidence(claim, request.evidence)
    stage, _ = _stage_without_dispatch(claim.verdict, bool(evidence), route)
    return stage is None and not _exceeds_envelope(claim.text or "", request.question, evidence)


def _exceeds_envelope(claim: str, question: str | None, evidence: tuple[Evidence, ...]) -> bool:
    return judge_input_exceeds_envelope(
        claim, question, tuple(item.content or "" for item in evidence)
    )


def _envelope_unavailable(trigger: JudgeTrigger) -> JudgeStage:
    return JudgeStage(status="UNAVAILABLE", trigger=trigger, reason="INPUT_ENVELOPE_EXCEEDED")


def _unavailable(trigger: JudgeTrigger, reason: UnavailableReason) -> JudgeStage:
    normalized = {
        "AUTHORIZATION_DENIED": "DISPATCH_NOT_AUTHORIZED",
        "PROVIDER_INELIGIBLE": "NO_COMPLIANT_PROVIDER",
    }.get(reason, reason)
    return JudgeStage(status="UNAVAILABLE", trigger=trigger, reason=normalized)


def _attempt_stage(
    record: DispatchAttempt,
    profile: RegisteredJudgeProfile,
    trigger: JudgeTrigger,
) -> tuple[JudgeStage, Attempt]:
    receipt = record.send_claim
    assert receipt is not None
    report = record.queued_report or record.delivery_report
    outcome = report.outcome if report is not None else None
    send_state = report.send_state.value if report is not None else "UNKNOWN"
    error = (outcome.error if outcome is not None else None) or "UNAVAILABLE"
    finding = outcome.finding if outcome is not None else None
    judgment = ClaimFinding(**finding.model_dump()) if finding is not None else None
    qualification = QualificationStatus(profile.qualification_status)
    attempt = Attempt(
        attempt_id=receipt.attempt.attempt_id,
        claim_id=receipt.attempt.claim_id,
        send_state=send_state,
        profile_id=receipt.attempt.profile_id,
        configuration_version=receipt.attempt.configuration_version,
        provider_id=profile.provider_id,
        model_id=profile.model_id,
        pinned_model_version=profile.model_id,
        prompt_version=profile.prompt_version,
        verdict_schema_version=profile.verdict_schema_version,
        evidence_selection=record.plan.evidence_selection,
        qualification_status=qualification,
        calibration_class=derive_calibration_class(
            evaluator_id=EVALUATOR_ID,
            evaluator_version=EVALUATOR_VERSION,
            provider_id=profile.provider_id,
            pinned_model_id=profile.model_id,
            configuration_version=profile.configuration_version,
            qualification_status=qualification.value,
        ),
        outcome=AttemptOutcome.COMPLETED if judgment is not None else AttemptOutcome.FAILED,
        error=None if judgment is not None else error,
        started_at=receipt.committed_at,
        completed_at=outcome.completed_at if outcome is not None else receipt.committed_at,
        usage=_usage(report),
    )
    stage = JudgeStage(
        status="JUDGED"
        if judgment is not None
        else ("UNCERTAIN" if send_state == "UNKNOWN" else "FAILED"),
        trigger=trigger,
        attempt_id=attempt.attempt_id,
        send_state=send_state,
        reason=None if judgment is not None else error,
        judgment=judgment,
    )
    return stage, attempt


def _usage(report: DeliveryReport | None) -> Usage:
    if report is None:
        return Usage()
    cost = report.cost
    return Usage(
        input_tokens=report.input_tokens,
        output_tokens=report.output_tokens,
        total_tokens=report.total_billable_tokens,
        cost=Cost(
            status="MEASURED",
            amount=float(cost.amount),
            currency=cost.currency,
            pricing_version=cost.pricing_version,
        )
        if cost is not None
        else Cost(status="UNAVAILABLE"),
    )


def _project(baseline: ClaimVerification, usable: bool, stage: JudgeStage) -> ClaimVerification:
    finding = ClaimFinding(
        verdict=baseline.verdict,
        evidence_ids=baseline.evidence_ids,
        rationale_code=baseline.rationale_code,
    )
    updates = {
        "assessment": ClaimAssessment(deterministic=finding, usable_evidence=usable, judge=stage),
        "contributing_judgments": [],
    }
    if stage.judgment is not None and stage.attempt_id is not None:
        updates.update(stage.judgment.model_dump())
        updates["rationale"] = None
        updates["contributing_judgments"] = [
            ContributingJudgment(attempt_id=stage.attempt_id, **stage.judgment.model_dump())
        ]
    return baseline.model_copy(update=updates)


def _definitive_or_uncertain(stage: JudgeStage) -> bool:
    return stage.status != "FAILED" or stage.reason not in ("TIMEOUT", "RATE_LIMIT", "UNAVAILABLE")


def _coverage(claims: list[ClaimVerification]) -> JudgeCoverage:
    required = [
        claim.assessment.judge.status
        for claim in claims
        if claim.assessment and claim.assessment.judge.status != "NOT_REQUIRED"
    ]
    if not required:
        return "NOT_REQUIRED"
    return "COMPLETE" if all(status == "JUDGED" for status in required) else "INCOMPLETE"


def _attribution(grant: EvaluationGrant | None) -> BudgetCapabilitySelection | None:
    if grant is None:
        return None
    return BudgetCapabilitySelection(
        capability=grant.capability,
        policy_id=grant.policy_id,
        policy_version=grant.policy_version,
        authorization_id=grant.authorization_id,
    )


def _stable_id(*parts: str) -> str:
    return uuid5(NAMESPACE_URL, json.dumps(parts, separators=(",", ":"))).hex

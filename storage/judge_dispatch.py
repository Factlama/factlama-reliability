"""Content-free types for ADR-026's durable evaluation and dispatch ledger."""

from datetime import timedelta
from decimal import Decimal
from enum import Enum
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from schemas.claims import ClaimVerdict, RationaleCode
from schemas.judge_routing import (
    JudgeEvidenceSelection,
    JudgeRoutingDecision,
    RegisteredJudgeProfile,
)

Identifier = Annotated[str, Field(min_length=1, max_length=128)]
PositiveCount = Annotated[int, Field(strict=True, gt=0)]
Amount = Annotated[Decimal, Field(ge=0, decimal_places=8, allow_inf_nan=False)]
SHA256Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class LedgerRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Cost(LedgerRecord):
    amount: Amount
    currency: Annotated[str, Field(pattern=r"^[A-Z]{3}$")]
    pricing_version: Identifier

    def comparable_to(self, other: "Cost") -> bool:
        return (self.currency, self.pricing_version) == (other.currency, other.pricing_version)


class AttemptBounds(LedgerRecord):
    request_slots: Literal[1] = 1
    max_input_tokens: PositiveCount
    max_output_tokens: PositiveCount
    max_billable_tokens: PositiveCount
    max_cost: Cost | None = None

    def within(self, limit: "AttemptBounds") -> bool:
        return (
            self.max_input_tokens <= limit.max_input_tokens
            and self.max_output_tokens <= limit.max_output_tokens
            and self.max_billable_tokens <= limit.max_billable_tokens
            and (
                limit.max_cost is None
                or (
                    self.max_cost is not None
                    and self.max_cost.comparable_to(limit.max_cost)
                    and self.max_cost.amount <= limit.max_cost.amount
                )
            )
        )


class EvaluationCaps(LedgerRecord):
    max_judge_requests: PositiveCount
    max_billable_tokens: PositiveCount
    max_cost: Cost | None = None


class EvaluationScope(LedgerRecord):
    tenant_id: Identifier
    project_id: Identifier
    application_id: Identifier
    evaluation_id: Identifier


class EvaluationGrant(LedgerRecord):
    """Trusted server-side terms. Public request data never constructs this grant."""

    scope: EvaluationScope
    capability: Literal["AGGREGATE_AUTHORITY", "PER_EVALUATION_ONLY"]
    authorization_id: Identifier | None = None
    policy_id: Identifier
    policy_version: Identifier
    request_digest: SHA256Digest
    starts_at: AwareDatetime
    expires_at: AwareDatetime
    caps: EvaluationCaps
    job_id: Identifier | None = None

    @model_validator(mode="after")
    def check_interval_and_capability(self) -> "EvaluationGrant":
        if self.starts_at >= self.expires_at:
            raise ValueError("grant validity interval is empty")
        if (self.capability == "PER_EVALUATION_ONLY") != (self.authorization_id is not None):
            raise ValueError("only a per-evaluation capability uses an authorization ID")
        return self


class AttemptIdentity(LedgerRecord):
    tenant_id: Identifier
    application_id: Identifier
    evaluation_id: Identifier
    claim_id: Identifier
    attempt_id: Identifier
    profile_id: Identifier
    configuration_version: Identifier


class BudgetSubject(LedgerRecord):
    scope: Literal["APPLICATION", "TENANT", "USER", "ORGANIZATION", "SHARED_GENERATION"]
    subject_ref: Identifier


class WindowRequirement(BudgetSubject):
    requirement_id: Identifier
    window_kind: Literal["ROLLING", "CALENDAR_DAY", "CALENDAR_WEEK", "CALENDAR_MONTH", "CUSTOM"]


class AccountingWindow(BudgetSubject):
    requirement_id: Identifier
    window_ref: Identifier
    starts_at: AwareDatetime
    ends_at: AwareDatetime

    @model_validator(mode="after")
    def check_interval(self) -> "AccountingWindow":
        if self.starts_at >= self.ends_at:
            raise ValueError("accounting window validity interval is empty")
        return self


class AuthorityTerms(LedgerRecord):
    policy_id: Identifier
    policy_version: Identifier
    subjects: tuple[BudgetSubject, ...] = Field(min_length=1)
    required_windows: tuple[WindowRequirement, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def check_subjects(self) -> "AuthorityTerms":
        subjects = {(subject.scope, subject.subject_ref) for subject in self.subjects}
        windows = {(window.scope, window.subject_ref) for window in self.required_windows}
        if (
            len(subjects) != len(self.subjects)
            or subjects != windows
            or sum(subject.scope == "APPLICATION" for subject in self.subjects) != 1
            or len({window.requirement_id for window in self.required_windows})
            != len(self.required_windows)
        ):
            raise ValueError("incomplete or duplicated accounting scope")
        return self


class PinnedEvaluation(LedgerRecord):
    scope: EvaluationScope
    request_digest: SHA256Digest
    job_id: Identifier
    routing: JudgeRoutingDecision
    profile: RegisteredJudgeProfile | None = None
    grant: EvaluationGrant | None = None
    authority_terms: AuthorityTerms | None = None

    @model_validator(mode="after")
    def check_grant_scope(self) -> "PinnedEvaluation":
        if self.grant is not None and (
            self.grant.scope != self.scope
            or self.grant.request_digest != self.request_digest
            or self.grant.job_id != self.job_id
        ):
            raise ValueError("evaluation grant does not match pinned execution")
        return self


class AttemptPlan(LedgerRecord):
    scope: EvaluationScope
    identity: AttemptIdentity
    bounds: AttemptBounds
    rendered_digest: SHA256Digest | None = None
    evidence_selection: JudgeEvidenceSelection | None = None
    authority_terms: AuthorityTerms | None = None

    @model_validator(mode="after")
    def check_scope(self) -> "AttemptPlan":
        for field in ("tenant_id", "application_id", "evaluation_id"):
            if getattr(self.scope, field) != getattr(self.identity, field):
                raise ValueError("attempt identity does not match evaluation scope")
        if (
            self.authority_terms is not None
            and BudgetSubject(scope="APPLICATION", subject_ref=self.scope.application_id)
            not in self.authority_terms.subjects
        ):
            raise ValueError("authority subjects do not match application scope")
        return self


class Admission(LedgerRecord):
    reservation_id: Identifier
    identity: AttemptIdentity
    approved_bounds: AttemptBounds
    admitted_at: AwareDatetime
    expires_at: AwareDatetime
    policy_id: Identifier | None = None
    policy_version: Identifier | None = None
    subjects: tuple[BudgetSubject, ...] = ()
    windows: tuple[AccountingWindow, ...] = ()

    @model_validator(mode="after")
    def check_interval(self) -> "Admission":
        if not timedelta(0) < self.expires_at - self.admitted_at <= timedelta(seconds=30):
            raise ValueError("admission interval exceeds 30 seconds or is empty")
        return self

    def matches(self, plan: AttemptPlan) -> bool:
        if self.identity != plan.identity or not self.approved_bounds.within(plan.bounds):
            return False
        terms = plan.authority_terms
        if terms is None:
            return (
                self.policy_id is None
                and self.policy_version is None
                and not self.subjects
                and not self.windows
            )
        windows = {
            (window.requirement_id, window.scope, window.subject_ref) for window in self.windows
        }
        requirements = {
            (item.requirement_id, item.scope, item.subject_ref) for item in terms.required_windows
        }
        return (
            (self.policy_id, self.policy_version) == (terms.policy_id, terms.policy_version)
            and len(self.subjects) == len(terms.subjects)
            and set(self.subjects) == set(terms.subjects)
            and len(self.windows) == len(windows)
            and windows == requirements
            and all(
                window.starts_at <= self.admitted_at < window.ends_at for window in self.windows
            )
        )


class DispatchPermit(LedgerRecord):
    permit_id: Identifier
    reservation_id: Identifier
    identity: AttemptIdentity
    max_dispatches: Literal[1] = 1
    issued_at: AwareDatetime
    expires_at: AwareDatetime

    @model_validator(mode="after")
    def check_interval(self) -> "DispatchPermit":
        if not timedelta(0) < self.expires_at - self.issued_at <= timedelta(seconds=10):
            raise ValueError("permit interval exceeds 10 seconds or is empty")
        return self


class SendClaim(LedgerRecord):
    transition_id: Identifier
    evaluation_id: Identifier
    attempt: AttemptIdentity
    reservation_id: Identifier
    permit_id: Identifier
    fencing_token: PositiveCount
    from_state: Literal["DISPATCH_AUTHORIZED"] = "DISPATCH_AUTHORIZED"
    to_state: Literal["SEND_CLAIMED"] = "SEND_CLAIMED"
    committed_at: AwareDatetime
    final_bounds: AttemptBounds


class AttemptState(str, Enum):
    PREPARED = "PREPARED"
    RESERVED = "RESERVED"
    DISPATCH_AUTHORIZED = "DISPATCH_AUTHORIZED"
    SEND_CLAIMED = "SEND_CLAIMED"
    CANCEL_PENDING = "CANCEL_PENDING"
    RECONCILIATION_PENDING = "RECONCILIATION_PENDING"
    SETTLED = "SETTLED"
    RELEASED = "RELEASED"


class SendState(str, Enum):
    NOT_SENT = "NOT_SENT"
    SENT = "SENT"
    UNKNOWN = "UNKNOWN"


class JudgeFinding(LedgerRecord):
    verdict: Literal[
        ClaimVerdict.SUPPORTED,
        ClaimVerdict.CONTRADICTED,
        ClaimVerdict.UNSUPPORTED,
        ClaimVerdict.INSUFFICIENT_EVIDENCE,
    ]
    evidence_ids: tuple[Identifier, ...] = Field(max_length=16)
    rationale_code: RationaleCode

    @model_validator(mode="after")
    def check_citations(self) -> "JudgeFinding":
        if len(set(self.evidence_ids)) != len(self.evidence_ids) or (
            self.verdict == ClaimVerdict.SUPPORTED and not self.evidence_ids
        ):
            raise ValueError("judgment citations are duplicated or required and missing")
        return self


class JudgeOutcome(LedgerRecord):
    completed_at: AwareDatetime
    finding: JudgeFinding | None = None
    error: (
        Literal[
            "TIMEOUT", "RATE_LIMIT", "UNAVAILABLE", "INVALID_RESPONSE", "CANCELLED", "CONFIGURATION"
        ]
        | None
    ) = None
    provider_request_id: Identifier | None = None

    @model_validator(mode="after")
    def check_outcome(self) -> "JudgeOutcome":
        if (self.finding is None) == (self.error is None):
            raise ValueError("an outcome requires either a judgment or an error")
        return self


class DeliveryReport(LedgerRecord):
    """The content-free reconciliation intent, persisted before authority I/O."""

    reconciliation_id: Identifier
    send_state: SendState
    input_tokens: Annotated[int, Field(strict=True, ge=0)] | None = None
    output_tokens: Annotated[int, Field(strict=True, ge=0)] | None = None
    reasoning_tokens: Annotated[int, Field(strict=True, ge=0)] | None = None
    cached_input_tokens: Annotated[int, Field(strict=True, ge=0)] | None = None
    total_billable_tokens: Annotated[int, Field(strict=True, ge=0)] | None = None
    cost: Cost | None = None
    outcome: JudgeOutcome | None = None

    @property
    def observed_tokens(self) -> int:
        if self.send_state == SendState.SENT and self.total_billable_tokens is not None:
            return self.total_billable_tokens
        return max(
            self.total_billable_tokens or 0, sum(value or 0 for value in self.token_components)
        )

    @property
    def token_components(self) -> tuple[int | None, ...]:
        return (
            self.input_tokens,
            self.output_tokens,
            self.reasoning_tokens,
            self.cached_input_tokens,
        )

    @property
    def has_measurement(self) -> bool:
        return any(
            value is not None
            for value in (*self.token_components, self.total_billable_tokens, self.cost)
        )

    @property
    def fully_measured(self) -> bool:
        return self.total_billable_tokens is not None and self.cost is not None

    def exceeds(self, bounds: AttemptBounds) -> bool:
        return (
            self.observed_tokens > bounds.max_billable_tokens
            or (self.input_tokens or 0) > bounds.max_input_tokens
            or (self.cached_input_tokens or 0) > bounds.max_input_tokens
            or (self.output_tokens or 0) > bounds.max_output_tokens
            or (self.reasoning_tokens or 0) > bounds.max_output_tokens
            or (
                bounds.max_cost is not None
                and self.cost is not None
                and (
                    not self.cost.comparable_to(bounds.max_cost)
                    or self.cost.amount > bounds.max_cost.amount
                )
            )
        )

    def validate_citations(self, evidence_ids: frozenset[str]) -> "DeliveryReport":
        outcome = self.outcome
        if (
            outcome is None
            or outcome.finding is None
            or evidence_ids.issuperset(outcome.finding.evidence_ids)
        ):
            return self
        return self.model_copy(
            update={
                "outcome": JudgeOutcome(
                    completed_at=outcome.completed_at,
                    error="INVALID_RESPONSE",
                    provider_request_id=outcome.provider_request_id,
                )
            }
        )

    def refines(self, prior: "DeliveryReport") -> bool:
        if (
            self.reconciliation_id == prior.reconciliation_id
            or prior.send_state == SendState.NOT_SENT
        ):
            return False
        if prior.send_state == SendState.SENT and self.send_state != SendState.SENT:
            return False
        if prior.send_state == SendState.SENT and self.outcome != prior.outcome:
            return False
        if self.send_state == SendState.NOT_SENT:
            return not prior.has_measurement
        if prior.cost is not None and (
            self.cost is None
            or not self.cost.comparable_to(prior.cost)
            or self.cost.amount < prior.cost.amount
        ):
            return False
        previous_tokens = (*prior.token_components, prior.total_billable_tokens)
        current_tokens = (*self.token_components, self.total_billable_tokens)
        return all(
            old is None or (new is not None and new >= old)
            for old, new in zip(previous_tokens, current_tokens, strict=True)
        )

    @model_validator(mode="after")
    def check_unsent(self) -> "DeliveryReport":
        if self.send_state == SendState.NOT_SENT and self.has_measurement:
            raise ValueError("a proven unsent attempt cannot have observed usage")
        if (
            self.outcome is not None
            and self.send_state != SendState.SENT
            and (self.outcome.finding is not None or self.outcome.provider_request_id is not None)
        ):
            raise ValueError("only a sent attempt can contain a judgment or provider reference")
        if (
            self.send_state == SendState.SENT
            and self.total_billable_tokens is not None
            and any(
                value is not None and value > self.total_billable_tokens
                for value in self.token_components
            )
        ):
            raise ValueError("a measured total cannot be smaller than any billable token component")
        return self


class DispatchAttempt(LedgerRecord):
    plan: AttemptPlan
    state: AttemptState
    prepared_fencing_token: PositiveCount = 1
    prepared_until: AwareDatetime | None = None
    admission: Admission | None = None
    permit: DispatchPermit | None = None
    send_claim: SendClaim | None = None
    delivery_report: DeliveryReport | None = None
    delivery_history: tuple[DeliveryReport, ...] = ()
    queued_report: DeliveryReport | None = None
    authority_acknowledged: bool = False


class DispatchRejected(Exception):
    def __init__(
        self,
        code: Literal[
            "BUDGET_EXHAUSTED",
            "CANCELLED",
            "CONFIGURATION_SUSPENDED",
            "CONFLICT",
            "EXPIRED",
            "FENCED",
        ],
    ) -> None:
        self.code = code
        super().__init__(code)

"""Policy schema models."""

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class PolicyAction(str, Enum):
    """Actions that can be taken based on policy evaluation."""

    PASS = "PASS"
    FAIL = "FAIL"
    REGENERATE = "REGENERATE"
    RETRIEVE_AGAIN = "RETRIEVE_AGAIN"
    SWITCH_MODEL = "SWITCH_MODEL"
    ASK_USER = "ASK_USER"
    BLOCK = "BLOCK"
    HUMAN_REVIEW = "HUMAN_REVIEW"


class PolicyDecisionMode(str, Enum):
    """ADR-023: whether a policy decision is advisory (recorded, not
    enforced -- every current call site) or enforced (would have blocked
    the answer at a real customer integration point). `ENFORCED` is
    reserved vocabulary with no producer yet, the same pattern this
    contract already uses for `DISPUTED`/`JUDGE_DISAGREEMENT` at G0.
    """

    ADVISORY = "ADVISORY"
    ENFORCED = "ENFORCED"


class PolicyDecision(BaseModel):
    """ADR-023's decision-provenance record: `policy-engine.md`'s "each
    decision records policy_id, version, matched rule ID, inputs used,
    action, timestamp and whether it is advisory or enforced." Additive
    alongside the pre-existing flat `VerificationResult.policy_action`/
    `policy_version` fields, which remain unchanged for backward
    compatibility.
    """

    model_config = ConfigDict(frozen=True)

    policy_id: str = Field(
        ...,
        description="The policy actually evaluated against (never null -- "
        "PolicyEngine always resolves some policy, 'default' included)",
    )
    policy_version: str = Field(..., description="Version of the policy actually evaluated against")
    matched_rule_id: str = Field(
        ..., description="Stable identifier for which PolicyEngine code path produced `action`"
    )
    action: PolicyAction = Field(..., description="The policy action this decision selected")
    inputs_used: list[str] = Field(
        ...,
        description=(
            "Sorted, deduplicated bounded tokens the engine actually inspected: "
            "VERDICT, SCORE:<dimension>, CITATIONS_PRESENT, VIOLATION:<code>. "
            "Identifiers and booleans only -- never score values, messages, or content."
        ),
    )
    decided_at: datetime = Field(..., description="When PolicyEngine returned this decision")
    mode: PolicyDecisionMode = Field(
        default=PolicyDecisionMode.ADVISORY,
        description="ADVISORY (every current producer) or ENFORCED (reserved, unproduced)",
    )


class CaptureMode(str, Enum):
    """ADR-008's persistence-time content-governance control (G5/REL-11's
    baseline scope, `core.governance.apply_capture_mode`): whether a
    persisted `VerificationResult`'s claim text, rationale and violation
    messages are written raw, redacted, or not written at all.

    `NONE` and `METADATA_ONLY` are treated identically by `core.governance`'s
    own pass -- both "never write raw content" (ADR-008); ADR-024's
    InteractionStore (`core.interaction_storage`/`core.interaction_governance`)
    is the one place that does distinguish a fully disabled telemetry tier
    from a metadata-only one, since its content-bearing fields are gated
    structurally by `contracts/v0.1`'s `InteractionSnapshot` schema on
    exactly that distinction. `REDACTED` writes only after the relevant
    redaction step (`core.governance`'s for `VerificationResult`,
    `core.interaction_governance`'s for `InteractionSnapshot`). `FULL`
    persists raw content -- choosing it here *is* ADR-008's required
    "explicit tenant opt-in," since no separate authorization mechanism
    exists yet for `VerificationResult`'s own capture pass (ADR-024 adds
    one specifically for InteractionStore writes; see
    `resolve_effective_interaction_capture_mode` below).
    """

    NONE = "NONE"
    METADATA_ONLY = "METADATA_ONLY"
    REDACTED = "REDACTED"
    FULL = "FULL"


class CapturePolicy(BaseModel):
    """Content-governance configuration for one policy (ADR-008: "tenant-
    scoped... capture controls"). `METADATA_ONLY` is the default -- ADR-014:
    "FactLama's own recommended metadata-only default."
    """

    mode: CaptureMode = Field(
        default=CaptureMode.METADATA_ONLY,
        description="Persistence-time capture control (ADR-008); does not affect the immediate "
        "response, only what a worker persists (CONTRACTS.md).",
    )


_CAPTURE_MODE_RESTRICTIVENESS: dict[CaptureMode, int] = {
    CaptureMode.NONE: 0,
    CaptureMode.METADATA_ONLY: 1,
    CaptureMode.REDACTED: 2,
    CaptureMode.FULL: 3,
}
"""ADR-024: a total order over `CaptureMode`'s content-richness, used only
by `resolve_effective_interaction_capture_mode` below -- `core.governance`'s
own `VerificationResult` capture pass has no equivalent intersection today
and is unaffected by this ordering existing."""


def resolve_effective_interaction_capture_mode(
    *, requested: CaptureMode, tenant_grant: CaptureMode
) -> CaptureMode:
    """ADR-024 Phase 2: mirrors `resolve_effective_execution_storage_mode`'s
    exact reasoning (ADR-020 section 1/A3 of its 2026-10-14 review) for
    InteractionStore writes -- "a client request can narrow permissions but
    cannot grant itself storage rights." The effective mode is the LESS
    content-rich of `requested` and `tenant_grant` (never more than either
    alone would allow): a tenant granted only `METADATA_ONLY` cannot have an
    InteractionStore write actually persist content just because one
    request's `policy.interaction_store.mode` (not yet a wire field; see
    `core.interaction_storage`'s caller) asks for `FULL`, and a request
    that itself asks for something less rich than its tenant's grant gets
    exactly what it asked for, not upgraded to the grant's ceiling.

    Both enforcement points for InteractionStore writes should call this
    with the same two values rather than each re-deriving the intersection
    independently, the same discipline `resolve_effective_execution_storage_mode`
    already established for ADR-020.
    """
    return min(requested, tenant_grant, key=lambda mode: _CAPTURE_MODE_RESTRICTIVENESS[mode])


class ExecutionStorageMode(str, Enum):
    """ADR-020: whether FactLama may persist recoverable execution inputs at
    all, independent of `CaptureMode` (which governs what a *result*
    retains, not whether a job's own *input* may be durably stored).

    `NO_PERSISTENCE` (the default) means no recoverable input content,
    plaintext or ciphertext, is written to FactLama-managed persistent
    storage -- durable async submission is rejected outright, since there is
    no way to honor this guarantee for an input FactLama would otherwise
    need to persist to dispatch it later. `DURABLE_ENCRYPTED` requires
    explicit *tenant* authorization, resolved from trusted authenticated
    context (`schemas.tenancy.TenantContext.execution_storage_grant`), not
    merely selected here -- unlike `CaptureMode.FULL`, a request choosing
    this value alone does not authorize it (A3 of the 2026-10-14 ADR-020
    review: an earlier pass treated the request's own selection as
    sufficient, letting any authenticated caller grant itself durable
    storage by changing its own request body). See
    `resolve_effective_execution_storage_mode` below -- the request can
    only ever narrow what the tenant was actually granted, never widen it.
    Combining `capture.mode=METADATA_ONLY` with
    `execution_storage.mode=DURABLE_ENCRYPTED` is a real, disclosed state --
    metadata-only *results* with temporarily protected *inputs* -- never
    advertised as zero content retention.
    """

    NO_PERSISTENCE = "NO_PERSISTENCE"
    DURABLE_ENCRYPTED = "DURABLE_ENCRYPTED"


def resolve_effective_execution_storage_mode(
    *, requested: "ExecutionStorageMode", tenant_grant: "ExecutionStorageMode"
) -> "ExecutionStorageMode":
    """ADR-020 section 1: "A client request can narrow permissions but
    cannot grant itself storage rights." The effective mode is
    `DURABLE_ENCRYPTED` only when the request asks for it *and* the
    tenant's own trusted grant (never the request) authorizes it; every
    other combination -- including a granted tenant whose request itself
    only asks for `NO_PERSISTENCE` -- resolves to the safe `NO_PERSISTENCE`
    default. Both enforcement points (`api/app.py`,
    `storage/postgres/backend.py`) call this with the same two values
    rather than each re-deriving the intersection independently.
    """
    if (
        requested == ExecutionStorageMode.DURABLE_ENCRYPTED
        and tenant_grant == ExecutionStorageMode.DURABLE_ENCRYPTED
    ):
        return ExecutionStorageMode.DURABLE_ENCRYPTED
    return ExecutionStorageMode.NO_PERSISTENCE


class ExecutionStoragePolicy(BaseModel):
    """ADR-020's execution-input storage control. `NO_PERSISTENCE` is the
    default -- the safe baseline that preserves ADR-008's original promise
    for execution inputs, not just results.
    """

    mode: ExecutionStorageMode = Field(
        default=ExecutionStorageMode.NO_PERSISTENCE,
        description="Whether durable async execution may persist recoverable inputs "
        "(ADR-020); independent of capture.mode, which governs results/telemetry.",
    )


class InteractionStorePolicy(BaseModel):
    """ADR-024 Phase 3: a request's own "ask" for InteractionStore content
    capture -- the `requested` half of `resolve_effective_interaction_capture_mode`,
    intersected there against `TenantContext.interaction_store_capture_grant`
    (the trusted ceiling, never this field alone). Mirrors
    `ExecutionStoragePolicy` exactly: independent of `capture.mode`, which
    governs `VerificationResult`/telemetry persistence, not InteractionStore
    writes. `METADATA_ONLY` is the safe default -- a request that never sets
    this field asks for no InteractionStore content, same as it already gets
    for `capture.mode`.
    """

    mode: CaptureMode = Field(
        default=CaptureMode.METADATA_ONLY,
        description="Requested InteractionStore capture mode (ADR-024 Phase 3); "
        "intersected against the tenant's own interaction_store_capture_grant, "
        "independent of capture.mode.",
    )


class GroundingPolicy(BaseModel):
    """Policy for groundedness requirements."""

    minimum: float | None = Field(None, ge=0.0, le=1.0, description="Minimum groundedness score")
    required: bool | None = Field(None, description="Whether groundedness is required")


class HallucinationPolicy(BaseModel):
    """Policy for hallucination risk."""

    maximum: float | None = Field(
        None, ge=0.0, le=1.0, description="Maximum allowed hallucination risk"
    )


class ScopePolicy(BaseModel):
    """Policy for scope compliance."""

    enabled: bool = Field(default=True, description="Whether scope checking is enabled")
    allowed: list[str] = Field(default_factory=list, description="Allowed scope domains")
    forbidden: list[str] = Field(default_factory=list, description="Forbidden scope domains")


class CitationPolicy(BaseModel):
    """Policy for citation requirements."""

    required: bool = Field(default=False, description="Whether citations are required")
    minimum_support: float | None = Field(
        None, ge=0.0, le=1.0, description="Minimum citation support score"
    )


class InstructionPolicy(BaseModel):
    """Policy for instruction adherence."""

    minimum: float | None = Field(None, ge=0.0, le=1.0, description="Minimum adherence score")
    critical_only: bool = Field(default=False, description="Only evaluate critical instructions")


class ToolPolicy(BaseModel):
    """Policy for tool correctness."""

    minimum: float | None = Field(
        None, ge=0.0, le=1.0, description="Minimum tool correctness score"
    )
    fail_on_error: bool = Field(default=True, description="Fail if any tool execution errored")


class ActionPolicy(BaseModel):
    """Policy for actions on failures."""

    on_failure: PolicyAction = Field(
        default=PolicyAction.FAIL, description="Action on verification failure"
    )
    on_partial: PolicyAction = Field(
        default=PolicyAction.PASS, description="Action on partial verification"
    )
    on_abstain: PolicyAction = Field(
        default=PolicyAction.HUMAN_REVIEW, description="Action when abstaining"
    )
    escalate_risk_tiers: list[str] = Field(
        default_factory=list,
        description=(
            "EPIC-08 risk/cost routing: tenant-named risk-tier values (e.g. "
            "'HIGH') that force at least HUMAN_REVIEW even when the verdict-"
            "to-action mapping would otherwise select PASS. Never downgrades "
            "a stricter action a tenant's own on_failure/on_partial/on_abstain "
            "config already selected."
        ),
    )


class Policy(BaseModel):
    """Complete policy configuration for verification."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(..., description="Policy identifier")
    tenant_id: str = Field(default="default", description="Tenant identifier for policy scoping")
    version: str = Field(default="0.1", description="Policy schema version")
    grounding: GroundingPolicy = Field(default_factory=GroundingPolicy)
    hallucination: HallucinationPolicy = Field(default_factory=HallucinationPolicy)
    scope: ScopePolicy = Field(default_factory=ScopePolicy)
    citations: CitationPolicy = Field(default_factory=CitationPolicy)
    instructions: InstructionPolicy = Field(default_factory=InstructionPolicy)
    tools: ToolPolicy = Field(default_factory=ToolPolicy)
    actions: ActionPolicy = Field(default_factory=ActionPolicy)
    required_provider_compliance: list[str] = Field(
        default_factory=list,
        description=(
            "Compliance tags the dispatched JudgeProvider must declare (see "
            "JudgeProvider.compliance_tags). Empty means no constraint. A "
            "provider missing a required tag is never dispatched -- the "
            "request abstains with NO_COMPLIANT_PROVIDER instead."
        ),
    )
    capture: CapturePolicy = Field(default_factory=CapturePolicy)
    execution_storage: ExecutionStoragePolicy = Field(default_factory=ExecutionStoragePolicy)
    interaction_store: InteractionStorePolicy = Field(default_factory=InteractionStorePolicy)
    risk_tier: str | None = Field(
        None,
        description=(
            "EPIC-08 risk/cost routing: a tenant-assigned risk classification "
            "for this evaluation (e.g. 'HIGH'), free-form and tenant-defined. "
            "Compared against actions.escalate_risk_tiers to decide whether "
            "this decision must be escalated beyond PASS."
        ),
    )
    metadata: dict[str, Any] = Field(default_factory=dict, description="Additional policy metadata")

    def to_dict(self) -> dict[str, Any]:
        """Convert policy to dictionary representation."""
        return self.model_dump()

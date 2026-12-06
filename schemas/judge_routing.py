"""ADR-026 request controls and judge-stage result metadata."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ConfigurationReference = Annotated[
    str, Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
]
ProfileError = Literal["PROFILE_INVALID", "PROFILE_DISALLOWED", "PROFILE_UNAVAILABLE"]
JudgeTrigger = Literal["FORCED", "ESCALATED"]
JudgeCoverage = Literal["NOT_REQUIRED", "COMPLETE", "INCOMPLETE"]
JudgeRoutingMode = Literal["DETERMINISTIC_ONLY", "ESCALATE_ON_FINDING", "FORCE_LLM"]
Count = Annotated[int, Field(strict=True, ge=0)]
MAX_JUDGE_EVIDENCE = 16
MAX_JUDGE_EVIDENCE_TEXT = 16384
MAX_JUDGE_CLAIM = 8192
MAX_JUDGE_QUESTION = 4096
EVIDENCE_SELECTION_VERSION = "baseline-first-v1"


class JudgeInputEnvelopeExceeded(ValueError):
    """The text judge cannot represent the approved input without truncation."""


def judge_input_exceeds_envelope(
    claim: str, question: str | None, evidence: tuple[str, ...]
) -> bool:
    return (
        len(claim) > MAX_JUDGE_CLAIM
        or (question is not None and len(question) > MAX_JUDGE_QUESTION)
        or len(evidence) > MAX_JUDGE_EVIDENCE
        or any(len(content) > MAX_JUDGE_EVIDENCE_TEXT for content in evidence)
    )


class JudgeRoutingRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class JudgeProfileIdentity(JudgeRoutingRecord):
    profile_id: ConfigurationReference
    configuration_version: ConfigurationReference


class JudgeEvidenceSelection(JudgeRoutingRecord):
    version: ConfigurationReference
    evidence_ids: tuple[Annotated[str, Field(min_length=1, max_length=128)], ...] = Field(
        min_length=1, max_length=MAX_JUDGE_EVIDENCE
    )

    @model_validator(mode="after")
    def check_unique(self) -> "JudgeEvidenceSelection":
        if len(set(self.evidence_ids)) != len(self.evidence_ids):
            raise ValueError("judge evidence selection requires unique IDs")
        return self


class JudgeProfileRequest(JudgeProfileIdentity):
    credential_ref: ConfigurationReference


class JudgeProfileSelection(JudgeRoutingRecord):
    source: Literal["APPLICATION", "RELIABILITY_DEFAULT", "NONE"]
    profile: JudgeProfileIdentity | None = None
    error: ProfileError | None = None


class JudgeRoutingDecision(JudgeRoutingRecord):
    mode: JudgeRoutingMode
    reason: Literal[
        "POLICY_DEFAULT",
        "REQUEST_DISABLED",
        "APPLICATION_DISABLED",
        "OPERATOR_DISABLED",
        "FORCE_NOT_AUTHORIZED",
        "NO_APPROVED_ROUTE",
        "PROFILE_SELECTION_FAILED",
        "FORCE_AUTHORIZED",
    ]
    profile_selection: JudgeProfileSelection | None = None


class JudgeSummary(JudgeRoutingRecord):
    mode: JudgeRoutingMode
    coverage: JudgeCoverage
    judged: Count
    unavailable: Count
    failed: Count
    uncertain: Count
    budget_exhausted: Count


class OpenAIJudgeOptions(JudgeRoutingRecord):
    response_mode: Literal["JSON_SCHEMA"]
    reasoning_effort: Literal["none", "minimal", "low", "medium", "high", "xhigh"] | None = None


class AnthropicJudgeOptions(JudgeRoutingRecord):
    response_mode: Literal["TOOL_RESULT"]
    thinking_budget_tokens: Annotated[int, Field(strict=True, ge=1024, le=8191)] | None = None


class GoogleJudgeOptions(JudgeRoutingRecord):
    response_mode: Literal["JSON_SCHEMA"]
    thinking_budget_tokens: Annotated[int, Field(strict=True, ge=0, le=8191)] | None = None


class ApprovedJudgeProfile(JudgeProfileRequest):
    schema_version: str = "0.1"
    protocol_version: Literal["1.0"] = "1.0"
    tenant_id: Annotated[str, Field(min_length=1, max_length=128)]
    project_id: Annotated[str, Field(min_length=1, max_length=128)]
    application_id: Annotated[str, Field(min_length=1, max_length=128)]
    model_id: ConfigurationReference
    prompt_version: ConfigurationReference
    verdict_schema_version: ConfigurationReference
    qualification_status: Literal["QUALIFIED", "PROVISIONAL", "UNQUALIFIED"]
    max_output_tokens: Annotated[int, Field(strict=True, ge=1, le=8192)]
    deadline_ms: Annotated[int, Field(strict=True, ge=1, le=120000)]


class OpenAIJudgeProfile(ApprovedJudgeProfile):
    provider_id: Literal["openai"]
    endpoint_profile: Literal["OPENAI_RESPONSES"]
    options: OpenAIJudgeOptions


class AnthropicJudgeProfile(ApprovedJudgeProfile):
    provider_id: Literal["anthropic"]
    endpoint_profile: Literal["ANTHROPIC_MESSAGES"]
    options: AnthropicJudgeOptions

    @model_validator(mode="after")
    def check_thinking_budget(self) -> "AnthropicJudgeProfile":
        if (
            self.options.thinking_budget_tokens is not None
            and self.options.thinking_budget_tokens >= self.max_output_tokens
        ):
            raise ValueError("thinking budget must be below the output limit")
        return self


class GoogleJudgeProfile(ApprovedJudgeProfile):
    provider_id: Literal["google"]
    endpoint_profile: Literal["GOOGLE_GEMINI_API"]
    options: GoogleJudgeOptions

    @model_validator(mode="after")
    def check_thinking_budget(self) -> "GoogleJudgeProfile":
        if (
            self.options.thinking_budget_tokens is not None
            and self.options.thinking_budget_tokens >= self.max_output_tokens
        ):
            raise ValueError("thinking budget must be below the output limit")
        return self


RegisteredJudgeProfile = Annotated[
    OpenAIJudgeProfile | AnthropicJudgeProfile | GoogleJudgeProfile,
    Field(discriminator="provider_id"),
]

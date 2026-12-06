"""Resolve ADR-026's routing policy using only trusted application configuration."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from pydantic import ValidationError

from schemas.judge_routing import (
    JudgeProfileIdentity,
    JudgeProfileRequest,
    JudgeProfileSelection,
    JudgeRoutingDecision,
    ProfileError,
    RegisteredJudgeProfile,
)
from schemas.tenancy import TenantContext
from schemas.verification import VerificationRequest


@dataclass(frozen=True)
class ApplicationJudgePolicy:
    enabled: bool = False
    escalation: bool = False
    allow_force: bool = False


@dataclass(frozen=True)
class JudgeRegistration:
    profile: RegisteredJudgeProfile
    state: Literal["APPROVED", "DISALLOWED", "UNAVAILABLE"] = "APPROVED"


@dataclass(frozen=True)
class JudgeRoute:
    decision: JudgeRoutingDecision
    profile: RegisteredJudgeProfile | None = None


class JudgeRouter:
    def __init__(
        self,
        registrations: Iterable[JudgeRegistration],
        *,
        enabled: bool = False,
        default_profile: JudgeProfileRequest | None = None,
    ) -> None:
        self._enabled = enabled
        self._default = default_profile
        self._registry: dict[tuple[str, str, str, str, str], JudgeRegistration] = {}
        for registration in registrations:
            row = registration.profile
            key = (
                row.tenant_id,
                row.project_id,
                row.application_id,
                row.profile_id,
                row.configuration_version,
            )
            if key in self._registry:
                raise ValueError("duplicate scoped judge profile revision")
            self._registry[key] = registration

    @property
    def enabled(self) -> bool:
        return self._enabled

    def still_eligible(self, route: JudgeRoute, policy: ApplicationJudgePolicy) -> bool:
        profile = route.profile
        if not self._enabled or not policy.enabled or profile is None:
            return False
        if route.decision.mode == "FORCE_LLM" and not policy.allow_force:
            return False
        if route.decision.mode == "ESCALATE_ON_FINDING" and not policy.escalation:
            return False
        registered = self._registry.get(
            (
                profile.tenant_id,
                profile.project_id,
                profile.application_id,
                profile.profile_id,
                profile.configuration_version,
            )
        )
        return (
            registered is not None
            and registered.state == "APPROVED"
            and registered.profile == profile
        )

    def resolve(
        self,
        tenant: TenantContext,
        request: VerificationRequest,
        policy: ApplicationJudgePolicy,
    ) -> JudgeRoute:
        if request.disable_judge_call:
            return JudgeRoute(
                JudgeRoutingDecision(mode="DETERMINISTIC_ONLY", reason="REQUEST_DISABLED")
            )
        if not self._enabled:
            return JudgeRoute(
                JudgeRoutingDecision(mode="DETERMINISTIC_ONLY", reason="OPERATOR_DISABLED")
            )
        if not policy.enabled:
            return JudgeRoute(
                JudgeRoutingDecision(mode="DETERMINISTIC_ONLY", reason="APPLICATION_DISABLED")
            )
        force = request.force_judge_call is True
        if force and not policy.allow_force:
            return JudgeRoute(
                JudgeRoutingDecision(mode="DETERMINISTIC_ONLY", reason="FORCE_NOT_AUTHORIZED")
            )
        if not force and not policy.escalation:
            return JudgeRoute(
                JudgeRoutingDecision(mode="DETERMINISTIC_ONLY", reason="POLICY_DEFAULT")
            )

        ref = request.judge_profile if request.judge_profile is not None else self._default
        if ref is None:
            if force:
                return JudgeRoute(
                    JudgeRoutingDecision(
                        mode="FORCE_LLM",
                        reason="FORCE_AUTHORIZED",
                        profile_selection=JudgeProfileSelection(
                            source="NONE", error="PROFILE_UNAVAILABLE"
                        ),
                    )
                )
            return JudgeRoute(
                JudgeRoutingDecision(mode="DETERMINISTIC_ONLY", reason="NO_APPROVED_ROUTE")
            )
        source: Literal["APPLICATION", "RELIABILITY_DEFAULT"] = (
            "APPLICATION" if request.judge_profile is not None else "RELIABILITY_DEFAULT"
        )
        row = self._registry.get(
            (
                tenant.tenant_id,
                request.project_id,
                request.application_id,
                ref.profile_id,
                ref.configuration_version,
            )
        )
        error: ProfileError | None = None
        if row is None or not tenant.authorizes(request.project_id, request.application_id):
            error = "PROFILE_INVALID"
        elif (
            row.profile.credential_ref != ref.credential_ref
            or row.state == "DISALLOWED"
            or (source == "RELIABILITY_DEFAULT" and row.profile.qualification_status != "QUALIFIED")
        ):
            error = "PROFILE_DISALLOWED"
        elif row.state == "UNAVAILABLE":
            error = "PROFILE_UNAVAILABLE"
        if error is not None or row is None:
            return JudgeRoute(
                JudgeRoutingDecision(
                    mode="FORCE_LLM" if force else "DETERMINISTIC_ONLY",
                    reason="FORCE_AUTHORIZED" if force else "PROFILE_SELECTION_FAILED",
                    profile_selection=JudgeProfileSelection(
                        source=source, error=error or "PROFILE_INVALID"
                    ),
                )
            )
        return JudgeRoute(
            JudgeRoutingDecision(
                mode="FORCE_LLM" if force else "ESCALATE_ON_FINDING",
                reason="FORCE_AUTHORIZED" if force else "POLICY_DEFAULT",
                profile_selection=JudgeProfileSelection(
                    source=source,
                    profile=JudgeProfileIdentity(
                        profile_id=ref.profile_id,
                        configuration_version=ref.configuration_version,
                    ),
                ),
            ),
            profile=row.profile,
        )


def parse_profile_environment(value: str | None) -> JudgeProfileRequest | None:
    """Read one registered reference. An explicit empty or invalid value fails startup."""
    if value is None:
        return None
    try:
        return JudgeProfileRequest.model_validate_json(value)
    except ValidationError:
        raise ValueError(
            "judge profile configuration must be a complete registered profile reference"
        ) from None

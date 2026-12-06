"""Trusted deployment assembly for metered verification.

The ordinary API and worker do not call this factory unless an operator wires
in a release-approved configuration and the required trust ports.
"""

import asyncio
import json
import os
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, SecretStr

from core.judge_dispatch import DispatchLedger, JudgeDispatchCoordinator, UnavailableReason
from core.judge_routing import (
    ApplicationJudgePolicy,
    JudgeRegistration,
    JudgeRouter,
    parse_profile_environment,
)
from core.selective_verification import (
    ApplicationDispatchContext,
    EvaluationExecution,
    SelectiveVerifier,
)
from judges.budget_authority import AuthorityRegistration, RegisteredBudgetAuthorityClient
from judges.metered_adapter import (
    BoundAuthority,
    CredentialSource,
    EgressPolicy,
    MeteredTextJudge,
    OneShotTransport,
    ProfileEligibility,
    UsagePricing,
)
from schemas.judge_routing import RegisteredJudgeProfile
from schemas.tenancy import JudgeBudgetPrincipal
from storage.judge_dispatch import (
    AuthorityTerms,
    EvaluationCaps,
    EvaluationGrant,
    EvaluationScope,
    SHA256Digest,
)

_Principal = tuple[str, str, str]


@dataclass(frozen=True)
class RegisteredApplication:
    tenant_id: str
    project_id: str
    application_id: str
    routing: ApplicationJudgePolicy
    policy_id: str
    policy_version: str
    capability: Literal["AGGREGATE_AUTHORITY", "PER_EVALUATION_ONLY"]
    max_grant_seconds: int
    caps: EvaluationCaps
    authority_terms: AuthorityTerms | None = None
    resolve_principal_terms: bool = False

    def __post_init__(self) -> None:
        terms = self.authority_terms
        if (self.capability == "AGGREGATE_AUTHORITY") != (
            terms is not None or self.resolve_principal_terms
        ):
            raise ValueError("the registered capability must explicitly bind its authority terms")
        if terms is not None and (
            self.resolve_principal_terms
            or any(subject.scope in ("USER", "ORGANIZATION") for subject in terms.subjects)
        ):
            raise ValueError(
                "user and organization terms require resolution for an authenticated principal"
            )
        if terms is not None and (terms.policy_id, terms.policy_version) != (
            self.policy_id,
            self.policy_version,
        ):
            raise ValueError("authority and application policy revisions differ")
        if terms is not None and not any(
            subject.scope == "APPLICATION" and subject.subject_ref == self.application_id
            for subject in terms.subjects
        ):
            raise ValueError("authority terms must cover the registered application")
        if self.max_grant_seconds < 1:
            raise ValueError("invalid evaluation authorization lifetime")
        if not all(
            (
                self.tenant_id,
                self.project_id,
                self.application_id,
                self.policy_id,
                self.policy_version,
            )
        ):
            raise ValueError("application registration requires a scoped policy revision")

    @property
    def principal(self) -> _Principal:
        return self.tenant_id, self.project_id, self.application_id


GrantIssuer = Callable[
    [RegisteredApplication, EvaluationScope, str, EvaluationExecution],
    Awaitable[EvaluationGrant | None],
]
AuthorityCredentials = Callable[[str, str, str], Awaitable[SecretStr | None]]
PrincipalTermsResolver = Callable[
    [RegisteredApplication, EvaluationScope, JudgeBudgetPrincipal], Awaitable[AuthorityTerms | None]
]


class ProfileReleaseApproval(BaseModel):
    """Content-free reference to independently accepted qualification evidence."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    profile_digest: SHA256Digest
    evidence_digest: SHA256Digest
    expires_at: AwareDatetime


def profile_digest(profile: RegisteredJudgeProfile) -> str:
    data = profile.model_dump(mode="json", exclude_none=True)
    return sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class DeploymentPorts:
    egress: EgressPolicy
    hard_bounds: BoundAuthority
    eligibility: ProfileEligibility
    provider_credentials: CredentialSource
    usage_pricing: UsagePricing
    authority_credentials: AuthorityCredentials
    issue_evaluation_grant: GrantIssuer | None = None
    resolve_principal_terms: PrincipalTermsResolver | None = None
    provider_transport: OneShotTransport | None = None


class RegisteredApplications:
    def __init__(
        self,
        applications: Sequence[RegisteredApplication],
        grant_issuer: GrantIssuer | None,
        principal_terms_resolver: PrincipalTermsResolver | None = None,
    ):
        self._rows = {entry.principal: entry for entry in applications}
        if len(self._rows) != len(applications):
            raise ValueError("duplicate scoped judge application registration")
        self._grant_issuer = grant_issuer
        self._principal_terms_resolver = principal_terms_resolver
        if principal_terms_resolver is None and any(
            entry.routing.enabled and entry.resolve_principal_terms for entry in applications
        ):
            raise ValueError(
                "a principal-scoped application requires an authenticated terms resolver"
            )

    async def resolve(
        self,
        scope: EvaluationScope,
        request_digest: str,
        execution: EvaluationExecution,
        *,
        issue_grant: bool,
    ) -> ApplicationDispatchContext:
        row = self._rows.get((scope.tenant_id, scope.project_id, scope.application_id))
        if row is None or not row.routing.enabled:
            return ApplicationDispatchContext()
        if not issue_grant:
            return ApplicationDispatchContext(policy=row.routing)
        now = datetime.now(timezone.utc)
        deadline = now + timedelta(seconds=row.max_grant_seconds)
        if execution.deadline is not None:
            deadline = min(deadline, execution.deadline)
        if deadline <= now:
            return ApplicationDispatchContext(policy=row.routing)
        grant: EvaluationGrant | None
        terms = row.authority_terms
        if row.capability == "AGGREGATE_AUTHORITY":
            if row.resolve_principal_terms:
                principal = execution.budget_principal
                if principal is None or self._principal_terms_resolver is None:
                    return ApplicationDispatchContext(
                        policy=row.routing, unavailable="AUTHORIZATION_DENIED"
                    )
                try:
                    terms = await self._principal_terms_resolver(row, scope, principal)
                except (asyncio.TimeoutError, OSError):
                    return ApplicationDispatchContext(
                        policy=row.routing, unavailable="BUDGET_AUTHORITY_UNAVAILABLE"
                    )
                if terms is None or not _terms_match(row, terms):
                    return ApplicationDispatchContext(
                        policy=row.routing, unavailable="AUTHORIZATION_DENIED"
                    )
                now = datetime.now(timezone.utc)
                if now >= deadline:
                    return ApplicationDispatchContext(policy=row.routing, unavailable="CANCELLED")
            grant = EvaluationGrant(
                scope=scope,
                capability=row.capability,
                policy_id=row.policy_id,
                policy_version=row.policy_version,
                request_digest=request_digest,
                job_id=execution.job_id,
                starts_at=now,
                expires_at=deadline,
                caps=row.caps,
            )
        else:
            grant = (
                await self._grant_issuer(row, scope, request_digest, execution)
                if self._grant_issuer is not None
                else None
            )
            if grant is not None and not _valid_grant(
                grant,
                row,
                scope,
                request_digest,
                execution.job_id,
                datetime.now(timezone.utc),
                deadline,
            ):
                grant = None
        return ApplicationDispatchContext(policy=row.routing, grant=grant, authority_terms=terms)


def _terms_match(row: RegisteredApplication, terms: AuthorityTerms) -> bool:
    return (terms.policy_id, terms.policy_version) == (row.policy_id, row.policy_version) and any(
        subject.scope == "APPLICATION" and subject.subject_ref == row.application_id
        for subject in terms.subjects
    )


def _valid_grant(
    grant: EvaluationGrant,
    row: RegisteredApplication,
    scope: EvaluationScope,
    digest: str,
    job_id: str | None,
    now: datetime,
    deadline: datetime,
) -> bool:
    granted_cost = grant.caps.max_cost
    registered_cost = row.caps.max_cost
    return (
        grant.scope == scope
        and grant.request_digest == digest
        and grant.job_id == job_id
        and (grant.capability, grant.policy_id, grant.policy_version)
        == (row.capability, row.policy_id, row.policy_version)
        and grant.starts_at <= now < grant.expires_at <= deadline
        and grant.caps.max_judge_requests <= row.caps.max_judge_requests
        and grant.caps.max_billable_tokens <= row.caps.max_billable_tokens
        and (
            registered_cost is None
            or (
                granted_cost is not None
                and granted_cost.comparable_to(registered_cost)
                and granted_cost.amount <= registered_cost.amount
            )
        )
    )


def build_metered_verifier(
    ledger: DispatchLedger,
    *,
    profiles: Sequence[JudgeRegistration],
    applications: Sequence[RegisteredApplication],
    approvals: Sequence[ProfileReleaseApproval],
    authorities: Mapping[tuple[str, str], AuthorityRegistration],
    ports: DeploymentPorts,
) -> SelectiveVerifier:
    """Assemble both production entrypoints from trusted deployment registrations."""
    approved = {record.profile_digest: record for record in approvals}
    if len(approved) != len(approvals):
        raise ValueError("duplicate judge release approval")
    startup = datetime.now(timezone.utc)
    allowed_profiles = [
        profile
        for profile in profiles
        if profile.state == "APPROVED"
        and (proof := approved.get(profile_digest(profile.profile))) is not None
        and startup < proof.expires_at
    ]
    if not allowed_profiles:
        raise ValueError("metered deployment requires current approval for an exact judge profile")
    registered_profiles = [
        entry
        if entry.state != "APPROVED" or entry in allowed_profiles
        else JudgeRegistration(entry.profile, "DISALLOWED")
        for entry in profiles
    ]
    if any(
        entry.routing.enabled
        and entry.capability == "AGGREGATE_AUTHORITY"
        and (entry.tenant_id, entry.application_id) not in authorities
        for entry in applications
    ):
        raise ValueError("an aggregate-required application is missing its authority registration")
    if ports.issue_evaluation_grant is None and any(
        entry.routing.enabled and entry.capability == "PER_EVALUATION_ONLY"
        for entry in applications
    ):
        raise ValueError("a per-evaluation application requires an authenticated grant issuer")
    default = parse_profile_environment(
        os.environ.get("FACTLAMA_RELIABILITY_DEFAULT_JUDGE_PROFILE")
    )

    async def check_eligibility(
        scope: EvaluationScope, profile: RegisteredJudgeProfile
    ) -> UnavailableReason | None:
        approval = approved.get(profile_digest(profile))
        if approval is None or approval.expires_at <= datetime.now(timezone.utc):
            return "PROVIDER_INELIGIBLE"
        return await ports.eligibility(scope, profile)

    return SelectiveVerifier(
        JudgeRouter(registered_profiles, enabled=True, default_profile=default),
        configuration=RegisteredApplications(
            applications, ports.issue_evaluation_grant, ports.resolve_principal_terms
        ),
        coordinator=JudgeDispatchCoordinator(
            ledger,
            RegisteredBudgetAuthorityClient(authorities, ports.authority_credentials)
            if authorities
            else None,
        ),
        adapter=MeteredTextJudge(
            egress=ports.egress,
            hard_bounds=ports.hard_bounds,
            eligibility=check_eligibility,
            credential=ports.provider_credentials,
            pricing=ports.usage_pricing,
            transport=ports.provider_transport,
        ),
    )

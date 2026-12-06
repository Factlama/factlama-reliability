"""Scoring engine for verification metrics.

Implements Reliability's v0.1 scoring specification (scoring.md): groundedness,
hallucination_risk and contradiction_risk are claim-ratio ("count(...) /
count(applicable claims)") measures with no invented partial credit. Every
other dimension is UNAVAILABLE until an evaluator and method version
explicitly supply an accepted formula for it -- there is no weighted
composite "reliability" score in CONTRACTS.md; the aggregate verdict is
computed independently by `determine_verdict()` from claim verdicts alone.
"""

import hashlib
from collections.abc import Callable

from schemas.claims import ClaimVerdict, ClaimVerification
from schemas.verification import (
    AbstentionReason,
    Attempt,
    AttemptOutcome,
    DisputeReason,
    OverallVerdict,
    ResultStatus,
    ScoreStatus,
    ScoreValue,
)

NONE_CALIBRATION_CLASS = "NONE"

CLAIM_DERIVED_SCORES = ("groundedness", "hallucination_risk", "contradiction_risk")
"""The dimensions `ScoringEngine._claim_ratio_score` derives from claim
verdicts, so they are only as calibrated as the evaluator that produced
those verdicts. `citation_support` and `tool_correctness` are measured
independently of any evaluator (`_structural_score`) and the remaining
dimensions are always UNAVAILABLE, so neither is affected by an evaluator
having nothing to attribute."""


def contributing_attempts(
    claim_verifications: list[ClaimVerification],
    attempts: list[Attempt],
    deterministic_attempts: list[Attempt] | None = None,
) -> list[Attempt]:
    """The completed attempts that supplied the final claim findings.

    ADR-026 review finding 4: a staged result reserves
    `provenance.attempts` for LLM dispatches (what budget reconciliation
    counts), so the baseline attempt that actually produced an unjudged
    claim's finding lives in `provenance.deterministic_attempts`. Both
    collections are candidates here; which one supplied a given claim is
    read off that claim's own `contributing_judgments` -- a judgment names
    its dispatch, and a claim with none still carries the baseline's
    finding.

    Only `COMPLETED` attempts count, exactly as before: a failed dispatch's
    calibration class describes the provider that failed, not a judgment
    that contributed. A baseline attempt superseded by a valid judge
    judgment stays recorded in provenance for audit but is deliberately
    absent here -- it no longer supplied the finding.

    With no deterministic collection there is only one list and every
    completed attempt in it supplied a finding, which is the rule this
    repo's non-staged producers have always followed -- so those results,
    and the telemetry derived from them, are unchanged. The per-claim link
    is consulted only once the two collections coexist and something has
    to decide between them.

    Shared by scoring and the outbox projection so a result's scores and
    its event can never disagree about which evaluators produced it.
    """
    completed = [attempt for attempt in attempts if attempt.outcome == AttemptOutcome.COMPLETED]
    if deterministic_attempts is None:
        return completed
    judged = {
        judgment.attempt_id
        for claim in claim_verifications
        for judgment in claim.contributing_judgments
    }
    baseline_claims = {
        claim.claim_id for claim in claim_verifications if not claim.contributing_judgments
    }
    return [attempt for attempt in completed if attempt.attempt_id in judged] + [
        attempt
        for attempt in deterministic_attempts
        if attempt.claim_id in baseline_claims and attempt.outcome == AttemptOutcome.COMPLETED
    ]


def aggregate_calibration(
    claim_verifications: list[ClaimVerification],
    attempts: list[Attempt],
    deterministic_attempts: list[Attempt] | None = None,
) -> tuple[str | None, bool]:
    """The aggregate's calibration class, and whether measured scores must
    be withheld because its contributors cannot be pooled.

    Two calibration classes behind the final findings cannot share one
    measured aggregate, whichever stages they came from -- two local
    evaluators pool just as badly as a local evaluator and an LLM judge. A
    claim whose finding came from a stage with no recorded attempt has an
    unknown class, so it withholds too: "unrecorded" must never read as
    "same class". The canonical contract validator applies this same rule
    to the published result, so producer and validator cannot drift.
    """
    contributors = contributing_attempts(claim_verifications, attempts, deterministic_attempts)
    # Attribution and the class set come from the same completed
    # contributors. A recorded attempt that FAILED contributes no class, so
    # it cannot attribute its claim either -- counting its row as
    # attribution while excluding it from the class set is what let an
    # unknown class pass as "not mixed".
    classes = {attempt.calibration_class for attempt in contributors}
    attributed = {attempt.claim_id for attempt in contributors}
    unattributed = {
        claim.claim_id
        for claim in claim_verifications
        if claim.assessment is not None
        and claim.assessment.judge.status != "JUDGED"
        and claim.assessment.deterministic.verdict != ClaimVerdict.NOT_APPLICABLE
    } - attributed
    withhold = len(classes) > 1 or bool(classes and unattributed)
    return (next(iter(classes)) if len(classes) == 1 else None), withhold


def baseline_failures_explain_findings(
    claim_verifications: list[ClaimVerification],
    deterministic_attempts: list[Attempt] | None,
) -> bool:
    """Whether a recorded baseline failure accounts for every applicable
    finding -- each applicable claim has a FAILED baseline attempt and no
    completed one.

    Such an evaluation did not assess the claims and find nothing; its
    evaluator never produced a usable answer at all, which is
    `PROVIDER_FAILURE` rather than `INSUFFICIENT_EVIDENCE`. The staged path
    needs this explicitly because its baseline failures live in
    `deterministic_attempts`, which `determine_status` does not inspect --
    the non-staged path reaches the same reason from its own `attempts`.
    The canonical contract validator applies the identical condition.
    """
    if not deterministic_attempts:
        return False
    applicable = [
        claim for claim in claim_verifications if claim.verdict != ClaimVerdict.NOT_APPLICABLE
    ]
    if not applicable:
        return False
    failed = {
        attempt.claim_id
        for attempt in deterministic_attempts
        if attempt.outcome == AttemptOutcome.FAILED
    }
    completed = {
        attempt.claim_id
        for attempt in deterministic_attempts
        if attempt.outcome == AttemptOutcome.COMPLETED
    }
    return all(claim.claim_id in failed and claim.claim_id not in completed for claim in applicable)


def derive_calibration_class(
    evaluator_id: str,
    evaluator_version: str,
    provider_id: str,
    pinned_model_id: str,
    configuration_version: str,
    qualification_status: str,
    derivation_version: str = "cc-0.1",
) -> str:
    """Derive an opaque, stable calibration class per ADR-010.

    Deterministic: identical inputs always produce the same class, and
    changing any single input (including qualification_status) changes it.
    No registry exists yet -- this only computes the identifier, it does not
    look anything up.
    """
    basis = (
        f"{derivation_version}:{evaluator_id}:{evaluator_version}:{provider_id}:"
        f"{pinned_model_id}:{configuration_version}:{qualification_status}"
    )
    return hashlib.sha256(basis.encode()).hexdigest()[:16]


def determine_verdict(claim_verifications: list[ClaimVerification]) -> OverallVerdict:
    """Determine the factual aggregate verdict from claim verdicts alone.

    Implements scoring.md's precedence exactly. This is independent of any
    policy action (CONTRACTS.md: "Factual verdict is computed independently
    of policy action").

    G5/ADR-015: a `DISPUTED` claim takes precedence over every other signal
    (checked before CONTRADICTED/SUPPORTED) -- CONTRACTS.md: "A disputed
    claim prevents an aggregate PASS/FAIL until an explicit, versioned
    reconciliation policy exists; MVP does not perform majority voting." A
    single `Verifier.verify()` call can never itself produce a disputed
    claim (one judge attempt per claim); this precedence only ever fires
    once `worker.reconciliation` has merged two or more attempts' judgments
    for the same claim and found disagreement.
    """
    applicable = [v for v in claim_verifications if v.verdict != ClaimVerdict.NOT_APPLICABLE]

    if not applicable:
        return OverallVerdict.ABSTAIN
    if any(v.verdict == ClaimVerdict.DISPUTED for v in applicable):
        return OverallVerdict.DISPUTED
    if all(v.verdict == ClaimVerdict.INSUFFICIENT_EVIDENCE for v in applicable):
        return OverallVerdict.ABSTAIN
    if any(v.verdict == ClaimVerdict.CONTRADICTED for v in applicable):
        return OverallVerdict.FAIL
    if all(v.verdict == ClaimVerdict.SUPPORTED for v in applicable):
        return OverallVerdict.PASS
    return OverallVerdict.PARTIAL


def determine_status(
    claims: list,
    claim_verifications: list[ClaimVerification],
    attempts: list[Attempt],
    usage_budget_exceeded: bool = False,
) -> tuple[ResultStatus, OverallVerdict, AbstentionReason | None, DisputeReason | None]:
    """Determine pipeline status, factual verdict, and abstention/dispute
    reason for one `VerificationResult`.

    Shared by `Verifier.verify()`'s single-attempt path and
    `worker.reconciliation`'s cross-attempt merge -- moved here (from a
    `Verifier` method that never referenced `self`) so both can produce the
    exact same status/verdict/reason precedence without duplicating it.
    """
    if usage_budget_exceeded:
        # ADR-012: exceeding the per-request usage/cost ceiling abstains
        # BUDGET_EXHAUSTED, the same as the pre-dispatch claim/evidence
        # caps -- even though, unlike those, one or more real judge
        # attempts already happened (preserved in provenance).
        return (
            ResultStatus.ABSTAINED,
            OverallVerdict.ABSTAIN,
            AbstentionReason.BUDGET_EXHAUSTED,
            None,
        )

    if not claims:
        return (
            ResultStatus.ABSTAINED,
            OverallVerdict.ABSTAIN,
            AbstentionReason.NO_CHECKABLE_CLAIMS,
            None,
        )

    if attempts and all(a.outcome == AttemptOutcome.FAILED for a in attempts):
        return (
            ResultStatus.ABSTAINED,
            OverallVerdict.ABSTAIN,
            AbstentionReason.PROVIDER_FAILURE,
            None,
        )

    verdict = determine_verdict(claim_verifications)
    if verdict == OverallVerdict.DISPUTED:
        return (
            ResultStatus.DISPUTED,
            OverallVerdict.DISPUTED,
            None,
            DisputeReason.JUDGE_DISAGREEMENT,
        )
    if verdict == OverallVerdict.ABSTAIN:
        applicable = [v for v in claim_verifications if v.verdict != ClaimVerdict.NOT_APPLICABLE]
        if not applicable:
            return (
                ResultStatus.ABSTAINED,
                OverallVerdict.ABSTAIN,
                AbstentionReason.NO_CHECKABLE_CLAIMS,
                None,
            )
        return (
            ResultStatus.ABSTAINED,
            OverallVerdict.ABSTAIN,
            AbstentionReason.INSUFFICIENT_EVIDENCE,
            None,
        )

    return ResultStatus.COMPLETED, verdict, None, None


class ScoringEngine:
    """Engine for calculating verification score dimensions."""

    VERSION = "0.1"

    def __init__(self, scoring_version: str = VERSION) -> None:
        """Initialize the scoring engine.

        Args:
            scoring_version: Version of scoring algorithm to use.
        """
        self.scoring_version = scoring_version

    def calculate_scores(
        self,
        claim_verifications: list[ClaimVerification],
        calibration_class: str | None = None,
        citation_support_score: float | None = None,
        tool_correctness_score: float | None = None,
    ) -> dict[str, ScoreValue]:
        """Calculate all named score dimensions.

        Args:
            claim_verifications: Verified claims with verdicts.
            calibration_class: The calibration class of the judge attempt(s)
                behind these claim verdicts, or None if no judge attempt
                occurred (e.g. zero claims extracted).
            citation_support_score: Pre-calculated fraction of valid
                citations (structural, deterministic), or None if no
                citations were supplied.
            tool_correctness_score: Pre-calculated fraction of successful
                tool executions (structural, deterministic), or None if no
                tool executions were supplied.

        Returns:
            Dict of dimension name to ScoreValue.
        """
        applicable = [v for v in claim_verifications if v.verdict != ClaimVerdict.NOT_APPLICABLE]
        claim_class: str = (
            calibration_class
            if applicable and calibration_class is not None
            else NONE_CALIBRATION_CLASS
        )

        scores: dict[str, ScoreValue] = {
            "groundedness": self._claim_ratio_score(
                applicable,
                lambda v: v.verdict == ClaimVerdict.SUPPORTED,
                "groundedness-0.1",
                claim_class,
            ),
            "hallucination_risk": self._claim_ratio_score(
                applicable,
                lambda v: v.verdict in (ClaimVerdict.UNSUPPORTED, ClaimVerdict.CONTRADICTED),
                "hallucination-risk-0.1",
                claim_class,
            ),
            "contradiction_risk": self._claim_ratio_score(
                applicable,
                lambda v: v.verdict == ClaimVerdict.CONTRADICTED,
                "contradiction-risk-0.1",
                claim_class,
            ),
            "citation_support": self._structural_score(
                citation_support_score, "citation-support-structural-0.1"
            ),
            "tool_correctness": self._structural_score(
                tool_correctness_score, "tool-correctness-structural-0.1"
            ),
            "scope_breach": ScoreValue(status=ScoreStatus.UNAVAILABLE),
            "instruction_adherence": ScoreValue(status=ScoreStatus.UNAVAILABLE),
            "confidence_alignment": ScoreValue(status=ScoreStatus.UNAVAILABLE),
        }
        return scores

    def _claim_ratio_score(
        self,
        applicable: list[ClaimVerification],
        predicate: Callable[[ClaimVerification], bool],
        method_version: str,
        calibration_class: str,
    ) -> ScoreValue:
        """A count(predicate)/count(applicable) ratio score, or NOT_APPLICABLE when empty."""
        if not applicable:
            return ScoreValue(
                status=ScoreStatus.NOT_APPLICABLE,
                method_version=method_version,
                calibration_class=calibration_class,
            )
        value = sum(1 for v in applicable if predicate(v)) / len(applicable)
        return ScoreValue(
            value=round(value, 4),
            status=ScoreStatus.MEASURED,
            method_version=method_version,
            calibration_class=calibration_class,
        )

    def _structural_score(self, value: float | None, method_version: str) -> ScoreValue:
        """A deterministic structural score (no judge involved), or NOT_APPLICABLE when unset."""
        if value is None:
            return ScoreValue(status=ScoreStatus.NOT_APPLICABLE, method_version=method_version)
        return ScoreValue(
            value=round(value, 4),
            status=ScoreStatus.MEASURED,
            method_version=method_version,
            calibration_class=NONE_CALIBRATION_CLASS,
        )

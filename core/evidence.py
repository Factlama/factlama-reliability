"""Evidence mapping module."""

import re
import unicodedata
from abc import ABC, abstractmethod
from dataclasses import dataclass

from schemas.claims import Claim, ClaimVerdict, RationaleCode
from schemas.evidence import Evidence
from schemas.tenancy import TenantContext

# Issue #6: word overlap compared raw whitespace-separated tokens, so Markdown
# emphasis, a trailing comma, or an appended source marker made `cushion` and
# `cushion**`, or `$174.98,` and `**$174.98**【1†L13-L14】.`, different words. A
# correct price confirmed by the catalog scored 0.30 relevance and came back
# UNSUPPORTED. Normalize presentation before comparing, and compare the same
# way everywhere -- relevance, negation, and the numeric check all have to see
# one tokenization or they disagree about the same sentence.
_CITATION_MARKER = re.compile(r"【[^】]*】|\[\d+(?:[†‡:,-]\S*)?\]")
# Every dash-like code point folds to ASCII: hyphen, non-breaking hyphen,
# figure/en/em/horizontal dash, minus sign and hyphen bullet.
_DASH_FAMILY = re.compile("[\u2010\u2011\u2012\u2013\u2014\u2015\u2212\u2043]")
# Stripped from a token's edges only, never from inside it. Written as
# character sets for `str.strip` rather than a regex: the set is the whole
# rule, and nothing here needs escaping to be read correctly.
# Curly quotes and dashes are spelled as code points: the character set *is*
# the rule here, so each member should be unambiguous to read.
_QUOTES = "'\"\u201c\u201d\u2018\u2019"
_DASHES = "\u2014\u2013-"
_LEADING_NOISE = f"*_`~{_QUOTES}([{{<"
_TRAILING_NOISE = f"*_`~{_QUOTES})]}}>,.;:!?{_DASHES}"

# Function words carry no evidential content, so counting them in the
# denominator penalizes a claim for being a sentence. Negation words are
# deliberately absent: `_calculate_support` reads them to tell agreement from
# contradiction, and dropping them would silently turn a contradiction into
# support.
_FUNCTION_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "but",
        "by",
        "for",
        "from",
        "had",
        "has",
        "have",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "there",
        "these",
        "this",
        "those",
        "to",
        "was",
        "were",
        "which",
        "with",
    }
)


def _normalize_token(token: str) -> str:
    """Strip presentation from one token, keeping what carries meaning.

    Emphasis, quotes, brackets and trailing punctuation go. Characters
    *inside* a token stay: `$174.98` keeps its currency and decimal point,
    and `osc-gam-006` keeps its hyphens, so a price or a SKU still only
    matches the same price or SKU.
    """
    return token.lower().lstrip(_LEADING_NOISE).rstrip(_TRAILING_NOISE)


def _fold(text: str) -> str:
    """Fold characters that differ only in presentation.

    A generated answer and a source document routinely spell the same token
    with different code points. An answer writes `Long-Range` and
    `OSC-NET-009` with U+2011 NON-BREAKING HYPHEN where a catalog uses
    U+002D HYPHEN-MINUS, and `SKU OSC...` with U+202F NARROW NO-BREAK SPACE
    where a catalog uses a space. Compared raw, those are simply different
    words, and a confirmed product and SKU stop matching their own catalog
    row.

    NFKC handles the space and the compatibility forms. It maps
    NON-BREAKING HYPHEN to HYPHEN, not to ASCII, so the dash family is
    folded explicitly afterwards. Digits are untouched, so a different price
    or a different SKU number still differs.
    """
    return _DASH_FAMILY.sub("-", unicodedata.normalize("NFKC", text))


def _content_tokens(text: str) -> set[str]:
    """The comparable words in `text`, without presentation or function words."""
    stripped = _CITATION_MARKER.sub(" ", _fold(text))
    tokens = {_normalize_token(token) for token in stripped.split()}
    return {token for token in tokens if token and token not in _FUNCTION_WORDS}


def _asserted_numbers(text: str) -> set[str]:
    """Numbers the text actually asserts, as a set.

    Source markers are removed first: `【1†L13-L14】` is a pointer to a line
    range, not a claim that anything equals 1, 13 or 14. A set, not a list,
    because two texts stating the same facts in a different order do not
    disagree.
    """
    return set(re.findall(r"\d+(?:\.\d+)?", _CITATION_MARKER.sub(" ", _fold(text))))


@dataclass(frozen=True)
class MappingResult:
    """An `EvidenceMapper`'s judgment for one claim: internal to a JudgeProvider,
    not a wire type -- a provider translates this into a `JudgeResult`."""

    verdict: ClaimVerdict
    evidence_ids: list[str]
    confidence: float
    rationale_code: RationaleCode
    reason: str | None


class EvidenceMapper(ABC):
    """Abstract base class for evidence mapping."""

    @abstractmethod
    def map_evidence(
        self,
        claim: Claim,
        evidence: list[Evidence],
    ) -> MappingResult:
        """Map evidence to a claim and produce a verdict.

        Args:
            claim: The claim to verify.
            evidence: Available evidence.

        Returns:
            MappingResult with verdict and supporting evidence IDs.
        """
        ...


class EvidenceRetriever(ABC):
    """Optional retrieval port (evidence-engine.md): "Retrieval is an
    optional EvidenceRetriever port, called only when policy and tenant
    authorization explicitly allow it. No vector database is an MVP
    dependency."

    MVP evidence comes from the request; this exists so a future retrieval
    backend has a real interface to implement rather than a bespoke one
    invented per integration. There is deliberately no concrete
    implementation and no caller wiring it in yet -- there is no policy
    field or tenant-authorization check to gate it on (that gate would be
    new, unreviewed scope, not this interface). This mirrors
    `core.repository.TenantAwareRepository`: a typed contract a future
    implementation must satisfy, not a claim that retrieval itself works
    today.
    """

    @abstractmethod
    def retrieve(
        self, tenant_context: TenantContext, claim: Claim, max_results: int
    ) -> list[Evidence]:
        """Return candidate evidence for a claim, or an empty list.

        `tenant_context` is the authenticated identity CONTRACTS.md's
        `EvidenceRetriever.retrieve(tenant_context, query, limits) ->
        Evidence[]` requires: retrieval is never tenant-implicit, the same
        rule `core.repository.TenantAwareRepository` already enforces for
        storage. An implementation must scope its query -- and any
        authorization check on what it returns -- to this context, never to
        an ambient/global one; this is also the "policy and tenant
        authorization explicitly allow it" gate evidence-engine.md requires
        before retrieval runs at all.

        Implementations must resolve any reference through an authorized
        source before returning it; an unresolved reference is an
        unavailable-evidence condition (evidence-engine.md), never a raised
        exception. Candidate similarity is routing only, never a support
        verdict -- the judge still decides support/contradiction.

        Args:
            tenant_context: Authenticated tenant identity to scope retrieval
                and authorization to.
            claim: The claim to find candidate evidence for.
            max_results: Upper bound on returned candidates.

        Returns:
            Candidate evidence, most relevant first. May be empty.
        """
        ...


class SimpleEvidenceMapper(EvidenceMapper):
    """Simple evidence mapper using text matching.

    This is a baseline implementation. Production implementations should use
    semantic similarity, NLI models, or the FactLama SLM.
    """

    def __init__(
        self,
        match_threshold: float = 0.5,
        contradiction_threshold: float = 0.7,
    ) -> None:
        """Initialize the evidence mapper.

        Args:
            match_threshold: Threshold for considering evidence as supporting.
            contradiction_threshold: Threshold for detecting contradictions.
        """
        self.match_threshold = match_threshold
        self.contradiction_threshold = contradiction_threshold

    def map_evidence(
        self,
        claim: Claim,
        evidence: list[Evidence],
    ) -> MappingResult:
        """Map evidence to a claim using simple text matching.

        Args:
            claim: The claim to verify.
            evidence: Available evidence.

        Returns:
            MappingResult with verdict and supporting evidence IDs.
        """
        if not evidence:
            return MappingResult(
                verdict=ClaimVerdict.INSUFFICIENT_EVIDENCE,
                evidence_ids=[],
                confidence=0.5,
                rationale_code=RationaleCode.NO_EVIDENCE_SUPPLIED,
                reason="No evidence available for verification",
            )

        # Find relevant evidence: (evidence_id, support, relevance) per match.
        matches: list[tuple[str, float, float]] = []
        best_support = 0.0

        for ev in evidence:
            support, relevance = self._calculate_support(claim.text, ev.content or "")

            if relevance >= self.match_threshold:
                matches.append((ev.evidence_id, support, relevance))
                best_support = max(best_support, support)

        # Check for numerical contradictions
        contradicting_id = self._check_numerical_contradiction(claim.text, evidence)
        if contradicting_id is not None:
            verdict = ClaimVerdict.CONTRADICTED
            evidence_ids = [contradicting_id]
            rationale_code = RationaleCode.NUMERICAL_CONTRADICTION
            reason = "Numerical values in claim contradict evidence"
        # Determine verdict based on evidence
        elif matches:
            if best_support >= self.contradiction_threshold:
                verdict = ClaimVerdict.SUPPORTED
                evidence_ids = [eid for eid, support, _ in matches if support >= 0]
                rationale_code = RationaleCode.PARAPHRASED_SUPPORT
                reason = "Claim is supported by evidence"
            elif best_support <= -self.contradiction_threshold:
                verdict = ClaimVerdict.CONTRADICTED
                evidence_ids = [eid for eid, support, _ in matches if support < 0]
                rationale_code = RationaleCode.CONTRADICTION_DETECTED
                reason = "Claim contradicts evidence"
            else:
                verdict = ClaimVerdict.INSUFFICIENT_EVIDENCE
                evidence_ids = []
                rationale_code = RationaleCode.AMBIGUOUS_EVIDENCE
                reason = "Evidence exists but is insufficient to determine support"
        else:
            verdict = ClaimVerdict.UNSUPPORTED
            evidence_ids = []
            rationale_code = RationaleCode.NO_SUPPORT
            reason = "No relevant evidence found"

        confidence = self._calculate_confidence(matches, verdict)

        return MappingResult(
            verdict=verdict,
            evidence_ids=evidence_ids,
            confidence=confidence,
            rationale_code=rationale_code,
            reason=reason,
        )

    def _calculate_support(self, claim: str, evidence_text: str) -> tuple[float, float]:
        """Calculate support and relevance scores.

        Args:
            claim: The claim text.
            evidence_text: The evidence text.

        Returns:
            Tuple of (support, relevance) scores.
        """
        # Word overlap for relevance, over normalized content tokens so
        # presentation does not decide the verdict (issue #6).
        claim_words = _content_tokens(claim)
        evidence_words = _content_tokens(evidence_text)

        overlap = claim_words & evidence_words
        relevance = len(overlap) / len(claim_words) if claim_words else 0.0

        # Check for negation (simple heuristic for contradiction)
        negation_words = {"not", "no", "never", "neither", "nobody", "nothing", "none"}
        has_negation_in_claim = bool(claim_words & negation_words)
        has_negation_in_evidence = bool(evidence_words & negation_words)

        # If both have same negation status and high overlap, likely supported
        # If different negation status and high overlap, likely contradicted
        if relevance >= self.match_threshold:
            # Negative support = contradiction; positive = agreement.
            support = -relevance if has_negation_in_claim != has_negation_in_evidence else relevance
        else:
            support = 0.0

        return support, relevance

    def _calculate_confidence(
        self,
        matches: list[tuple[str, float, float]],
        verdict: ClaimVerdict,
    ) -> float:
        """Calculate confidence in the verdict.

        Args:
            matches: (evidence_id, support, relevance) tuples.
            verdict: The determined verdict.

        Returns:
            Confidence score between 0.0 and 1.0.
        """
        if verdict == ClaimVerdict.UNSUPPORTED:
            # Low confidence when no evidence found
            return 0.5

        if not matches:
            return 0.5

        # Base confidence on the best evidence relevance
        best_relevance = max(relevance for _, _, relevance in matches)
        best_support = max(abs(support) for _, support, _ in matches)

        # Higher relevance and support = higher confidence
        confidence = (best_relevance + best_support) / 2

        return min(1.0, max(0.0, confidence))

    def _check_numerical_contradiction(self, claim: str, evidence: list[Evidence]) -> str | None:
        """Check for numerical contradictions between claim and evidence.

        Args:
            claim: The claim text.
            evidence: List of evidence.

        Returns:
            The ID of the first evidence found to numerically contradict the
            claim, or None if none do.
        """
        claim_numbers = _asserted_numbers(claim)
        if not claim_numbers:
            return None

        for ev in evidence:
            ev_text = ev.content or ""
            evidence_numbers = _asserted_numbers(ev_text)
            if not evidence_numbers:
                continue

            claim_words = _content_tokens(claim)
            ev_words = _content_tokens(ev_text)
            overlap = claim_words & ev_words
            similarity = len(overlap) / len(claim_words) if claim_words else 0.0

            # Similar text asserting a number this evidence does not contain is
            # a contradiction. Comparing the two number *lists* for equality
            # instead (issue #6) made a catalog row contradict a price it
            # actually confirmed, because the row also carried a SKU, a stock
            # count and a warranty term the answer never mentioned. What
            # matters is whether every number the claim asserts is present,
            # not whether the two texts happen to list the same quantities in
            # the same order.
            if similarity > 0.6 and claim_numbers - evidence_numbers:
                return ev.evidence_id

        return None

"""Evidence mapping module."""

import re
import unicodedata
from abc import ABC, abstractmethod
from dataclasses import dataclass

from schemas.claims import Claim, ClaimVerdict, RationaleCode
from schemas.evidence import Evidence
from schemas.tenancy import TenantContext

# The same boundary, retaining the separator so a repaired split can be
# rejoined with the whitespace it actually had rather than a space.
_PASSAGE_BOUNDARY_CAPTURING = re.compile(r"((?<=[.!?])\s+|\n[^\S\n]*\n)")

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


# Negation words are deliberately absent from `_FUNCTION_WORDS`: dropping them
# as noise would silently disable the polarity check below.
_NEGATION_WORDS = frozenset({"not", "no", "never", "neither", "nobody", "nothing", "none"})
# Overlap ties are exact-equality comparisons on ratios of small integers, so
# the tolerance only absorbs float representation, never a real difference.
_ALIGNMENT_EPSILON = 1e-9
# One passage can assert and deny in the same breath -- "X covers A but does
# not cover B" -- and the sentence splitter needs sentence punctuation or a
# blank line, so a bare line break leaves two assertions in one passage. Negation
# scopes to the clause that matches, not to everything punctuation happened to
# group with it: a true claim was CONTRADICTED by a "not" belonging to the
# other half. Plain "and"/"or" are deliberately not boundaries -- they join the
# parts of one assertion ("manufacturing defects and hardware failure").
# A coordination carrying its own negation joins two predications rather than
# the parts of one: "covers accidental damage and does not cover cosmetic wear"
# affirms the first half, and reading polarity off the whole sentence
# contradicted a claim the evidence states outright. Bare "and"/"or" stay
# joined ("manufacturing defects and hardware failure"); only a negated right
# arm splits.
_NEGATED_COORDINATION = r"\s+(?:and|or)\s+(?=(?:\w+\s+)?(?:not|never|no)\b)"
_POLARITY_SCOPE = re.compile(
    r"\n|;|\s+(?:but|however|whereas|although|though|while)\s+" + f"|{_NEGATED_COORDINATION}",
    re.IGNORECASE,
)
# An exception qualifies the assertion it attaches to rather than standing as a
# separate one, so it is not a scope boundary: splitting "covers accidental
# damage except for water damage" left "covers accidental damage" reading as
# unconditional coverage and supported a claim about water damage at 0.800.
# Treating the marker as a negation instead would invert the half it does not
# govern, so a scope carrying one supplies no decisive polarity at all.
_EXCEPTION_MARKER = re.compile(
    r"\b(?:except|excepting|excluding|other than|apart from|aside from|save for)\b",
    re.IGNORECASE,
)
# The sentence splitter breaks on any period followed by whitespace, so
# "Owl Supply Co. provides a 24-month limited warranty" becomes two fragments
# and a claim naming the company loses its own subject from the clause that
# would support it. Harmless while a passage only had to be searched for a
# negation word; not harmless once the clause has to cover the claim.
_ABBREVIATIONS = frozenset(
    {
        "co",
        "inc",
        "ltd",
        "llc",
        "corp",
        "mr",
        "mrs",
        "ms",
        "dr",
        "prof",
        "st",
        "jr",
        "sr",
        "vs",
        "etc",
        "no",
        "fig",
        "approx",
    }
)
_TRAILING_WORD = re.compile(r"([A-Za-z.]+)\.[^\S\n]*$")


def _ends_with_abbreviation(text: str) -> bool:
    """Whether `text` ends in an abbreviation's period rather than a sentence's."""
    match = _TRAILING_WORD.search(text)
    if match is None:
        return False
    word = match.group(1).lower().strip(".")
    return word in _ABBREVIATIONS or len(word) == 1


def _continues_sentence(fragment: str) -> bool:
    """Whether `fragment` reads as the rest of a sentence, not a new one.

    An abbreviation's period and a sentence's period look identical, so the
    repair needs a second signal: "Owl Supply Co. provides a warranty"
    continues in lower case, while "...by Owl Supply Co. Return requests are
    not accepted." starts a new assertion in upper case. Rejoining the latter
    put a denial and an unrelated assertion in one scope and contradicted a
    true claim -- the very boundary the scope split exists to draw.
    """
    stripped = fragment.lstrip()
    if not stripped:
        return False
    first = stripped[0]
    return first.islower() or first.isdigit()


def _polarity_scopes(evidence_text: str) -> list[str]:
    """The clause-sized units polarity is read from, with abbreviation splits
    repaired first so a clause is not cut short of the claim it answers.

    Separators are preserved across a repair: rejoining with a space would
    erase a line break that `_POLARITY_SCOPE` still has to split on.
    """
    parts = _PASSAGE_BOUNDARY_CAPTURING.split(evidence_text)
    sentences: list[str] = []
    # `re.split` with one capturing group yields text, separator, text, ...
    for index in range(0, len(parts), 2):
        fragment = parts[index]
        if not fragment or not fragment.strip():
            continue
        separator = parts[index - 1] if index else ""
        if (
            sentences
            and separator
            and _ends_with_abbreviation(sentences[-1])
            and _continues_sentence(fragment)
        ):
            sentences[-1] = f"{sentences[-1]}{separator}{fragment}"
        else:
            sentences.append(fragment)
    scopes: list[str] = []
    for sentence in sentences:
        for scope in _POLARITY_SCOPE.split(sentence):
            if not scope or not scope.strip():
                continue
            # An exception qualifies whatever precedes it, across a line break
            # too. Left on its own, "except for water damage" on its own line
            # made the clause above it read as unconditional coverage and
            # supported a claim about the excluded case at 0.800.
            if scopes and _EXCEPTION_MARKER.match(scope.strip()):
                scopes[-1] = f"{scopes[-1]} {scope.strip()}"
            else:
                scopes.append(scope)
    return scopes


def _polarity_alignment(claim_tokens: set[str], evidence_text: str) -> tuple[bool | None, float]:
    """Polarity of the clause a claim aligns to, how much of the claim that
    clause covers, and which of its tokens. `(None, overlap, covered)` when
    polarity cannot be established.

    Polarity is a property of the clause a claim aligns to, not of the
    document. Read from the whole document, one exclusion clause gave every
    non-negated claim about that document the opposite sign: a verbatim
    sentence of the warranty policy scored -1.0 because a later sentence
    contains "not".

    `None` means the best-overlapping clauses disagree about polarity. On the
    warranty policy, "The warranty covers accidental damage" overlaps the
    covered-defects sentence and the exclusion clause equally (0.500 each);
    either choice asserts a sign the alignment does not establish, and taking
    the first match marks a false claim SUPPORTED.

    The returned overlap is what bounds a support verdict. Polarity alone is
    not enough: "The warranty covers accidental damage under normal use" takes
    non-negated polarity from the covered-defects sentence at 0.714 while
    borrowing `accidental` and `damage` from the exclusion clause to reach
    1.000 document-wide, and scored +1.000. A caller must size support by the
    clause that supplied the polarity, not by the document.

    The covered tokens are what tells a denial of this claim from a denial of
    some other property of the same subject. A clause carrying an exception
    marker contributes both polarities, so it decides nothing on its own.
    """
    if not claim_tokens:
        return None, 0.0
    best_overlap = 0.0
    statuses: set[bool] = set()
    for scope in _polarity_scopes(evidence_text):
        tokens = _content_tokens(scope)
        if not tokens:
            continue
        overlap = len(claim_tokens & tokens) / len(claim_tokens)
        scope_statuses = (
            {True, False} if _EXCEPTION_MARKER.search(scope) else {bool(tokens & _NEGATION_WORDS)}
        )
        if overlap > best_overlap + _ALIGNMENT_EPSILON:
            best_overlap, statuses = overlap, set(scope_statuses)
        elif abs(overlap - best_overlap) <= _ALIGNMENT_EPSILON and best_overlap > 0.0:
            statuses |= scope_statuses
    if best_overlap <= 0.0 or len(statuses) != 1:
        return None, best_overlap
    return next(iter(statuses)), best_overlap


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

    #: Bumped whenever support or contradiction derivation changes the verdict
    #: for unchanged inputs. Providers expose it as public state so
    #: `core.provider_identity.configuration_fingerprint` separates
    #: qualification records and calibration classes produced by different
    #: derivations (ADR-010): identical thresholds with different derivation
    #: are different evaluators, and scores from the two must not share an
    #: identity.
    ALGORITHM_REVISION = "2"

    def __init__(
        self,
        match_threshold: float = 0.5,
        contradiction_threshold: float = 0.7,
        support_threshold: float | None = None,
    ) -> None:
        """Initialize the evidence mapper.

        Args:
            match_threshold: Relevance floor -- how much of a claim an evidence
                item must cover to be considered at all. This is not the
                supporting cutoff; it only decides which evidence is a
                candidate.
            contradiction_threshold: Cutoff for a CONTRADICTED verdict, on the
                magnitude of negative support.
            support_threshold: Cutoff for a SUPPORTED verdict. Defaults to
                `contradiction_threshold`, which is where the positive cutoff
                was previously read from while `match_threshold` documented
                itself as filling that role. Naming it keeps the existing
                0.7 relevance / 0.8 support / 0.8 contradiction behaviour and
                makes the positive cutoff a calibration decision rather than a
                side effect of the contradiction setting.
        """
        self.match_threshold = match_threshold
        self.contradiction_threshold = contradiction_threshold
        self.support_threshold = (
            contradiction_threshold if support_threshold is None else support_threshold
        )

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
                # Most decisive evidence, by magnitude. A signed `max` seeded
                # at 0.0 could never select a negative support, which made the
                # CONTRADICTED branch below unreachable whenever any item
                # scored >= 0 -- so a contradicting source collapsed to
                # AMBIGUOUS_EVIDENCE instead. A negative support wins an equal
                # magnitude: withhold rather than affirm.
                if (abs(support), support < 0) > (abs(best_support), best_support < 0):
                    best_support = support

        # Check for numerical contradictions
        contradicting_id = self._check_numerical_contradiction(claim.text, evidence)
        if contradicting_id is not None:
            verdict = ClaimVerdict.CONTRADICTED
            evidence_ids = [contradicting_id]
            rationale_code = RationaleCode.NUMERICAL_CONTRADICTION
            reason = "Numerical values in claim contradict evidence"
        # Determine verdict based on evidence
        elif matches:
            if best_support >= self.support_threshold:
                verdict = ClaimVerdict.SUPPORTED
                # Cite only the evidence that meets the bar the verdict was
                # decided on. `support >= 0` also cited items contributing
                # nothing -- a relevant passage whose alignment was too
                # ambiguous to establish polarity scores exactly 0.0, so a
                # claim could be SUPPORTED by one source while citing a second
                # that never supported it.
                evidence_ids = [
                    eid for eid, support, _ in matches if support >= self.support_threshold
                ]
                rationale_code = RationaleCode.PARAPHRASED_SUPPORT
                reason = "Claim is supported by evidence"
            elif best_support <= -self.contradiction_threshold:
                verdict = ClaimVerdict.CONTRADICTED
                evidence_ids = [
                    eid for eid, support, _ in matches if support <= -self.contradiction_threshold
                ]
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

        if relevance < self.match_threshold:
            return 0.0, relevance

        # Polarity comes from the clause the claim aligns to. Compared against
        # the whole document this asked only "does any sentence here contain a
        # negation word", so a policy document's single exclusion clause
        # inverted the sign for every non-negated claim about it.
        evidence_negated, aligned_overlap = _polarity_alignment(claim_words, evidence_text)
        if evidence_negated is None:
            # Alignment too ambiguous to establish polarity. Relevance still
            # stands, so the item remains a candidate and the verdict falls to
            # AMBIGUOUS_EVIDENCE rather than asserting either sign.
            return 0.0, relevance

        if bool(claim_words & _NEGATION_WORDS) != evidence_negated:
            # An apparent polarity conflict withholds: this mapper does not
            # turn one into a contradiction. Establishing that a negation
            # denies *this claim* requires knowing what the negation governs,
            # which the words alone do not say. Five successively stricter
            # lexical rules were tried and every one admitted a false
            # CONTRADICTED at -1.000 -- coverage magnitude, the claim's
            # trailing content token, tokens confined to a single clause, full
            # token coverage, and finally a single predicate negation compared
            # over full wording. The last still could not see an embedded
            # clause: "It is possible that orders are shipped from Canada"
            # against "...are not shipped from Canada", and "If a receipt is
            # submitted, the request is processed" against "If a receipt is
            # not submitted, ...", each differ by one "not" after an auxiliary
            # while both statements can be true.
            #
            # Near-verbatim negation does work on a simple sentence -- one true
            # positive across 154 claim/document pairs of the demo corpus --
            # but a detector that narrow should not drive a verdict a reader
            # acts on, so contradiction by polarity is deferred to a provider
            # that can establish scope (NLI or a judge).
            #
            # Deliberate consequence: nothing here returns negative support, so
            # `map_evidence`'s CONTRADICTED branch is unreachable through this
            # mapper, and `NUMERICAL_CONTRADICTION` is its only contradiction.
            # That branch and the magnitude-based `best_support` selection are
            # kept rather than deleted because the negative range of
            # `_calculate_support` is part of this extension point's contract:
            # a scope-aware implementation supplies it without re-deriving how
            # the verdict is reached.
            return 0.0, relevance

        # Support is universal: one clause has to establish the whole claim.
        # Sized by document-wide relevance instead, a claim could take its
        # polarity from one sentence and borrow the tokens it was missing from
        # another -- "The warranty covers accidental damage under normal use"
        # read non-negated polarity off the covered-defects sentence at 0.714
        # and reached 1.000 using `accidental` and `damage` from the exclusion
        # clause that contradicts it.
        return aligned_overlap, relevance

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

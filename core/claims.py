"""Claim extraction module."""

import re
from abc import ABC, abstractmethod

from schemas.claims import Claim, ClaimType


class ClaimExtractor(ABC):
    """Abstract base class for claim extraction.

    `extractor_id`/`extractor_version` are recorded in the verification
    result's metadata whenever this extractor actually ran (claim-engine.md:
    "Record extractor ID/version in provenance; changing segmentation may
    change scores and therefore needs benchmark review") -- this is what
    lets a caller detect that a later re-extraction of an edited answer used
    a different segmentation algorithm, not just a different position.
    """

    extractor_id: str
    extractor_version: str

    @abstractmethod
    def extract(self, answer: str) -> list[Claim]:
        """Extract claims from an answer.

        Args:
            answer: The AI-generated answer to extract claims from.

        Returns:
            List of extracted claims. IDs are deterministic ordinals scoped
            to this one extraction call (`claim-engine.md`: "Stable IDs are
            scoped to a logical request, not globally unique"); `start_char`/
            `end_char` are populated when the claim text is still literally
            present in `answer`, else left `None`.
        """
        ...


def _locate_span(text: str, needle: str, search_from: int) -> tuple[int | None, int | None]:
    """Find `needle` in `text` at or after `search_from`.

    Returns `(start_char, end_char)`, or `(None, None)` if `needle` is no
    longer a literal substring of `text` from that point on (e.g. a future
    extractor normalizes/rewrites text instead of only slicing it).
    """
    start = text.find(needle, search_from)
    if start == -1:
        return None, None
    return start, start + len(needle)


class SimpleClaimExtractor(ClaimExtractor):
    """Simple rule-based claim extractor using sentence splitting.

    This is a baseline implementation. Production implementations should use
    NLP libraries or the FactLama SLM for more accurate claim extraction.
    """

    extractor_id = "simple-sentence"
    extractor_version = "1.0"

    def __init__(self, min_claim_length: int = 10) -> None:
        """Initialize the claim extractor.

        Args:
            min_claim_length: Minimum character length for a claim.
        """
        self.min_claim_length = min_claim_length
        # Patterns that typically indicate non-factual content
        self.non_factual_patterns = [
            r"^(I think|I believe|In my opinion|It seems|Perhaps|Maybe)",
            r"\?$",  # Questions
            r"^(Thank you|Thanks|Hello|Hi|Hey)",
        ]

    def extract(self, answer: str) -> list[Claim]:
        """Extract claims from an answer using sentence splitting.

        Args:
            answer: The AI-generated answer to extract claims from.

        Returns:
            List of extracted claims.
        """
        claims: list[Claim] = []

        # Split on sentence boundaries
        sentences = self._split_sentences(answer)
        search_from = 0

        for idx, sentence in enumerate(sentences):
            sentence = sentence.strip()
            if not sentence or len(sentence) < self.min_claim_length:
                continue

            # Skip non-factual content
            if self._is_non_factual(sentence):
                continue

            # Determine claim type
            claim_type = self._classify_claim_type(sentence)

            # Calculate importance (simple heuristic based on position and content)
            importance = self._calculate_importance(sentence, idx, len(sentences))

            start_char, end_char = _locate_span(answer, sentence, search_from)
            if end_char is not None:
                search_from = end_char

            claim = Claim(
                claim_id=f"claim_{idx + 1:03d}",
                text=sentence,
                type=claim_type,
                importance=importance,
                start_char=start_char,
                end_char=end_char,
            )
            claims.append(claim)

        return claims

    def _split_sentences(self, text: str) -> list[str]:
        """Split text into sentences.

        Args:
            text: Text to split.

        Returns:
            List of sentences.
        """
        # Simple sentence splitting on common boundaries
        # Production code should use proper NLP libraries
        sentences = re.split(r"(?<=[.!?])\s+", text)
        return [s for s in sentences if s.strip()]

    def _is_non_factual(self, sentence: str) -> bool:
        """Check if a sentence is likely non-factual.

        Args:
            sentence: Sentence to check.

        Returns:
            True if the sentence is likely non-factual.
        """
        for pattern in self.non_factual_patterns:
            if re.search(pattern, sentence, re.IGNORECASE):
                return True
        return False

    def _classify_claim_type(self, sentence: str) -> ClaimType:
        """Classify the type of a claim.

        Args:
            sentence: The claim sentence.

        Returns:
            The classified claim type.
        """
        # Check for numerical claims
        if re.search(
            r"\d+(?:\.\d+)?(?:\s*(?:%|percent|dollars|\$|kg|lbs|miles|km|years?|months?|days?))",
            sentence,
            re.IGNORECASE,
        ):
            # Check if it's temporal
            if re.search(
                r"\b(in|on|at|during)\s+\d{4}\b|\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", sentence
            ):
                return ClaimType.TEMPORAL
            return ClaimType.NUMERICAL

        # Check for temporal claims
        if re.search(
            r"\b\d{4}\b|\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\b",
            sentence,
            re.IGNORECASE,
        ):
            return ClaimType.TEMPORAL

        # Check for comparative claims
        if re.search(
            r"\b(more|less|better|worse|larger|smaller|higher|lower|faster|slower)\s+than\b",
            sentence,
            re.IGNORECASE,
        ):
            return ClaimType.COMPARATIVE

        # Check for causal claims
        if re.search(
            r"\b(because|since|therefore|thus|consequently|as a result|caused|led to)\b",
            sentence,
            re.IGNORECASE,
        ):
            return ClaimType.CAUSAL

        # Default to factual
        return ClaimType.FACTUAL

    def _calculate_importance(self, sentence: str, position: int, total: int) -> float:
        """Calculate the importance of a claim.

        Args:
            sentence: The claim sentence.
            position: Position of the claim in the answer.
            total: Total number of claims.

        Returns:
            Importance score between 0.0 and 1.0.
        """
        # Base importance on position (earlier claims tend to be more important)
        if total == 0:
            return 1.0

        position_weight = 1.0 - (position / total) * 0.3  # Max 0.3 reduction

        # Boost importance for sentences with numbers (often key facts)
        has_numbers = bool(re.search(r"\d+", sentence))
        if has_numbers:
            position_weight = min(1.0, position_weight + 0.1)

        # Boost for named entities (capitalized words that aren't sentence starts)
        has_entities = bool(re.search(r"(?<!^)(?<!\. )\b[A-Z][a-z]+\b", sentence))
        if has_entities:
            position_weight = min(1.0, position_weight + 0.1)

        return round(position_weight, 2)


class EnhancedClaimExtractor(ClaimExtractor):
    """Enhanced claim extractor with clause-level splitting.

    This extractor goes beyond sentence-level splitting to identify atomic
    claims within complex sentences. It handles:
    - Compound claims joined by conjunctions (and, but, however)
    - Relative clauses and appositives
    - Multiple independent claims within a single sentence
    """

    extractor_id = "enhanced-clause"
    extractor_version = "1.0"

    def __init__(self, min_claim_length: int = 10) -> None:
        """Initialize the enhanced claim extractor.

        Args:
            min_claim_length: Minimum character length for a claim.
        """
        self.min_claim_length = min_claim_length
        self.non_factual_patterns = [
            r"^(I think|I believe|In my opinion|It seems|Perhaps|Maybe)",
            r"\?$",
            r"^(Thank you|Thanks|Hello|Hi|Hey)",
        ]

        # Issue #7: a refusal that opens "I'm sorry," produced a claim whose
        # whole text was an apostrophe-form `I'm sorry,` -- 10 characters, so `min_claim_length`
        # did not drop it -- which was then evaluated against the evidence,
        # found UNSUPPORTED, and counted in the claim-derived scores. An
        # honest refusal therefore reported hallucination_risk 1.0.
        #
        # Matched with `fullmatch`, unlike `non_factual_patterns` above, so
        # only a *standalone* fragment is dropped. A prefix match would also
        # discard "I'm sorry to report the price increased to $20", losing a
        # real price assertion; keeping a sentence that may carry content is
        # the safe direction to err in.
        # Apologies are only one family. A reply can open with an
        # acknowledgement, break mid-sentence into a hedge, or close with a
        # pleasantry, and each of those lands as its own clause. All are
        # conversation about the exchange, and none asserts anything a
        # document could confirm.
        self.conversational_fragments = [
            # apology
            r"(i'm|i am|i[\u2019]m) (very |terribly |really )?sorry",
            r"sorry(,? but)?",
            r"sorry about (that|this)",
            r"(i|we) apologi[sz]e( for (that|this|the confusion))?",
            r"(my )?apologies",
            r"unfortunately",
            r"(i'm|i am|i[\u2019]m) afraid",
            # acknowledgement of what the user said
            r"(you|you're|you are|that's|that is|thats) ((absolutely|quite|completely) )?"
            r"(right|correct)",
            r"(that's|that is|thats) (a )?(good|great|fair) (question|point)",
            r"(good|great|fair) (question|point)",
            r"(i )?(see|understand)",
            r"(got it|noted|understood|fair enough)",
            # assent and courtesy openers
            r"(sure|certainly|absolutely|of course|no problem|okay|ok|alright|well|right)",
            r"(thanks|thank you)( for (asking|that|the question))?",
            # closers
            r"hope (that|this) helps",
            r"hope it helps",
            r"let me know if (you need|there's) ?(anything|any)? ?(more|else|further)?",
            r"(glad|happy) to help",
            r"(is there )?anything else( i can help with)?",
        ]

        # Conjunctions that often separate independent claims
        self.claim_conjunctions = [
            r"\band\b",
            r"\bbut\b",
            r"\bhowever\b",
            r"\byet\b",
            r"\bmoreover\b",
            r"\bfurthermore\b",
            r"\balso\b",
            r"\bin addition\b",
            r"\bas well as\b",
        ]

        # Relative clause markers that often embed secondary claims
        self.relative_markers = [
            r"\bwhich\b",
            r"\bthat\b",
            r"\bwho\b",
            r"\bwhom\b",
            r"\bwhere\b",
            r"\bwhen\b",
        ]

        # Appositive markers
        self.appositive_markers = [
            r",\s+(?:a|an|the)\s+\w+",  # ", a ..."
            r"\(\s*(?:a|an|the)\s+\w+",  # "( a ..."
        ]

    def extract(self, answer: str) -> list[Claim]:
        """Extract claims from an answer using clause-level splitting.

        Args:
            answer: The AI-generated answer to extract claims from.

        Returns:
            List of extracted claims.
        """
        claims: list[Claim] = []

        # First, split into sentences
        sentences = self._split_sentences(answer)

        claim_idx = 0
        sentence_search_from = 0
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence or len(sentence) < self.min_claim_length:
                continue

            # Skip non-factual content
            if self._is_non_factual(sentence):
                continue

            # Locate this sentence's own span first, so each of its clauses
            # (substrings of it) can be searched for from the right place --
            # otherwise an identical clause repeated in an earlier sentence
            # would be found there instead.
            sentence_start, sentence_end = _locate_span(answer, sentence, sentence_search_from)
            clause_search_from = (
                sentence_start if sentence_start is not None else sentence_search_from
            )

            # Split sentence into clauses
            clauses = self._split_into_clauses(sentence)

            for clause in clauses:
                clause = clause.strip()
                if not clause or len(clause) < self.min_claim_length:
                    continue

                if self._is_non_factual(clause):
                    continue

                claim_type = self._classify_claim_type(clause)
                importance = self._calculate_importance(
                    clause, claim_idx, len(clauses) + len(sentences)
                )

                start_char, end_char = _locate_span(answer, clause, clause_search_from)
                if end_char is not None:
                    clause_search_from = end_char

                claim = Claim(
                    claim_id=f"claim_{claim_idx + 1:03d}",
                    text=clause,
                    type=claim_type,
                    importance=importance,
                    start_char=start_char,
                    end_char=end_char,
                )
                claims.append(claim)
                claim_idx += 1

            if sentence_end is not None:
                sentence_search_from = sentence_end

        return claims

    def _split_sentences(self, text: str) -> list[str]:
        """Split text into sentences."""
        sentences = re.split(r"(?<=[.!?])\s+", text)
        return [s for s in sentences if s.strip()]

    def _split_into_clauses(self, sentence: str) -> list[str]:
        """Split a sentence into atomic clauses/claims.

        Args:
            sentence: A single sentence that may contain multiple claims.

        Returns:
            List of clause strings.
        """
        clauses = [sentence]

        # Split on claim-separating conjunctions
        for conj_pattern in self.claim_conjunctions:
            new_clauses = []
            for clause in clauses:
                # Find the conjunction position
                matches = list(re.finditer(conj_pattern, clause, re.IGNORECASE))
                if not matches:
                    new_clauses.append(clause)
                    continue

                # Split at each conjunction
                last_end = 0
                for match in matches:
                    before = clause[last_end : match.start()].strip()
                    if before:
                        new_clauses.append(before)
                    last_end = match.end()

                # Add remainder after last conjunction
                remainder = clause[last_end:].strip()
                if remainder:
                    new_clauses.append(remainder)

            clauses = new_clauses

        # Handle relative clauses (which, that, who, etc.) - extract embedded claims
        refined_clauses = []
        for clause in clauses:
            # Find relative clauses that could be separate claims
            for marker in self.relative_markers:
                pattern = rf",\s*{marker}\s+"
                matches = list(re.finditer(pattern, clause, re.IGNORECASE))
                if matches:
                    # Split the clause at the relative marker
                    last_end = 0
                    for match in matches:
                        before = clause[last_end : match.start()].strip()
                        if before:
                            refined_clauses.append(before)
                        last_end = match.end()
                    remainder = clause[last_end:].strip()
                    if remainder:
                        refined_clauses.append(remainder)
                    break
            else:
                refined_clauses.append(clause)

        # Clean up and return
        return [c for c in refined_clauses if c and len(c) >= self.min_claim_length]

    def _is_non_factual(self, sentence: str) -> bool:
        """Check if a sentence/clause is likely non-factual."""
        if self._is_conversational_fragment(sentence):
            return True
        for pattern in self.non_factual_patterns:
            if re.search(pattern, sentence, re.IGNORECASE):
                return True
        return False

    def _is_conversational_fragment(self, sentence: str) -> bool:
        """Whether `sentence` is nothing but a conversational fragment.

        An apology or courtesy opener asserts nothing a document could
        confirm or contradict, so it is not a claim. The whole fragment has
        to match: a clause that merely *starts* with an apology may still
        carry an assertion, and dropping that would hide real content from
        evaluation (issue #7).
        """
        stripped = " ".join(sentence.split()).strip(" ,.;:!-\u2014\u2013")
        return any(
            re.fullmatch(pattern, stripped, re.IGNORECASE)
            for pattern in self.conversational_fragments
        )

    def _classify_claim_type(self, sentence: str) -> ClaimType:
        """Classify the type of a claim."""
        # Check for numerical claims
        if re.search(
            r"\d+(?:\.\d+)?(?:\s*(?:%|percent|dollars|\$|kg|lbs|miles|km|years?|months?|days?))",
            sentence,
            re.IGNORECASE,
        ):
            if re.search(
                r"\b(in|on|at|during)\s+\d{4}\b|\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", sentence
            ):
                return ClaimType.TEMPORAL
            return ClaimType.NUMERICAL

        if re.search(
            r"\b\d{4}\b|\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\b",
            sentence,
            re.IGNORECASE,
        ):
            return ClaimType.TEMPORAL

        if re.search(
            r"\b(more|less|better|worse|larger|smaller|higher|lower|faster|slower)\s+than\b",
            sentence,
            re.IGNORECASE,
        ):
            return ClaimType.COMPARATIVE

        if re.search(
            r"\b(because|since|therefore|thus|consequently|as a result|caused|led to)\b",
            sentence,
            re.IGNORECASE,
        ):
            return ClaimType.CAUSAL

        return ClaimType.FACTUAL

    def _calculate_importance(self, sentence: str, position: int, total: int) -> float:
        """Calculate the importance of a claim."""
        if total == 0:
            return 1.0

        position_weight = 1.0 - (position / total) * 0.3

        has_numbers = bool(re.search(r"\d+", sentence))
        if has_numbers:
            position_weight = min(1.0, position_weight + 0.1)

        has_entities = bool(re.search(r"(?<!^)(?<!\. )\b[A-Z][a-z]+\b", sentence))
        if has_entities:
            position_weight = min(1.0, position_weight + 0.1)

        return round(position_weight, 2)

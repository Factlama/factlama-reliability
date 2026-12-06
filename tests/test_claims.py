"""REL-04: claim extraction -- deterministic IDs, extractor identity, and
source offsets (claim-engine.md: "Preserve an answer offset when possible
... Use deterministic IDs derived from request ID plus ordinal for extracted
claims ... Record extractor ID/version in provenance").
"""

import pytest

from core import verify
from core.claims import EnhancedClaimExtractor, SimpleClaimExtractor
from schemas.evidence import Evidence
from schemas.verification import (
    AbstentionReason,
    OverallVerdict,
    ResultStatus,
    ScoreStatus,
)


class TestSimpleClaimExtractorOffsets:
    def test_populates_start_and_end_char(self) -> None:
        answer = "Paris is the capital of France. The Eiffel Tower is in Paris."
        extractor = SimpleClaimExtractor()
        claims = extractor.extract(answer)

        assert len(claims) == 2
        for claim in claims:
            assert claim.start_char is not None
            assert claim.end_char is not None
            assert answer[claim.start_char : claim.end_char] == claim.text

    def test_offsets_advance_monotonically_for_repeated_sentences(self) -> None:
        """A sentence repeated verbatim must resolve to its own, later
        occurrence, not the same span twice."""
        sentence = "The sky is blue during the day."
        answer = f"{sentence} {sentence}"
        extractor = SimpleClaimExtractor()
        claims = extractor.extract(answer)

        assert len(claims) == 2
        first, second = claims
        assert first.end_char <= second.start_char
        assert answer[first.start_char : first.end_char] == sentence
        assert answer[second.start_char : second.end_char] == sentence


class TestEnhancedClaimExtractorOffsets:
    def test_clause_offsets_are_literal_substrings(self) -> None:
        answer = "Company X was founded in 2018 and it is based in Paris."
        extractor = EnhancedClaimExtractor()
        claims = extractor.extract(answer)

        assert len(claims) >= 2
        for claim in claims:
            if claim.start_char is None:
                continue
            assert answer[claim.start_char : claim.end_char] == claim.text

    def test_repeated_clause_across_sentences_gets_distinct_offsets(self) -> None:
        clause = "It launched in June"
        answer = f"{clause} and it sold widely. {clause} and it sold widely."
        extractor = EnhancedClaimExtractor()
        claims = extractor.extract(answer)

        located = [c for c in claims if c.text == clause]
        assert len(located) == 2
        assert located[0].start_char < located[1].start_char
        assert answer[located[0].start_char : located[0].end_char] == clause
        assert answer[located[1].start_char : located[1].end_char] == clause


class TestExtractorIdentity:
    """Every extractor declares a stable id/version so a caller can detect a
    segmentation-algorithm change across two extractions of an edited
    answer, not just an ordinal shift."""

    def test_simple_extractor_declares_identity(self) -> None:
        extractor = SimpleClaimExtractor()
        assert extractor.extractor_id == "simple-sentence"
        assert extractor.extractor_version

    def test_enhanced_extractor_declares_identity(self) -> None:
        extractor = EnhancedClaimExtractor()
        assert extractor.extractor_id == "enhanced-clause"
        assert extractor.extractor_version

    def test_identity_is_distinct_between_extractors(self) -> None:
        assert SimpleClaimExtractor().extractor_id != EnhancedClaimExtractor().extractor_id


class TestClaimIdDeterminism:
    """claim-engine.md: IDs are deterministic ordinals for one answer against
    one extractor version -- re-running extraction on the same answer must
    reproduce the same IDs, and an edit that only changes text *after* a
    claim must not change that claim's own ID."""

    def test_same_answer_same_extractor_yields_same_ids(self) -> None:
        answer = "Paris is the capital of France. The Eiffel Tower is in Paris."
        extractor = EnhancedClaimExtractor()
        first_ids = [c.claim_id for c in extractor.extract(answer)]
        second_ids = [c.claim_id for c in extractor.extract(answer)]
        assert first_ids == second_ids

    def test_editing_a_later_sentence_preserves_earlier_claim_ids(self) -> None:
        extractor = SimpleClaimExtractor()
        original = "Paris is the capital of France. Berlin is the capital of Germany."
        edited = "Paris is the capital of France. Madrid is the capital of Spain."

        original_first = extractor.extract(original)[0]
        edited_first = extractor.extract(edited)[0]

        assert original_first.claim_id == edited_first.claim_id
        assert original_first.text == edited_first.text


class TestConversationalFragments:
    """Issue #7: a refusal opening "I'm sorry," produced a claim whose whole
    text was `I\u2019m sorry,`. It is 10 characters, so `min_claim_length` did not
    drop it; it was evaluated against the evidence, found UNSUPPORTED, and
    counted in the claim-derived scores, so an honest refusal reported
    hallucination_risk 1.0.

    A conversational fragment is dropped only when it is the *whole* clause.
    Erring the other way -- dropping any clause that merely starts with an
    apology -- would hide real assertions from evaluation.
    """

    def test_a_standalone_apology_is_not_a_claim(self) -> None:
        assert EnhancedClaimExtractor().extract("I\u2019m sorry.") == []

    def test_an_assertion_after_an_apology_is_still_extracted(self) -> None:
        claims = EnhancedClaimExtractor().extract(
            "I\u2019m sorry, but this cushion supports 500 lb."
        )

        assert [claim.text for claim in claims] == ["this cushion supports 500 lb."]

    def test_an_apology_carrying_an_assertion_is_kept_whole(self) -> None:
        """`I'm sorry to report ...` is one clause with a price in it. A
        prefix match would drop the price with the apology."""
        answer = "I'm sorry to report the price increased to $20."

        assert [claim.text for claim in EnhancedClaimExtractor().extract(answer)] == [answer]

    def test_a_sentence_merely_containing_a_courtesy_word_is_kept(self) -> None:
        claims = EnhancedClaimExtractor().extract("Unfortunately, the item is out of stock.")

        assert [claim.text for claim in claims] == ["Unfortunately, the item is out of stock."]

    @pytest.mark.parametrize(
        "fragment",
        ["I\u2019m sorry", "I am sorry", "Sorry", "Sorry, but", "I apologize", "My apologies"],
    )
    def test_each_recognized_fragment_stands_alone_as_no_claim(self, fragment: str) -> None:
        assert EnhancedClaimExtractor().extract(f"{fragment}.") == []


class TestRefusalScoring:
    """The end-to-end consequence of issue #7: a reply that asserts nothing
    must not report measured claim-derived scores. `determine_verdict` and
    `_claim_ratio_score` already produce the right answer once no applicable
    claim reaches them -- this pins that they do.
    """

    @staticmethod
    def _evidence() -> list[Evidence]:
        return [
            Evidence(
                evidence_id="source-1",
                content=(
                    "**Owl Beam Smart Projector Light** (SKU OSC-SMH-009) \u2014 $85.54, "
                    "259 units in stock, supplied by NovaTech Imports, 24-month warranty."
                ),
            )
        ]

    def test_a_pure_refusal_abstains_with_no_measured_claim_scores(self) -> None:
        result = verify(
            question="is it portable or just stay at one place",
            answer="I\u2019m sorry.",
            evidence=self._evidence(),
        )

        assert result.status == ResultStatus.ABSTAINED
        assert result.verdict == OverallVerdict.ABSTAIN
        assert result.abstention_reason == AbstentionReason.NO_CHECKABLE_CLAIMS
        for dimension in ("groundedness", "hallucination_risk", "contradiction_risk"):
            score = result.scores[dimension]
            assert score.status == ScoreStatus.NOT_APPLICABLE, dimension
            assert score.value is None, dimension

    def test_an_assertion_after_an_apology_is_still_evaluated(self) -> None:
        """The apology must not take the assertion with it: a load claim the
        catalog does not support still has to be reported."""
        result = verify(
            question="how much weight does it hold",
            answer="I\u2019m sorry, but this cushion supports 500 lb.",
            evidence=self._evidence(),
        )

        assert result.status == ResultStatus.COMPLETED
        assert [claim.text for claim in result.claims] == ["this cushion supports 500 lb."]
        assert result.scores["groundedness"].status == ScoreStatus.MEASURED


class TestConversationalFragmentPositions:
    """Conversation about the exchange appears in three places, and each
    lands as its own clause: an opener, a mid-sentence hedge, and a closing
    pleasantry. Apologies are only one family -- acknowledgements ("you are
    right"), assent ("sure"), and closers ("hope that helps") assert nothing
    a document could confirm either.

    Every case here asserts on *extraction*, which is deterministic and
    independent of how evidence matching happens to score the remainder.
    """

    PRICE = "The Owl Beam Smart Projector Light costs $85.54."

    def _texts(self, answer: str) -> list[str]:
        return [claim.text for claim in EnhancedClaimExtractor().extract(answer)]

    def test_an_opening_acknowledgement_in_its_own_sentence_is_dropped(self) -> None:
        assert self._texts(f"Good question. {self.PRICE}") == [self.PRICE]

    def test_a_mid_sentence_acknowledgement_is_dropped_and_the_rest_kept(self) -> None:
        """The user's own example: an acknowledgement, a conjunction, then a
        statement that does carry content."""
        assert self._texts(
            "You are right, but I\u2019m sorry this wont give you access to the application."
        ) == ["I\u2019m sorry this wont give you access to the application."]

    @pytest.mark.parametrize(
        "closer",
        ["Sorry about that.", "Hope that helps!", "Let me know if you need more.", "Glad to help."],
    )
    def test_a_closing_pleasantry_is_dropped_and_the_assertion_kept(self, closer: str) -> None:
        assert self._texts(f"{self.PRICE} {closer}") == [self.PRICE]

    @pytest.mark.parametrize(
        "fragment",
        [
            "You are right",
            "That's correct",
            "You're absolutely right",
            "Good question",
            "Sure",
            "Of course",
            "Certainly",
            "No problem",
            "Understood",
            "Fair enough",
            "Hope that helps",
            "Glad to help",
            "Thanks for asking",
        ],
    )
    def test_each_family_stands_alone_as_no_claim(self, fragment: str) -> None:
        assert EnhancedClaimExtractor().extract(f"{fragment}.") == []

    def test_a_pleasantry_sharing_a_sentence_with_content_is_kept_whole(self) -> None:
        """`fullmatch` keeps anything that might carry an assertion. These
        read awkwardly as claims, and the padding they leave in the claim
        text distorts relevance -- tracked separately -- but losing the
        assertion entirely would be worse."""
        glued = [
            "Sure, the Owl Beam Smart Projector Light costs $85.54.",
            "I\u2019m sorry this won't give you access to the application.",
            "Of course the warranty is 24 months.",
        ]
        for answer in glued:
            assert self._texts(answer) == [answer], answer

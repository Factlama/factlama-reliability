"""REL-05: evidence engine. `SimpleEvidenceMapper`'s golden cases and
`EvidenceRetriever`'s port contract (evidence-engine.md: "Retrieval is an
optional EvidenceRetriever port ... No vector database is an MVP
dependency" -- there is deliberately no concrete implementation yet).
"""

import pytest

from core.evidence import (
    EvidenceRetriever,
    SimpleEvidenceMapper,
    _content_tokens,
    _normalize_token,
)
from schemas.claims import Claim, ClaimVerdict, RationaleCode
from schemas.evidence import Evidence
from schemas.tenancy import TenantContext


class TestSimpleEvidenceMapperGoldenCases:
    def test_no_evidence_is_insufficient(self) -> None:
        mapper = SimpleEvidenceMapper()
        claim = Claim(claim_id="c1", text="Paris is the capital of France.")
        result = mapper.map_evidence(claim, [])

        assert result.verdict == ClaimVerdict.INSUFFICIENT_EVIDENCE
        assert result.rationale_code == RationaleCode.NO_EVIDENCE_SUPPLIED
        assert result.evidence_ids == []

    def test_directly_supporting_evidence_is_supported(self) -> None:
        mapper = SimpleEvidenceMapper()
        claim = Claim(claim_id="c1", text="Paris is the capital of France.")
        evidence = [Evidence(evidence_id="e1", content="Paris is the capital of France.")]
        result = mapper.map_evidence(claim, evidence)

        assert result.verdict == ClaimVerdict.SUPPORTED
        assert "e1" in result.evidence_ids

    def test_numerically_contradicting_evidence_is_contradicted(self) -> None:
        mapper = SimpleEvidenceMapper()
        claim = Claim(claim_id="c1", text="Product X weighs 3.4 kg.")
        evidence = [Evidence(evidence_id="e1", content="Product X weighs 2.4 kg.")]
        result = mapper.map_evidence(claim, evidence)

        assert result.verdict == ClaimVerdict.CONTRADICTED
        assert result.rationale_code == RationaleCode.NUMERICAL_CONTRADICTION

    def test_irrelevant_evidence_is_unsupported(self) -> None:
        mapper = SimpleEvidenceMapper()
        claim = Claim(claim_id="c1", text="Paris is the capital of France.")
        evidence = [Evidence(evidence_id="e1", content="Bananas are a good source of potassium.")]
        result = mapper.map_evidence(claim, evidence)

        assert result.verdict == ClaimVerdict.UNSUPPORTED
        assert result.rationale_code == RationaleCode.NO_SUPPORT

    def test_reference_only_evidence_is_not_treated_as_content(self) -> None:
        """A reference-only Evidence (no inline content, e.g. after content-
        governance redaction) must not crash the mapper, and -- since it has
        no resolvable content here -- must not be silently trusted as
        support (evidence-engine.md: "an unresolved reference is an
        unavailable evidence condition")."""
        mapper = SimpleEvidenceMapper()
        claim = Claim(claim_id="c1", text="Paris is the capital of France.")
        evidence = [Evidence(evidence_id="e1", reference={"uri": "doc://redacted"})]
        result = mapper.map_evidence(claim, evidence)

        assert result.verdict != ClaimVerdict.SUPPORTED


class TestEvidenceRetrieverPort:
    def test_cannot_instantiate_without_implementing_retrieve(self) -> None:
        with pytest.raises(TypeError):
            EvidenceRetriever()  # type: ignore[abstract]

    def test_minimal_subclass_satisfies_the_port(self) -> None:
        class _StaticRetriever(EvidenceRetriever):
            def retrieve(
                self, tenant_context: TenantContext, claim: Claim, max_results: int
            ) -> list[Evidence]:
                return [Evidence(evidence_id="retrieved_1", content="Some retrieved text.")]

        retriever = _StaticRetriever()
        results = retriever.retrieve(
            TenantContext(tenant_id="t-acme"), Claim(claim_id="c1", text="Anything."), max_results=5
        )

        assert len(results) == 1
        assert results[0].evidence_id == "retrieved_1"


class TestFormattedAnswerSupport:
    """Issue #6: a correct price confirmed by the catalog came back
    `UNSUPPORTED / NO_SUPPORT` because the answer formatted it with Markdown
    and appended a source marker. Word overlap compared raw whitespace tokens,
    so `cushion` and `cushion**`, and `$174.98,` and
    `**$174.98**【1†L13-L14】.`, were different words -- 0.30 relevance against
    a 0.50 match threshold.

    The issue's own regression criteria are the three positive/negative cases
    below: normalization must not buy support by loosening the link between a
    product and its price.
    """

    CATALOG = (
        "**Owl Arc Gaming Chair Cushion** (SKU OSC-GAM-006) — "
        "$174.98, 316 units in stock, supplied by ProGear Gaming Supplies, "
        "24-month warranty."
    )

    def _map(self, answer: str, content: str):
        mapper = SimpleEvidenceMapper()
        claim = Claim(claim_id="c1", text=answer)
        return mapper.map_evidence(claim, [Evidence(evidence_id="source-1", content=content)])

    def test_markdown_and_source_marker_still_support_the_price(self) -> None:
        result = self._map(
            "The Owl Arc Gaming Chair Cushion is priced at **$174.98**【1†L13-L14】.",
            self.CATALOG,
        )

        assert result.verdict == ClaimVerdict.SUPPORTED
        assert result.evidence_ids == ["source-1"]

    def test_unrelated_catalog_values_do_not_dilute_support(self) -> None:
        """The second criterion: other prices, stock counts and warranty terms
        in the same row are noise, not disagreement."""
        result = self._map(
            "The Owl Arc Gaming Chair Cushion is priced at **$174.98**【1†L13-L14】.",
            self.CATALOG + " Related: Owl Mesh Backrest $89.50, 12 units, 6-month "
            "warranty; Owl Lumbar Roll $42.00, 7 units.",
        )

        assert result.verdict == ClaimVerdict.SUPPORTED
        assert result.evidence_ids == ["source-1"]

    def test_a_different_price_for_the_same_product_is_not_support(self) -> None:
        """The third criterion, first half. Normalization makes the product
        words match, so the numeric check is the only thing standing between a
        wrong price and a `SUPPORTED` verdict."""
        result = self._map(
            "The Owl Arc Gaming Chair Cushion is priced at **$199.99**【1†L13-L14】.",
            self.CATALOG,
        )

        assert result.verdict == ClaimVerdict.CONTRADICTED
        assert result.rationale_code == RationaleCode.NUMERICAL_CONTRADICTION
        assert result.evidence_ids == ["source-1"]

    def test_the_same_price_for_another_product_is_not_support(self) -> None:
        """The third criterion, second half. The product words carry the claim,
        so a shared price alone cannot reach the match threshold."""
        result = self._map("The Owl Mesh Backrest Deluxe is priced at **$174.98**.", self.CATALOG)

        assert result.verdict == ClaimVerdict.UNSUPPORTED
        assert result.rationale_code == RationaleCode.NO_SUPPORT
        assert result.evidence_ids == []

    def test_a_source_marker_asserts_no_numbers_of_its_own(self) -> None:
        """`【1†L13-L14】` points at a line range. Reading 1, 13 and 14 out of it
        as asserted values is what made a confirming catalog row contradict the
        price it confirmed."""
        from core.evidence import _asserted_numbers

        assert _asserted_numbers("priced at $174.98【1†L13-L14】.") == {"174.98"}

    def test_negation_words_survive_normalization(self) -> None:
        """`_calculate_support` reads negation to tell agreement from
        contradiction, so the function-word filter must not remove it."""
        from core.evidence import _content_tokens

        tokens = _content_tokens("The cushion is not in stock and has no warranty.")
        assert {"not", "no"} <= tokens
        assert "the" not in tokens and "is" not in tokens


class TestCatalogPageEvidence:
    """A real OwlLama log: the claim cited a product, SKU and price that its
    catalog page confirms, and came back `UNSUPPORTED / NO_SUPPORT` with
    groundedness 0.0 and hallucination_risk 1.0.

    Two things differ from the single-row case. The answer spells
    `Long-Range` and `OSC-NET-009` with U+2011 NON-BREAKING HYPHEN where the
    catalog uses U+002D, and the evidence is a whole ten-product page rather
    than one row.

    Thresholds here are `RuleBasedProvider`'s own 0.7/0.8, not
    `SimpleEvidenceMapper`'s 0.5/0.7 defaults -- the provider constructs the
    mapper with its own, so a test on the defaults does not pin what a
    deployment actually runs.
    """

    PAGE = (
        "# Product Catalog: Networking\n\n"
        "**Owl Link WiFi Router** (SKU OSC-NET-001) — $221.40, 47 units in stock, "
        "supplied by NetCore Networking Solutions, 24-month warranty.\n\n"
        "**Owl Net Travel Router** (SKU OSC-NET-008) — $50.61, 296 units in stock, "
        "supplied by NetCore Networking Solutions, 24-month warranty.\n\n"
        "**Owl Beam Long-Range Antenna Router** (SKU OSC-NET-009) — $243.48, "
        "494 units in stock, supplied by NetCore Networking Solutions, 24-month warranty.\n"
    )

    def _map(self, answer: str):
        mapper = SimpleEvidenceMapper(match_threshold=0.7, contradiction_threshold=0.8)
        return mapper.map_evidence(
            Claim(claim_id="c1", text=answer),
            [Evidence(evidence_id="source-1", content=self.PAGE)],
        )

    def test_non_breaking_hyphens_still_match_the_catalog(self) -> None:
        result = self._map(
            "The Owl Beam Long\u2011Range Antenna Router (SKU OSC\u2011NET\u2011009) "
            "is priced at **$243.48**【1】."
        )

        assert result.verdict == ClaimVerdict.SUPPORTED
        assert result.evidence_ids == ["source-1"]

    def test_a_wrong_price_on_a_catalog_page_is_not_support(self) -> None:
        result = self._map(
            "The Owl Beam Long\u2011Range Antenna Router (SKU OSC\u2011NET\u2011009) "
            "is priced at **$199.99**【1】."
        )

        assert result.verdict != ClaimVerdict.SUPPORTED

    def test_folding_leaves_digits_alone(self) -> None:
        """Folding must not make different numbers equal: the dash family goes
        to ASCII, the digits either side of it do not change."""
        from core.evidence import _fold

        assert _fold("OSC\u2011NET\u2011009") == "OSC-NET-009"
        assert _fold("$243.48") == "$243.48"
        assert _fold("SKU\u202fOSC\u2011NET\u2011009") == "SKU OSC-NET-009"


class TestPassageLocalPolarity:
    """A real OwlLama log plus its review counterexamples. Polarity was read
    from the whole evidence document, so a document containing one exclusion
    clause gave every non-negated claim about it the opposite sign: two
    verbatim sentences of the warranty policy scored -1.0 support.

    The negative sign was then unreachable -- `best_support` started at 0.0 and
    only ever rose through a signed `max`, so a contradicting source collapsed
    to AMBIGUOUS_EVIDENCE and `CONTRADICTED` could not be returned at all.
    The two must be fixed together: passage-local polarity alone turns these
    into false contradictions, and a reachable branch alone leaves the false
    negatives in place.

    Thresholds are `RuleBasedProvider`'s 0.7 relevance / 0.8 support / 0.8
    contradiction, not the mapper's own defaults.
    """

    POLICY = (
        "# Warranty Policy\n"
        "Purpose: coverage terms and exclusions for Owl Supply Co. electronics.\n\n"
        "Owl Supply Co. provides a 24-month limited warranty on all electronics "
        "products, starting from the date of purchase. Cables, cases, and other "
        "accessories carry a shorter 6-month warranty.\n\n"
        "The warranty covers manufacturing defects and hardware failure under "
        "normal use. It does not cover accidental damage, water damage outside a "
        "product's stated water-resistance rating, cosmetic wear, or damage from "
        "unauthorized repairs or modifications.\n"
    )

    def _map(self, claim_text: str):
        mapper = SimpleEvidenceMapper(match_threshold=0.7, contradiction_threshold=0.8)
        return mapper.map_evidence(
            Claim(claim_id="claim_001", text=claim_text),
            [Evidence(evidence_id="source-1", content=self.POLICY)],
        )

    def test_verbatim_policy_sentence_is_supported(self) -> None:
        """Scored -1.0 before: the claim carries no negation word and a later
        sentence of the same document does."""
        result = self._map(
            "Owl Supply Co. provides a 24-month limited warranty on all electronics products."
        )

        assert result.verdict == ClaimVerdict.SUPPORTED
        assert result.evidence_ids == ["source-1"]

    def test_second_verbatim_policy_sentence_is_supported(self) -> None:
        result = self._map("Cables, cases, and other accessories carry a shorter 6-month warranty.")

        assert result.verdict == ClaimVerdict.SUPPORTED

    def test_negated_claim_matching_a_negated_passage_is_supported(self) -> None:
        """Equal polarity must still support: the claim and the exclusion
        clause it aligns to both negate."""
        result = self._map("The warranty does not cover accidental damage or cosmetic wear.")

        assert result.verdict == ClaimVerdict.SUPPORTED

    def test_claim_contradicting_its_aligned_passage_withholds(self) -> None:
        """Accepted limitation of this PR, and previously CONTRADICTED here.

        The exclusion clause denies exactly what this false claim asserts, but
        it writes "does not cover" where the claim writes "covers", so it does
        not cover every token the claim asserts and the denial is not decisive.
        The verdict is the withholding this PR accepts for the whole
        inflection class; `test_a_denial_restating_the_claim_is_decisive`
        covers the shape that is still decisive, so the branch the `max` fix
        made reachable is exercised rather than merely reachable in principle.
        """
        result = self._map("The warranty covers accidental damage and cosmetic wear.")

        assert result.verdict == ClaimVerdict.INSUFFICIENT_EVIDENCE
        assert result.verdict != ClaimVerdict.SUPPORTED
        assert result.evidence_ids == []

    def test_ambiguous_alignment_withholds_a_support_verdict(self) -> None:
        """The merge gate. This false claim overlaps the covered-defects
        sentence and the exclusion clause equally (0.500 each), and they
        disagree about polarity. Taking the first maximum scored it +1.0 and
        marked a false claim SUPPORTED, so an ambiguous alignment must assert
        neither sign.
        """
        result = self._map("The warranty covers accidental damage")

        assert result.verdict == ClaimVerdict.INSUFFICIENT_EVIDENCE
        assert result.rationale_code == RationaleCode.AMBIGUOUS_EVIDENCE
        assert result.evidence_ids == []

    def test_support_needs_one_clause_to_cover_the_whole_claim(self) -> None:
        """Independent-review probe. This false claim reads non-negated
        polarity off the covered-defects sentence, which covers 0.714 of it,
        then borrows `accidental` and `damage` from the exclusion clause that
        contradicts it to reach 1.000 document-wide. Sized by document-wide
        relevance it scored +1.000 and cited the policy. The extra phrase also
        breaks the 0.500 tie the abstention test relies on, so neither check
        covers the other."""
        result = self._map("The warranty covers accidental damage under normal use")

        assert result.verdict != ClaimVerdict.SUPPORTED
        assert result.evidence_ids == []

    def test_negation_in_another_clause_does_not_contradict(self) -> None:
        """Independent-review probe. The claim matches the asserting half; the
        negation belongs to the other half. Scoping polarity to the sentence
        marked this true claim CONTRADICTED."""
        mapper = SimpleEvidenceMapper(match_threshold=0.7, contradiction_threshold=0.8)
        claim = Claim(claim_id="claim_001", text="The standard warranty covers accidental damage")

        result = mapper.map_evidence(
            claim,
            [
                Evidence(
                    evidence_id="source-1",
                    content=(
                        "The standard warranty covers accidental damage but does "
                        "not cover cosmetic wear."
                    ),
                )
            ],
        )

        assert result.verdict == ClaimVerdict.SUPPORTED

    def test_negation_on_an_unpunctuated_next_line_does_not_contradict(self) -> None:
        """The same regression without a conjunction: `_PASSAGE_BOUNDARY` needs
        sentence punctuation or a blank line, so a bare line break left two
        assertions in one passage and imported an unrelated negation."""
        mapper = SimpleEvidenceMapper(match_threshold=0.7, contradiction_threshold=0.8)
        claim = Claim(claim_id="claim_001", text="The standard warranty covers accidental damage")

        result = mapper.map_evidence(
            claim,
            [
                Evidence(
                    evidence_id="source-1",
                    content=(
                        "The standard warranty covers accidental damage\n"
                        "Return requests are not accepted"
                    ),
                )
            ],
        )

        assert result.verdict != ClaimVerdict.CONTRADICTED

    def test_a_denial_of_another_property_does_not_contradict(self) -> None:
        """Independent-review probe. The denial names the claim's subject and
        verb but denies a different property, covering `owl, scout, headphones,
        support` -- the same 0.667 the genuine warranty contradiction aligns
        at, so no overlap cutoff separates the two. The claim's object,
        `bluetooth pairing`, belongs to a separate non-negated clause."""
        mapper = SimpleEvidenceMapper(match_threshold=0.7, contradiction_threshold=0.8)
        result = mapper.map_evidence(
            Claim(claim_id="claim_001", text="Owl Scout headphones support Bluetooth pairing"),
            [
                Evidence(
                    evidence_id="source-1",
                    content=(
                        "Owl Scout headphones do not support active noise "
                        "cancellation. Bluetooth pairing is available,"
                    ),
                )
            ],
        )

        assert result.verdict != ClaimVerdict.CONTRADICTED

    def test_an_unrelated_denial_stays_ambiguous_when_terms_repeat(self) -> None:
        """Independent-review probe. Mentioning the claim's own subject matter a
        second time must not make an unrelated denial decisive. A rule keyed on
        tokens confined to one clause failed here: repeating "Bluetooth
        pairing" removed those tokens from the distinguishing set, leaving only
        the subject words the USB denial does cover, and it scored -1.000."""
        mapper = SimpleEvidenceMapper(match_threshold=0.7, contradiction_threshold=0.8)
        evidence = Evidence(
            evidence_id="source-1",
            content=(
                "Bluetooth pairing is available. Owl Scout headphones are not "
                "compatible with USB audio transmitters. Bluetooth pairing "
                "instructions are in the manual."
            ),
        )

        for text in (
            "Owl Scout headphones are compatible with Bluetooth pairing",
            "Bluetooth pairing is compatible with Owl Scout headphones",
        ):
            result = mapper.map_evidence(Claim(claim_id="claim_001", text=text), [evidence])
            assert result.verdict != ClaimVerdict.CONTRADICTED

    def test_phrasing_does_not_change_the_verdict(self) -> None:
        """Two phrasings of one claim have identical content tokens, so they
        must agree. A rule requiring the denial to reach the claim's final
        content token disagreed: only the second phrasing put a token the
        denial happens to share in final position."""
        mapper = SimpleEvidenceMapper(match_threshold=0.7, contradiction_threshold=0.8)
        evidence = Evidence(
            evidence_id="source-1",
            content=(
                "Bluetooth pairing is available. Owl Scout headphones are not "
                "compatible with USB audio transmitters."
            ),
        )
        subject_first = "Owl Scout headphones are compatible with Bluetooth pairing"
        object_first = "Bluetooth pairing is compatible with Owl Scout headphones"

        assert _content_tokens(subject_first) == _content_tokens(object_first)
        verdicts = {
            mapper.map_evidence(Claim(claim_id="claim_001", text=text), [evidence]).verdict
            for text in (subject_first, object_first)
        }
        assert len(verdicts) == 1
        assert ClaimVerdict.CONTRADICTED not in verdicts

    def test_apparent_polarity_conflicts_are_withheld(self) -> None:
        """Independent-review probes. Each of these passes a token-set test --
        every token the claim asserts appears in the negated clause -- yet none
        is a denial of the claim. The negation governs something a token set
        cannot see: a further property, the argument order, or an affirming
        "not only ... but also".
        """
        mapper = SimpleEvidenceMapper(match_threshold=0.7, contradiction_threshold=0.8)
        cases = [
            (
                "Shipping fees are refunded after approval.",
                "Shipping fees are refunded after approval, with no deductions.",
            ),
            ("The buyer pays the seller.", "The seller never pays the buyer."),
            (
                "The warranty covers accidental damage.",
                "The warranty covers not only accidental damage but also cosmetic wear.",
            ),
        ]

        for text, content in cases:
            result = mapper.map_evidence(
                Claim(claim_id="claim_001", text=text),
                [Evidence(evidence_id="source-1", content=content)],
            )
            assert result.verdict != ClaimVerdict.CONTRADICTED, text
            # Every one of them clears the token-set bar the ordered test
            # replaced, so this fails if that weaker rule is reinstated.
            assert _content_tokens(text) <= _content_tokens(content), text

    def test_lexical_contradiction_is_disabled(self) -> None:
        """This mapper never turns an apparent polarity conflict into a
        contradiction. Establishing that a negation denies *this claim* needs
        its scope, which the words alone do not give.

        Every pair below reached CONTRADICTED at -1.000 under some earlier
        rule, and each one killed the rule before it: a denial of another
        property of the same subject, a reversal of the arguments, a changed
        direction or condition, a negation inside an affirming construction,
        and -- defeating the strictest version, a single predicate negation
        compared over full wording -- a negation inside a modal or conditional
        clause, where both statements can be true.

        The last two entries are near-verbatim negations that the strictest
        rule got right. They are listed here deliberately: contradiction by
        polarity is deferred wholesale to a provider that can establish scope,
        rather than kept for the shapes a lexical test happens to handle.
        `NUMERICAL_CONTRADICTION` remains this mapper's only contradiction.
        """
        mapper = SimpleEvidenceMapper(match_threshold=0.7, contradiction_threshold=0.8)
        pairs = [
            # denies a further property while affirming the claim
            (
                "Shipping fees are refunded after approval.",
                "Shipping fees are refunded after approval, with no deductions.",
            ),
            # reverses the arguments
            ("The buyer pays the seller.", "The seller never pays the buyer."),
            # changes a direction carried by a function word
            ("Orders are shipped from Canada.", "Orders are not shipped to Canada."),
            # replaces a condition carried by a determiner
            (
                "Orders with a signature are accepted.",
                "Orders with no signature are not accepted.",
            ),
            # negation belongs to an affirming "not only ... but also"
            (
                "The warranty covers accidental damage.",
                "The warranty covers not only accidental damage but also cosmetic wear.",
            ),
            # negation sits inside a modal clause; both can be true
            (
                "It is possible that orders are shipped from Canada.",
                "It is possible that orders are not shipped from Canada.",
            ),
            # negation sits inside a conditional antecedent; both can be true
            (
                "If a receipt is submitted, the request is processed.",
                "If a receipt is not submitted, the request is processed.",
            ),
            # near-verbatim negation: correct under the strictest rule, still deferred
            ("Orders are shipped from Canada.", "Orders are not shipped from Canada."),
            ("Returns are accepted after 60 days.", "Returns are not accepted after 60 days."),
        ]

        for text, content in pairs:
            result = mapper.map_evidence(
                Claim(claim_id="claim_001", text=text),
                [Evidence(evidence_id="source-1", content=content)],
            )
            assert result.verdict != ClaimVerdict.CONTRADICTED, text
            assert result.rationale_code != RationaleCode.CONTRADICTION_DETECTED, text

    def test_numeric_contradiction_is_still_reachable(self) -> None:
        """Disabling the polarity path must not disable the numeric one, which
        is the mapper's remaining contradiction."""
        mapper = SimpleEvidenceMapper(match_threshold=0.7, contradiction_threshold=0.8)

        # The claim has to restate the row closely enough to clear the
        # numeric check's own similarity gate; a three-token claim never
        # reaches it.
        row = (
            "**Owl Beat Heart Rate Band** (SKU OSC-WER-009) - $175.62, "
            "418 units in stock, 24-month warranty."
        )
        result = mapper.map_evidence(
            Claim(
                claim_id="claim_001",
                text=(
                    "The Owl Beat Heart Rate Band (SKU OSC-WER-009) is $19.99, "
                    "418 units in stock, 24-month warranty."
                ),
            ),
            [Evidence(evidence_id="source-1", content=row)],
        )

        assert result.verdict == ClaimVerdict.CONTRADICTED
        assert result.rationale_code == RationaleCode.NUMERICAL_CONTRADICTION

    def test_an_inflected_denial_withholds_in_this_revision(self) -> None:
        """Accepted limitation of this PR. "covers" and "cover" are different
        words to the tokenizer, so a denial using do-support does not cover
        every token the claim asserts. Folding a trailing -s globally would
        close this but merges distinct product IDs
        (`test_model_ids_are_not_folded_together`), so verb inflection is
        handled separately."""
        mapper = SimpleEvidenceMapper(match_threshold=0.7, contradiction_threshold=0.8)

        result = mapper.map_evidence(
            Claim(claim_id="claim_001", text="The warranty covers accidental damage."),
            [
                Evidence(
                    evidence_id="source-1",
                    content="The warranty does not cover accidental damage.",
                )
            ],
        )

        assert result.verdict == ClaimVerdict.INSUFFICIENT_EVIDENCE

    def test_model_ids_are_not_folded_together(self) -> None:
        """Guards the fix that handles verb inflection: whatever normalizes
        `covers` to `cover` must not strip the trailing letter of a model ID.
        A global trailing-s fold made OSC-NET-009S match OSC-NET-009 and
        supported a claim about a different product."""
        mapper = SimpleEvidenceMapper(match_threshold=0.7, contradiction_threshold=0.8)

        result = mapper.map_evidence(
            Claim(claim_id="claim_001", text="Model OSC-NET-009S is in stock."),
            [Evidence(evidence_id="source-1", content="Model OSC-NET-009 is in stock.")],
        )

        assert result.verdict != ClaimVerdict.SUPPORTED
        assert _normalize_token("OSC-NET-009S") != _normalize_token("OSC-NET-009")

    def test_a_negated_coordination_is_a_scope_boundary(self) -> None:
        """Independent-review probe. Changing `but` to `and` restored the false
        contradiction: the whole sentence read as one negated scope even though
        its first half affirms the claim."""
        mapper = SimpleEvidenceMapper(match_threshold=0.7, contradiction_threshold=0.8)

        result = mapper.map_evidence(
            Claim(claim_id="claim_001", text="The standard warranty covers accidental damage"),
            [
                Evidence(
                    evidence_id="source-1",
                    content=(
                        "The standard warranty covers accidental damage and does "
                        "not cover cosmetic wear."
                    ),
                )
            ],
        )

        assert result.verdict == ClaimVerdict.SUPPORTED

    def test_a_line_break_does_not_detach_an_exception(self) -> None:
        """Independent-review probe. An exception on its own line left the
        clause above it reading as unconditional coverage and supported a claim
        about the excluded case at 0.800."""
        mapper = SimpleEvidenceMapper(match_threshold=0.7, contradiction_threshold=0.8)

        result = mapper.map_evidence(
            Claim(claim_id="claim_001", text="The warranty covers accidental water damage"),
            [
                Evidence(
                    evidence_id="source-1",
                    content="The warranty covers accidental damage\nexcept for water damage",
                )
            ],
        )

        assert result.verdict != ClaimVerdict.SUPPORTED

    def test_abbreviation_repair_stops_at_a_new_assertion(self) -> None:
        """Independent-review probe. The repair must not rejoin across a
        sentence-final abbreviation: doing so put a denial and an unrelated
        assertion in one scope and contradicted a true claim."""
        from core.evidence import _polarity_scopes

        scopes = _polarity_scopes(
            "The standard warranty is provided by Owl Supply Co. Return requests are not accepted."
        )

        assert len(scopes) == 2
        assert "Return requests" not in scopes[0]

    def test_an_exception_marker_supplies_no_decisive_polarity(self) -> None:
        """Independent-review probe. Splitting on `except` left the coverage
        half reading as unconditional and supported a claim about the excluded
        case at 0.800."""
        mapper = SimpleEvidenceMapper(match_threshold=0.7, contradiction_threshold=0.8)
        result = mapper.map_evidence(
            Claim(claim_id="claim_001", text="The warranty covers accidental water damage"),
            [
                Evidence(
                    evidence_id="source-1",
                    content="The warranty covers accidental damage except for water damage",
                )
            ],
        )

        assert result.verdict != ClaimVerdict.SUPPORTED
        assert result.evidence_ids == []

    def test_an_abbreviation_does_not_truncate_the_aligned_clause(self) -> None:
        """`_PASSAGE_BOUNDARY` splits on the period in "Owl Supply Co.", which
        once support had to come from a single clause left the claim's own
        subject outside it and withheld a verbatim policy sentence."""
        from core.evidence import _polarity_scopes

        scopes = _polarity_scopes(
            "Owl Supply Co. provides a 24-month limited warranty on all "
            "electronics products, starting from the date of purchase."
        )

        assert len(scopes) == 1
        assert "Owl Supply Co. provides" in scopes[0]

    def test_negation_words_are_not_dropped_as_function_words(self) -> None:
        """`_content_tokens` drops function words. A negation word removed as
        noise would silently disable polarity entirely, so the two sets must
        stay disjoint."""
        from core.evidence import _FUNCTION_WORDS, _NEGATION_WORDS

        assert not (_FUNCTION_WORDS & _NEGATION_WORDS)


class TestSupportThresholdIsNamed:
    """The positive cutoff was read from `contradiction_threshold` while
    `match_threshold` documented itself as filling that role. Naming it keeps
    the deployed 0.7 / 0.8 / 0.8 behaviour; swapping the cutoff to
    `match_threshold` instead would make every match SUPPORTED and
    AMBIGUOUS_EVIDENCE unreachable, because support equals relevance and is
    non-zero only once relevance clears `match_threshold`.
    """

    def test_support_threshold_defaults_to_contradiction_threshold(self) -> None:
        mapper = SimpleEvidenceMapper(match_threshold=0.7, contradiction_threshold=0.8)

        assert mapper.match_threshold == 0.7
        assert mapper.support_threshold == 0.8
        assert mapper.contradiction_threshold == 0.8

    def test_support_threshold_is_independently_settable(self) -> None:
        mapper = SimpleEvidenceMapper(
            match_threshold=0.7, contradiction_threshold=0.8, support_threshold=0.75
        )

        assert mapper.support_threshold == 0.75
        assert mapper.contradiction_threshold == 0.8

    def test_relevance_in_the_ambiguous_band_is_not_supported(self) -> None:
        """A real log: 0.778 support, above the 0.7 relevance floor and below
        the 0.8 positive cutoff. It must stay AMBIGUOUS_EVIDENCE."""
        evidence = Evidence(
            evidence_id="source-1",
            # The heading carries `sales` and `records`, which the claim's
            # attribution prose also carries. Without it the claim scores
            # 0.556 and never reaches the band this test pins.
            content=(
                "# Sales Records and Invoices (Trailing 12 Months)\n\n"
                "- December 2025: $2,266.41 total revenue.\n"
            ),
        )
        mapper = SimpleEvidenceMapper(match_threshold=0.7, contradiction_threshold=0.8)
        claim = Claim(
            claim_id="claim_001",
            text="Based on our sales records [1], December 2025 had $2,266.41 in total revenue.",
        )

        # The real log's 0.778 is document-wide relevance: above the 0.7
        # relevance floor and below the 0.8 positive cutoff. Support is now
        # sized by the aligned clause instead, which is lower still -- the
        # claim's attribution prose matches the heading, not the revenue line.
        # Either way the verdict this pins is the same.
        support, relevance = mapper._calculate_support(claim.text, evidence.content or "")
        assert 0.7 <= relevance < 0.8
        assert support < mapper.support_threshold

        result = mapper.map_evidence(claim, [evidence])
        assert result.verdict == ClaimVerdict.INSUFFICIENT_EVIDENCE
        assert result.rationale_code == RationaleCode.AMBIGUOUS_EVIDENCE


class TestCitationSelection:
    """Citations named every match scoring `support >= 0`, which includes an
    item contributing nothing: a relevant passage whose alignment is too
    ambiguous to establish polarity scores exactly 0.0. A claim could be
    SUPPORTED by one source while citing a second that never supported it.
    """

    SUPPORTING = (
        "Owl Supply Co. provides a 24-month limited warranty on all electronics "
        "products, starting from the date of purchase.\n"
    )
    AMBIGUOUS = TestPassageLocalPolarity.POLICY

    def test_only_the_supporting_source_is_cited(self) -> None:
        mapper = SimpleEvidenceMapper(match_threshold=0.7, contradiction_threshold=0.8)
        claim = Claim(
            claim_id="claim_001",
            text="Owl Supply Co. provides a 24-month limited warranty on all electronics products.",
        )

        result = mapper.map_evidence(
            claim,
            [
                Evidence(evidence_id="source-ambiguous", content=self.AMBIGUOUS),
                Evidence(evidence_id="source-supporting", content=self.SUPPORTING),
            ],
        )

        assert result.verdict == ClaimVerdict.SUPPORTED
        assert "source-supporting" in result.evidence_ids
        for evidence_id in result.evidence_ids:
            support, _ = mapper._calculate_support(
                claim.text,
                self.AMBIGUOUS if evidence_id == "source-ambiguous" else self.SUPPORTING,
            )
            assert support >= mapper.support_threshold

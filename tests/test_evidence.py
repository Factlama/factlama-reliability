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
    absence_assertion_field,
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

    def test_a_non_catalog_numeric_conflict_is_withheld(self) -> None:
        """Previously CONTRADICTED. A decisive numeric comparison now needs the
        evidence to be an identified catalog row stating a price, a stock count
        or a warranty term; a weight in prose is none of those, so the conflict
        is reported as undecided rather than resolved.

        This is the beta scope, not a parsing failure: both figures are read
        correctly and the comparison is simply not made. The catalog form the
        corpus is written in stays decisive --
        `TestCatalogFieldRegressions` covers it.
        """
        mapper = SimpleEvidenceMapper()
        claim = Claim(claim_id="c1", text="Product X weighs 3.4 kg.")
        evidence = [Evidence(evidence_id="e1", content="Product X weighs 2.4 kg.")]
        result = mapper.map_evidence(claim, evidence)

        assert result.verdict != ClaimVerdict.CONTRADICTED
        assert result.verdict != ClaimVerdict.SUPPORTED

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
        price it confirmed.

        Asserted against `_asserted_quantities`, which replaced
        `_asserted_numbers`: the guarantee belongs to whichever function the
        numeric check actually reads, not to a helper kept alive by its own
        test.
        """
        from core.evidence import _asserted_quantities

        assert _asserted_quantities("priced at $174.98【1†L13-L14】.") == {"price:usd": {"174.98"}}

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


class TestQuantityRoleContradiction:
    """A numeric contradiction needs an aligned passage stating a competing
    value for the same entity and the same quantity role.

    Comparing numbers without their role made a claimed $349 price agree with
    "349 units in stock", let a matching price clear a conflicting warranty
    term, and made "7 invoices" contradict "20 units in stock". Comparing
    against a whole page rather than the aligned row checked a claimed price
    against every other product's. The same rule runs in the embedding
    adapter; see `TestEmbeddingProviderQuantityRole` in test_providers.py.
    """

    ROW = (
        "**Owl Nest Smart Plug** (SKU OSC-SMH-001) - $24.99, 349 units in stock, "
        "supplied by NovaTech Imports, 24-month warranty."
    )
    STOCK_ONLY = (
        "**Owl Nest Smart Plug** (SKU OSC-SMH-001) - 349 units in stock, "
        "supplied by NovaTech Imports."
    )
    PAGE = (
        "# Product Catalog: Smart Home\n\n"
        "**Owl Nest Smart Plug** (SKU OSC-SMH-001) - $24.99, 349 units in stock, "
        "24-month warranty.\n\n"
        "**Owl Glow Smart Bulb** (SKU OSC-SMH-003) - $101.94, 120 units in stock, "
        "24-month warranty.\n"
    )

    @staticmethod
    def _claim(price: str = "$24.99", stock: str = "349 units", warranty: str = "24-month") -> str:
        return (
            f"The Owl Nest Smart Plug (SKU OSC-SMH-001) costs {price}, "
            f"{stock} in stock, {warranty} warranty."
        )

    def _role(self, claim: str, evidence_text: str) -> str | None:
        from core.evidence import competing_quantity

        return competing_quantity(claim, evidence_text, 0.8)

    def test_a_price_conflicts_with_a_price_not_with_a_stock_count(self) -> None:
        """$349 contradicts the listed $24.99 even though the row also says
        349 units in stock. Matching the bare number against any number on the
        row made the claim agree with the stock count."""
        assert self._role(self._claim(price="$349"), self.ROW) == "price:usd"

    def test_a_stock_only_passage_cannot_decide_a_price(self) -> None:
        """Silent on the quantity, so neither contradicting nor confirming:
        the claim is unsupported instead."""
        assert self._role(self._claim(price="$349"), self.STOCK_ONLY) is None
        assert self._role(self._claim(price="$24.99"), self.STOCK_ONLY) is None

    def test_a_matching_price_does_not_clear_a_conflicting_warranty(self) -> None:
        """Every role is checked. Stopping at the first agreeing number let a
        correct price vouch for a wrong warranty term."""
        assert (
            self._role(self._claim(warranty="36-month"), self.ROW) == "warranty_months:unqualified"
        )

    def test_two_years_and_twenty_four_months_agree(self) -> None:
        """Durations convert to months where the conversion is exact, so the
        same term written two ways is one assertion."""
        assert self._role(self._claim(warranty="2-year"), self.ROW) is None

    def test_a_fully_agreeing_row_is_not_a_contradiction(self) -> None:
        """Issue #6's reported case: a row confirming the claim once
        contradicted it, because the row carried a SKU, a stock count and a
        warranty term the answer never mentioned."""
        assert self._role(self._claim(), self.ROW) is None

    def test_counts_in_different_roles_do_not_conflict(self) -> None:
        """7 invoices and 20 units are different counts."""
        assert (
            self._role(
                "The report lists 7 invoices for the Owl Nest Smart Plug (SKU OSC-SMH-001).",
                "**Owl Nest Smart Plug** (SKU OSC-SMH-001) report - 20 units in stock.",
            )
            is None
        )

    def test_identifier_digits_are_excluded_from_quantities(self) -> None:
        """SKU and invoice-ID digits establish which entity a passage is about
        and must stay in the content tokens, but they assert no quantity: read
        as values, they made '007' count as present while '7' did not."""
        from core.evidence import _asserted_quantities, _content_tokens

        row = "**Owl Beat Heart Rate Band** (SKU OSC-WER-009) - $175.62, 418 units in stock."
        quantities = _asserted_quantities(row)

        assert quantities == {"price:usd": {"175.62"}, "stock": {"418"}}
        assert "osc-wer-009" in _content_tokens(row)

        invoice = "Invoice INV-100005 (2025-12-04): 5 x Owl Case Laptop Sleeve @ $13.24 each."
        assert "100005" not in {
            value for values in _asserted_quantities(invoice).values() for value in values
        }
        assert "inv-100005" in _content_tokens(invoice)

    def test_a_value_belonging_to_another_product_still_contradicts(self) -> None:
        """The quantity has to come from the row the claim names. Against the
        whole page, $101.94 is a real price -- of a different product -- and
        comparing page-wide let it stand in for this one's."""
        assert self._role(self._claim(price="$101.94"), self.PAGE) == "price:usd"
        assert (
            self._role(
                "The Owl Glow Smart Bulb (SKU OSC-SMH-003) costs $101.94, "
                "120 units in stock, 24-month warranty.",
                self.PAGE,
            )
            is None
        )

    def test_the_alignment_threshold_is_enforced(self) -> None:
        """A passage covering too little of the claim is not established as
        being about it, so nothing is concluded from its quantities."""
        from core.evidence import _aligned_passage, competing_quantity

        claim = self._claim(price="$349")
        _, overlap = _aligned_passage(claim, self.ROW)

        assert competing_quantity(claim, self.ROW, overlap + 0.01) is None
        assert competing_quantity(claim, self.ROW, overlap) == "price:usd"

    def test_prices_are_compared_exactly(self) -> None:
        """Values are preserved digit for digit. Normalizing to significant
        figures made $174.98 read as 175, and $24.99 and $25.04 one price."""
        assert self._role(self._claim(price="$25.04"), self.ROW) == "price:usd"
        assert self._role(self._claim(price="$25.00"), self.ROW) == "price:usd"


class TestQuantityParsing:
    """What counts as a quantity, and with which value.

    Every case here was found by probing the extractor rather than by a failing
    test, and each was silent: the role comparison in
    `TestQuantityRoleContradiction` passed throughout, because a misparsed
    value still differs from the right one often enough to look correct.
    """

    def _quantities(self, text: str) -> dict[str, set[str]]:
        from core.evidence import _asserted_quantities

        return _asserted_quantities(text)

    def test_thousands_separators_are_read_in_every_role(self) -> None:
        """Only currency accepted them at first, so `20,000mAh` matched just
        `000mAh` and the battery read as 0."""
        # The dimension is part of a measurement's role, so this reads as a
        # battery capacity rather than a bare mAh figure.
        assert self._quantities("1,200 units in stock") == {"stock": {"1200"}}
        assert self._quantities("costs $1,299.99") == {"price:usd": {"1299.99"}}
        assert self._quantities("weighs 1,200 g") == {"measure:weigh:gram": {"1200"}}

    def test_values_are_preserved_digit_for_digit(self) -> None:
        """Formatting to significant figures turned $174.98 into 175."""
        assert self._quantities("priced at $174.98") == {"price:usd": {"174.98"}}
        assert self._quantities("priced at $25.04") == {"price:usd": {"25.04"}}
        assert self._quantities("priced at $25.00") == {"price:usd": {"25"}}

    def test_units_that_are_also_english_words_are_not_units(self) -> None:
        """`in` as a unit made "5 in stock" five inches; `pounds` made "weighs
        2 pounds" a price. A false role is worse than a missing one, because it
        invents a quantity the text never asserts."""
        assert self._quantities("5 in stock") == {}
        assert self._quantities("the item weighs 2 pounds") == {}

    def test_spellings_of_one_unit_share_a_role(self) -> None:
        """Otherwise "12 inches" and "12 inch" are two assertions that can
        never agree."""
        assert self._quantities("12 inches wide") == self._quantities("12 inch wide")
        assert self._quantities("500 g") == self._quantities("500 grams")

    def test_units_that_do_not_convert_exactly_keep_separate_roles(self) -> None:
        """Grams and kilograms are not compared, so neither can contradict the
        other on an assumed conversion. Days and hours stay apart from months
        for the same reason."""
        assert set(self._quantities("weighs 3.4 kg")) == {"measure:weigh:kg"}
        assert set(self._quantities("weighs 3400 g")) == {"measure:weigh:gram"}
        # A delivery window and a warranty term are different fields, so they
        # are never compared even though both are periods.
        assert set(self._quantities("delivery takes 45 days")) == {"delivery_days"}
        assert set(self._quantities("24-month warranty")) == {"warranty_months:unqualified"}

    def test_years_and_months_do_convert(self) -> None:
        assert self._quantities("2-year warranty") == self._quantities("24-month warranty")
        assert self._quantities("warranty of 18 months") == {"warranty_months:unqualified": {"18"}}

    def test_a_rating_is_not_a_quantity(self) -> None:
        """`IPX7` and `USB-C` assert no measurable value; only the price here
        does."""
        assert self._quantities("rated IPX7") == {}
        assert self._quantities("USB-C cable at $9.60") == {"price:usd": {"9.6"}}


class TestQuantityEntityAndRole:
    """Review findings on which passage a quantity may be read from, and which
    quantities are comparable at all."""

    CLAIM = (
        "The Owl Nest Smart Plug (SKU OSC-SMH-001) costs $24.99, 349 units in stock, "
        "24-month warranty."
    )
    WRONG_SKU = (
        "**Owl Nest Smart Plug Mini** (SKU OSC-SMH-011) - $18.50, 349 units in stock, "
        "24-month warranty."
    )
    RIGHT_SKU = (
        "**Owl Nest Smart Plug** (SKU OSC-SMH-001) - $18.50, 349 units in stock, 24-month warranty."
    )

    def _role(self, claim: str, evidence_text: str, threshold: float = 0.8) -> str | None:
        from core.evidence import competing_quantity

        return competing_quantity(claim, evidence_text, threshold)

    def test_a_conflicting_identifier_disqualifies_the_passage(self) -> None:
        """Word overlap cannot outvote an explicit entity mismatch. Two catalog
        rows differ by one digit of a SKU and share every other word, so this
        row cleared alignment at 0.857 and contradicted the claim with another
        product's price."""
        from core.evidence import _aligned_passage

        assert self._role(self.CLAIM, self.WRONG_SKU) is None
        _, overlap = _aligned_passage(self.CLAIM, self.WRONG_SKU)
        assert overlap == 0.0

    def test_a_matching_identifier_still_permits_a_contradiction(self) -> None:
        """The guard must not disqualify the row the claim is actually about."""
        assert self._role(self.CLAIM, self.RIGHT_SKU) == "price:usd"

    def test_a_passage_naming_no_identifier_is_not_disqualified(self) -> None:
        """Only a stated conflict disqualifies; silence falls back to word
        overlap, which here is below the alignment bar."""
        from core.evidence import _aligned_passage

        row = "**Owl Nest Smart Plug** - $18.50, 349 units in stock, 24-month warranty."
        _, overlap = _aligned_passage(self.CLAIM, row)
        assert overlap > 0.0

    def test_durations_measuring_different_terms_do_not_compete(self) -> None:
        """Both are months; they describe different terms. A 12-month return
        window contradicted a 24-month warranty claim while the role was just
        the unit."""
        assert (
            self._role(
                "The Owl Nest Smart Plug (SKU OSC-SMH-001) has a 24-month warranty.",
                "**Owl Nest Smart Plug** (SKU OSC-SMH-001) - 12-month return policy.",
            )
            is None
        )

    def test_durations_measuring_the_same_term_do_compete(self) -> None:
        assert (
            self._role(
                "The Owl Nest Smart Plug (SKU OSC-SMH-001) has a 24-month warranty.",
                "**Owl Nest Smart Plug** (SKU OSC-SMH-001) - 12-month warranty.",
            )
            == "warranty_months:unqualified"
        )

    def test_prices_in_different_currencies_do_not_compete(self) -> None:
        """This evaluator has no conversion rate, so $24.99 and EUR 22.99 are
        not competing prices. Compared as bare numbers they were."""
        from core.evidence import _asserted_quantities

        assert set(_asserted_quantities("costs $24.99")) == {"price:usd"}
        assert set(_asserted_quantities("costs €22.99")) == {"price:eur"}
        assert (
            self._role(
                "The Owl Nest Smart Plug (SKU OSC-SMH-001) costs $24.99 today.",
                "**Owl Nest Smart Plug** (SKU OSC-SMH-001) costs €22.99 today.",
            )
            is None
        )

    def test_a_claimed_quantity_the_passage_never_states_withholds_support(self) -> None:
        """The reported verdict, not just the helper: a row supplying only the
        product details and a matching stock count marked a claim carrying a
        $349 price SUPPORTED, because every word except the price appeared in
        the row."""
        mapper = SimpleEvidenceMapper(match_threshold=0.7, contradiction_threshold=0.8)
        stock_only = (
            "**Owl Nest Smart Plug** (SKU OSC-SMH-001) - 349 units in stock, "
            "supplied by NovaTech Imports."
        )
        claim = Claim(
            claim_id="claim_001",
            text="The Owl Nest Smart Plug (SKU OSC-SMH-001) costs $349, 349 units in stock.",
        )

        result = mapper.map_evidence(claim, [Evidence(evidence_id="source-1", content=stock_only)])

        assert result.verdict == ClaimVerdict.INSUFFICIENT_EVIDENCE
        assert result.evidence_ids == []

    def test_a_row_stating_every_claimed_quantity_still_supports(self) -> None:
        """The guard must not withhold where the row does state the values."""
        mapper = SimpleEvidenceMapper(match_threshold=0.7, contradiction_threshold=0.8)
        row = (
            "**Owl Nest Smart Plug** (SKU OSC-SMH-001) - $24.99, 349 units in stock, "
            "24-month warranty."
        )

        result = mapper.map_evidence(
            Claim(claim_id="claim_001", text=self.CLAIM),
            [Evidence(evidence_id="source-1", content=row)],
        )

        assert result.verdict == ClaimVerdict.SUPPORTED


class TestCompleteNumberParsing:
    """Review finding: the parser read part of a number as the whole value.

    Each of these produced a wrong magnitude, and a wrong magnitude still
    differs from the right one, so the role tests passed throughout.
    """

    def _quantities(self, text: str) -> dict[str, set[str]]:
        from core.evidence import _asserted_quantities

        return _asserted_quantities(text)

    def test_a_thousands_separator_is_not_a_boundary(self) -> None:
        """`duration` alone still rejected separators after the other roles
        accepted them, so "1,200 months" matched only "200"."""
        # A bare period binds to no field, so the separator guarantee is
        # asserted through the forms that do bind (see
        # `test_thousands_separators_are_read_in_every_role`).
        assert self._quantities("1,200 months") == {}
        assert self._quantities("warranty of 1,200 months") == {
            "warranty_months:unqualified": {"1200"}
        }

    def test_a_match_cannot_begin_inside_a_number(self) -> None:
        """ "1.5 units" matched "5 units" because the count pattern had no
        fractional part and the engine resumed after the point."""
        assert self._quantities("1.5 units in stock") == {"stock": {"1.5"}}

    def test_a_sign_is_part_of_the_value(self) -> None:
        """-5% read as 5%, which is a different adjustment."""
        assert self._quantities("-5% off") == {"discount_percent": {"-5"}}
        assert self._quantities("5% off") == {"discount_percent": {"5"}}

    def test_a_misparsed_value_would_have_compared_as_a_conflict(self) -> None:
        """Why the role tests could not catch these: the wrong magnitude still
        differs from the right one, so the comparison looked correct."""
        from core.evidence import competing_quantity

        assert (
            competing_quantity(
                "The retention period is 1,200 months for completed orders.",
                "The retention period is 1,200 months for completed orders.",
                0.8,
            )
            is None
        )


class TestQuantityComparability:
    """A numeric verdict is decisive only where the passage binds one value to
    one property. Everything here states a number this evaluator cannot bind,
    and each case previously produced a wrong verdict rather than a withholding.
    """

    SKU = "(SKU OSC-SMH-001)"

    def _comparable(self, text: str) -> dict[str, str]:
        from core.evidence import _comparable_quantities

        return _comparable_quantities(text)

    def _verdict(self, claim: str, evidence_text: str) -> ClaimVerdict:
        mapper = SimpleEvidenceMapper(match_threshold=0.7, contradiction_threshold=0.8)
        return mapper.map_evidence(
            Claim(claim_id="claim_001", text=claim),
            [Evidence(evidence_id="source-1", content=evidence_text)],
        ).verdict

    def test_two_durations_in_one_unit_cannot_be_attributed(self) -> None:
        """Position does not bind a period to a term. This sentence assigned 24
        months to refunds and 12 months to the warranty, inverting both, and
        contradicted a correct 24-month warranty claim."""
        text = (
            "a warranty that lasts 24 months and refunds are accepted for "
            "12 months after warranty registration"
        )
        from core.evidence import _asserted_quantities

        # Neither period binds now: "warranty that lasts 24 months" and
        # "12 months after warranty registration" are proximity, not explicit
        # forms, so they share one unqualified role rather than being bound to
        # the wrong terms in both directions.
        # Neither period binds now: no field form reads "lasts 24 months" or
        # "accepted for 12 months", so nothing is extracted rather than being
        # bound to the wrong terms.
        assert _asserted_quantities(text) == {}
        assert self._comparable(text) == {}
        assert (
            self._verdict(
                f"The Owl Nest Smart Plug {self.SKU} has a 24-month warranty.",
                f"**Owl Nest Smart Plug** {self.SKU}: {text}.",
            )
            != ClaimVerdict.CONTRADICTED
        )

    def test_a_duration_with_no_term_named_is_not_comparable(self) -> None:
        """Two periods in the same unit are not known to measure the same
        thing: an 8-hour minimum runtime contradicted a 12-hour maximum."""
        assert self._comparable("12-hour maximum") == {}
        assert self._comparable("8-hour minimum runtime") == {}
        assert self._verdict(
            f"The Owl Nest Smart Plug {self.SKU} has an 8-hour minimum runtime.",
            f"**Owl Nest Smart Plug** {self.SKU} - 12-hour maximum.",
        ) not in {ClaimVerdict.CONTRADICTED, ClaimVerdict.SUPPORTED}

    def test_a_value_inside_a_range_is_not_that_value(self) -> None:
        """ "5 to 7 days" read as exactly 7 days, so a 5-to-7-day window
        contradicted a 5-day delivery claim even though 5 is inside it."""
        assert self._comparable("delivery takes 5 to 7 days") == {}
        assert self._comparable("delivery takes 5-7 days") == {}
        assert (
            self._verdict(
                f"Delivery takes 5 days for the Owl Nest Smart Plug {self.SKU}.",
                f"**Owl Nest Smart Plug** {self.SKU} - delivery takes 5 to 7 days.",
            )
            != ClaimVerdict.CONTRADICTED
        )

    def test_a_number_connected_to_a_unit_is_not_a_range(self) -> None:
        """The range shape is number-connector-number. "24-month" is
        number-connector-unit and must stay a single value."""
        assert self._comparable("24-month warranty") == {"warranty_months:unqualified": "24"}

    def test_two_prices_in_one_role_cannot_be_attributed(self) -> None:
        """A historical price confirmed a current one: both amounts went into a
        single set where any shared value cleared the claim."""
        assert self._comparable("formerly $24.99, now $29.99") == {}
        assert (
            self._verdict(
                f"The Owl Nest Smart Plug {self.SKU} currently costs $24.99.",
                f"**Owl Nest Smart Plug** {self.SKU} - formerly $24.99, now $29.99.",
            )
            != ClaimVerdict.SUPPORTED
        )

    def test_an_unresolved_claim_quantity_withholds_support(self) -> None:
        """A quantity the claim states but this evaluator cannot bind is
        unverifiable, so it cannot be supported. Without this the guard had
        nothing to check and the verdict fell back to similarity."""
        from core.evidence import unstated_quantity

        assert (
            unstated_quantity(
                f"The Owl Nest Smart Plug {self.SKU} has an 8-hour minimum runtime.",
                f"**Owl Nest Smart Plug** {self.SKU} - 8-hour minimum runtime.",
                0.8,
            )
            is not None
        )

    def test_an_identifier_conflict_blocks_support_as_well(self) -> None:
        """Disqualifying the row from the numeric check alone left nothing to
        check, which the support path read as permission to fall back to
        similarity -- so the row affirmed a price for the product it had just
        been disqualified from contradicting."""
        from core.evidence import conflicting_identity

        claim = (
            f"The Owl Nest Smart Plug {self.SKU} costs $24.99, 349 units in stock, "
            "24-month warranty."
        )
        wrong_row = (
            "**Owl Nest Smart Plug Mini** (SKU OSC-SMH-011) - $24.99, 349 units in stock, "
            "24-month warranty."
        )

        assert conflicting_identity(claim, wrong_row)
        assert self._verdict(claim, wrong_row) != ClaimVerdict.SUPPORTED

    def test_a_sign_reads_the_same_either_side_of_the_symbol(self) -> None:
        """-$12.50 read as positive, so it contradicted the same amount written
        $-12.50."""
        # A sign inside the symbol is read; one outside it matches no field
        # form, so the figure is unparsed and withholds rather than being read
        # as positive. Either way the two no longer disagree about an amount.
        from core.evidence import unparsed_quantity

        assert self._comparable("costs $-12.50") == {"price:usd": "-12.5"}
        assert self._comparable("costs -$12.50") == {}
        assert unparsed_quantity("costs -$12.50")

    def test_a_separator_dash_is_not_a_minus(self) -> None:
        """Allowing a space between sign and symbol read the dash separating a
        product from its price as a minus, making every catalog price
        negative."""
        row = f"**Owl Nest Smart Plug** {self.SKU} - $24.99, 349 units in stock, 24-month warranty."

        assert self._comparable(row)["price:usd"] == "24.99"


class TestQuantityBindingLimits:
    """Review findings on bindings the parser cannot promise.

    Each case states a number whose property, bound, or unit this evaluator
    cannot pin, and each previously produced a decisive verdict.
    """

    SKU = "(SKU OSC-SMH-001)"

    def _comparable(self, text: str) -> dict[str, str]:
        from core.evidence import _comparable_quantities

        return _comparable_quantities(text)

    def _verdict(self, claim: str, evidence_text: str) -> ClaimVerdict:
        mapper = SimpleEvidenceMapper(match_threshold=0.7, contradiction_threshold=0.8)
        return mapper.map_evidence(
            Claim(claim_id="claim_001", text=claim),
            [Evidence(evidence_id="source-1", content=evidence_text)],
        ).verdict

    def test_two_durations_in_different_units_cannot_be_attributed(self) -> None:
        """Grouping by unit left a cross-unit swap unguarded: this bound 24
        months to refunds and 30 days to the warranty, and because the two sat
        in different unit groups each looked like the only value of its kind,
        so the inverted reading affirmed a 24-month refund claim."""
        from core.evidence import _asserted_quantities, _base_role

        text = (
            "the warranty lasts 24 months and refunds are accepted for "
            "30 days after warranty registration"
        )
        roles = _asserted_quantities(text)

        # Each period now binds to the field its own form names, so the two are
        # read correctly rather than swapped. They are different fields, so
        # they are never compared with each other either.
        assert roles == {
            "warranty_months:unqualified": {"24"},
            "return_window_days": {"30"},
        }
        assert {_base_role(role) for role in roles} == {
            "warranty_months",
            "return_window_days",
        }
        assert self._comparable(text) == {
            "warranty_months:unqualified": "24",
            "return_window_days": "30",
        }
        # The claim is false and now reads as a return window, so the correct
        # verdict is a contradiction rather than the affirmation the swap gave.
        assert (
            self._verdict(
                f"Refunds are accepted for 24 months for the Owl Nest Smart Plug {self.SKU}.",
                f"**Owl Nest Smart Plug** {self.SKU}: {text}.",
            )
            != ClaimVerdict.SUPPORTED
        )

    def test_two_prices_in_different_currencies_cannot_be_attributed(self) -> None:
        """Same grouping bug on the currency side: the two amounts fell into
        separate currency groups, so a historical price confirmed a current
        one."""
        text = "formerly $24.99, now €29.99"

        assert self._comparable(text) == {}
        assert (
            self._verdict(
                f"The Owl Nest Smart Plug {self.SKU} currently costs $24.99.",
                f"**Owl Nest Smart Plug** {self.SKU} - {text}.",
            )
            != ClaimVerdict.SUPPORTED
        )

    def test_a_bound_is_not_the_value_it_bounds(self) -> None:
        """ "up to 7 days" reduced to exactly 7 and contradicted a 5-day claim,
        which the bound permits."""
        assert self._comparable("delivery takes up to 7 days") == {}
        assert self._comparable("delivery takes at least 7 days") == {}
        assert (
            self._verdict(
                f"Delivery takes 5 days for the Owl Nest Smart Plug {self.SKU}.",
                f"**Owl Nest Smart Plug** {self.SKU} - delivery takes up to 7 days.",
            )
            != ClaimVerdict.CONTRADICTED
        )

    def test_an_exact_duration_still_compares(self) -> None:
        """The bound guard must not swallow a plainly stated period."""
        assert self._comparable("delivery takes 7 days") == {"delivery_days": "7"}

    def test_a_measurement_needs_its_dimension_named(self) -> None:
        """The same unit measures different things: 14 inches tall contradicted
        12 inches wide while the role was just the unit."""
        assert self._comparable("14 inches tall") == {"measure:tall:inch": "14"}
        assert self._comparable("12 inches wide") == {"measure:wide:inch": "12"}
        assert self._comparable("12 inches") == {}
        assert (
            self._verdict(
                f"The Owl Nest Smart Plug {self.SKU} is 14 inches tall.",
                f"**Owl Nest Smart Plug** {self.SKU} is 12 inches wide.",
            )
            != ClaimVerdict.CONTRADICTED
        )

    def test_a_named_currency_code_wins_over_the_symbol(self) -> None:
        """ "CAD $22.99" read as USD and contradicted a USD price. A code this
        evaluator does not know is never comparable rather than assumed."""
        assert self._comparable("costs CAD $22.99") == {"price:cad": "22.99"}
        assert self._comparable("costs $22.99 CAD") == {"price:cad": "22.99"}
        assert self._comparable("costs 24.99 USD") == {"price:usd": "24.99"}
        # A token that is not a currency code must not be read as one: matching
        # any three letters made the "for" in "sells for $24.99" a currency and
        # withheld an exact match.
        assert self._comparable("sells for $24.99") == {"price:usd": "24.99"}
        assert (
            self._verdict(
                f"The Owl Nest Smart Plug {self.SKU} costs CAD $22.99.",
                f"**Owl Nest Smart Plug** {self.SKU} costs 24.99 USD.",
            )
            != ClaimVerdict.CONTRADICTED
        )

    def test_a_catalog_row_remains_fully_comparable(self) -> None:
        """The narrowing must leave the form C exists for: a price, a stock
        count and a warranty term, each stated once and plainly."""
        row = f"**Owl Nest Smart Plug** {self.SKU} - $24.99, 349 units in stock, 24-month warranty."

        assert self._comparable(row) == {
            "price:usd": "24.99",
            "stock": "349",
            "warranty_months:unqualified": "24",
        }


class TestExplicitBindingForms:
    """Review finding: a value binds to a property only through an explicit
    form, never through a keyword that happens to be nearby.

    Proximity search bound "an extended trial of 30 days, warranty available"
    to the warranty, and "sold 349 units" to a stock count. Only the forms
    catalog and policy text actually use are recognized; anything else leaves
    the value unresolved.
    """

    SKU = "(SKU OSC-SMH-001)"

    def _comparable(self, text: str) -> dict[str, str]:
        from core.evidence import _comparable_quantities

        return _comparable_quantities(text)

    def _verdict(self, claim: str, evidence_text: str) -> ClaimVerdict:
        mapper = SimpleEvidenceMapper(match_threshold=0.7, contradiction_threshold=0.8)
        return mapper.map_evidence(
            Claim(claim_id="claim_001", text=claim),
            [Evidence(evidence_id="source-1", content=evidence_text)],
        ).verdict

    def test_a_count_needs_its_placement_named(self) -> None:
        """ "sold 349 units" and "349 units in stock" are different properties of
        the same unit, and compared as one role the first supported the
        second."""
        assert self._comparable("has sold 349 units") == {}
        assert self._comparable("has 349 units in stock") == {"stock": "349"}
        assert (
            self._verdict(
                f"The Owl Nest Smart Plug {self.SKU} has 349 units in stock.",
                f"**Owl Nest Smart Plug** {self.SKU} has sold 349 units.",
            )
            != ClaimVerdict.SUPPORTED
        )

    def test_a_keyword_after_a_comma_does_not_bind(self) -> None:
        """The term has to belong to the same phrase. Proximity attached this
        trial period to the warranty mentioned after the comma."""
        # No field form reads a trial period, so the figure is not extracted
        # at all rather than attached to the warranty after the comma.
        assert self._comparable("has an extended trial of 30 days, warranty available") == {}
        assert (
            self._verdict(
                f"The Owl Nest Smart Plug {self.SKU} has a 30-day warranty.",
                f"**Owl Nest Smart Plug** {self.SKU} has an extended trial of "
                "30 days, warranty available.",
            )
            != ClaimVerdict.SUPPORTED
        )

    def test_a_conjunction_does_not_bind(self) -> None:
        """ "and" joins two assertions rather than qualifying one, so it is not
        an allowed intervening word."""
        assert self._comparable("24 months and refunds are accepted") == {}

    def test_an_adjective_between_value_and_term_still_binds(self) -> None:
        """The narrowing must not reject the forms real catalog and policy text
        use."""
        # The qualifier is part of the role now, so a limited warranty is not
        # compared against an unqualified one. That is the conservative
        # reading of "qualifiers must agree", and it means a claim quoting the
        # policy's "24-month limited warranty" does not compare with a catalog
        # row's "24-month warranty".
        assert self._comparable("24-month limited warranty") == {"warranty_months:limited": "24"}
        assert self._comparable("24-month warranty") == {"warranty_months:unqualified": "24"}

    def test_a_term_before_the_value_binds_through_a_connector(self) -> None:
        assert self._comparable("delivery takes 7 days") == {"delivery_days": "7"}
        assert self._comparable("warranty of 24 months") == {"warranty_months:unqualified": "24"}

    def test_a_symbolic_bound_is_recognized(self) -> None:
        """Only the worded bounds were, so "delivery period of <=7 days" read
        as exactly 7 days and contradicted a 5-day claim."""
        assert self._comparable("delivery period of ≤7 days") == {}
        assert self._comparable("delivery period of <7 days") == {}
        assert (
            self._verdict(
                f"Delivery takes 5 days for the Owl Nest Smart Plug {self.SKU}.",
                f"**Owl Nest Smart Plug** {self.SKU} - delivery period of ≤7 days.",
            )
            != ClaimVerdict.CONTRADICTED
        )

    def test_a_trailing_currency_code_is_read(self) -> None:
        """Only a prefix was, so "$22.99 CAD" read as USD and contradicted a
        USD price."""
        assert self._comparable("costs $22.99 CAD") == {"price:cad": "22.99"}
        assert (
            self._verdict(
                f"The Owl Nest Smart Plug {self.SKU} costs $22.99 CAD.",
                f"**Owl Nest Smart Plug** {self.SKU} costs 24.99 USD.",
            )
            != ClaimVerdict.CONTRADICTED
        )

    def test_an_ordinary_word_is_not_a_currency_code(self) -> None:
        """Matching any three letters made "for" a currency, so an exact price
        match withheld."""
        assert self._comparable("sells for $24.99") == {"price:usd": "24.99"}
        assert (
            self._verdict(
                f"The Owl Nest Smart Plug {self.SKU} sells for $24.99, 349 units in stock.",
                f"**Owl Nest Smart Plug** {self.SKU} sells for $24.99, 349 units in stock.",
            )
            == ClaimVerdict.SUPPORTED
        )


class TestCatalogFieldRegressions:
    """The beta scope: a decisive numeric verdict needs the evidence to be an
    identified catalog row, and the field to be one of that row's three --
    price, stock count, warranty term.

    Claims keep every supported form, so an answer reading "is priced at
    $174.98" is still checked against its row. Prose evidence leaves a numeric
    claim ambiguous rather than deciding it, and -- the part that is not
    merely a narrowing -- it must not *support* it either: the claim and a row
    stating a different figure differ by one token, so dropping the numeric
    check returned PASS with groundedness 1.0 on a contradicted claim.

    The two pages here are the real Owl catalog pages, read at the deployed
    rule-based thresholds rather than the mapper's own defaults.
    """

    SMART_HOME = (
        "# Product Catalog: Smart Home\n\n"
        "**Owl Nest Smart Plug** (SKU OSC-SMH-001) - $24.99, 349 units in stock, "
        "supplied by NovaTech Imports, 24-month warranty.\n\n"
        "**Owl Eye Security Camera** (SKU OSC-SMH-002) - $35.71, 120 units in stock, "
        "supplied by SmartHome Dynamics Ltd., 24-month warranty.\n\n"
        "**Owl Glow Smart Bulb** (SKU OSC-SMH-003) - $101.94, 210 units in stock, "
        "supplied by SmartHome Dynamics Ltd., 24-month warranty.\n"
    )
    WEARABLES = (
        "# Product Catalog: Wearables\n\n"
        "**Owl Beat Heart Rate Band** (SKU OSC-WER-009) - $175.62, 418 units in stock, "
        "supplied by FitTech Wearables Co., 24-month warranty.\n\n"
        "**Owl Glow LED Fitness Band** (SKU OSC-WER-010) - $191.71, 270 units in stock, "
        "supplied by FitTech Wearables Co., 24-month warranty.\n"
    )
    ROW = (
        "**Owl Nest Smart Plug** (SKU OSC-SMH-001) - $24.99, 349 units in stock, 24-month warranty."
    )

    def _map(self, claim_text: str, evidence_text: str):
        mapper = SimpleEvidenceMapper(match_threshold=0.7, contradiction_threshold=0.8)
        return mapper.map_evidence(
            Claim(claim_id="claim_001", text=claim_text),
            [Evidence(evidence_id="source-1", content=evidence_text)],
        )

    def test_a_correct_price_against_its_catalog_page_is_supported(self) -> None:
        """Prose on the claim side, a catalog page on the evidence side."""
        for claim, page in (
            ("The Owl Nest Smart Plug (SKU OSC-SMH-001) is priced at $24.99.", self.SMART_HOME),
            (
                "The Owl Beat Heart Rate Band (SKU OSC-WER-009) is priced at $175.62.",
                self.WEARABLES,
            ),
        ):
            assert self._map(claim, page).verdict == ClaimVerdict.SUPPORTED, claim

    def test_a_wrong_price_against_its_catalog_page_withholds(self) -> None:
        """At the deployed thresholds a page-wide claim does not clear the
        alignment bar, so the wrong price is undecided rather than affirmed.
        What matters is that it is never SUPPORTED."""
        for claim, page in (
            ("The Owl Nest Smart Plug (SKU OSC-SMH-001) is priced at $34.99.", self.SMART_HOME),
            (
                "The Owl Beat Heart Rate Band (SKU OSC-WER-009) is priced at $19.99.",
                self.WEARABLES,
            ),
        ):
            result = self._map(claim, page)
            assert result.verdict != ClaimVerdict.SUPPORTED, claim
            assert result.evidence_ids == [], claim

    def test_a_wrong_price_on_an_aligned_row_is_contradicted(self) -> None:
        """A single row clears the alignment bar, so the catalog case stays
        decisive and `NUMERICAL_CONTRADICTION` remains reachable."""
        result = self._map(
            "The Owl Nest Smart Plug (SKU OSC-SMH-001) is $349, 349 units in stock, "
            "24-month warranty.",
            self.ROW,
        )

        assert result.verdict == ClaimVerdict.CONTRADICTED
        assert result.rationale_code == RationaleCode.NUMERICAL_CONTRADICTION
        assert result.evidence_ids == ["source-1"]

    def test_an_agreeing_row_supports_every_field(self) -> None:
        result = self._map(
            "The Owl Nest Smart Plug (SKU OSC-SMH-001) is $24.99, 349 units in stock, "
            "24-month warranty.",
            self.ROW,
        )

        assert result.verdict == ClaimVerdict.SUPPORTED

    def test_a_quantity_the_evidence_does_not_state_cannot_gain_support(self) -> None:
        """The pin: an unsupported quantity must not be affirmed by wording.
        Both the stock-only row and the differing weight share nearly every
        token with their claim."""
        stock_only = "**Owl Nest Smart Plug** (SKU OSC-SMH-001) - 349 units in stock."
        price_claim = "The Owl Nest Smart Plug (SKU OSC-SMH-001) is $349, 349 units in stock."

        assert self._map(price_claim, stock_only).verdict != ClaimVerdict.SUPPORTED
        assert (
            self._map("Product X weighs 3.4 kg.", "Product X weighs 2.4 kg.").verdict
            != ClaimVerdict.SUPPORTED
        )

    def test_a_paraphrased_numeric_mismatch_is_ambiguous(self) -> None:
        """Failure to align is failure to confirm.

        This claim aligns at 0.400 with its evidence -- "weighs 3.4 kg" against
        "has a mass of 2.4 kilograms" -- so the numeric guard used to stand
        down, on the grounds that matching without lexical overlap is what the
        semantic provider exists for. That exemption was a bypass: the real
        embedding model returns 0.852 similarity here and supported a claim
        stating a different figure. A claim asserting no quantity keeps the
        exemption; one asserting a recognized quantity does not.
        """
        from core.evidence import _aligned_passage, unstated_quantity

        claim = "Product X weighs 3.4 kg."
        evidence_text = "Product X has a mass of 2.4 kilograms."
        _, overlap = _aligned_passage(claim, evidence_text)

        assert overlap < 0.8
        assert unstated_quantity(claim, evidence_text, 0.8) is not None

        result = self._map(claim, evidence_text)
        assert result.verdict != ClaimVerdict.SUPPORTED
        assert result.evidence_ids == []

    def test_a_claim_without_a_quantity_keeps_the_semantic_exemption(self) -> None:
        """The guard must not block a paraphrase that asserts no figure, which
        is the matching the semantic provider is for."""
        from core.evidence import unstated_quantity

        assert (
            unstated_quantity("Product X is lightweight.", "Product X has a low mass.", 0.8) is None
        )

    def test_years_and_identifiers_follow_their_existing_paths(self) -> None:
        """A year in prose is not a quantity this evaluator reads, and an
        identifier is not a quantity at all. Treating either as an unread
        amount abstained on every claim containing a number."""
        from core.evidence import unparsed_quantity

        assert not unparsed_quantity("Company X was founded in 2018.")
        assert not unparsed_quantity("RT-0011 Owl Case Phone Case was denied.")
        assert (
            self._map("Company X was founded in 2018.", "Company X was founded in 2018.").verdict
            == ClaimVerdict.SUPPORTED
        )


class TestWholeClaimSupport:
    """G11 / ADR-028 §2: a support finding must establish the *whole* claim, by a named
    capability, not a sufficient fraction of it.

    Issue #8's defect was arithmetic. Support was an overlap ratio, so an unstated
    property was subsidised by the true fields around it: restating more of the row made
    the fabrication a smaller share of the claim and therefore cheaper to carry. The
    same ratio could not see word order, so a reversed relationship restated its own
    evidence.
    """

    ROW = (
        "**Owl Nest Smart Plug** (SKU OSC-SMH-001) - $24.99, 349 units in stock, "
        "supplied by NovaTech Imports, 24-month warranty."
    )
    PROJECTOR = (
        "**Owl Beam Smart Projector Light** (SKU OSC-SMH-009) - $85.54, 143 units in stock, "
        "supplied by SmartHome Dynamics Ltd., 24-month warranty."
    )

    def _map(self, claim: str, evidence_text: str):
        mapper = SimpleEvidenceMapper(match_threshold=0.7, contradiction_threshold=0.8)
        return mapper.map_evidence(
            Claim(claim_id="claim_001", text=claim),
            [Evidence(evidence_id="source-1", content=evidence_text)],
        )

    def _capability(self, claim: str, evidence_text: str) -> str | None:
        from core.evidence import _establishes_whole_claim

        return _establishes_whole_claim(claim, evidence_text, 0.7)

    def test_an_unstated_property_is_not_supported(self) -> None:
        """Issue #8's reproduction. The row states price, stock, supplier and warranty
        and says nothing about portability."""
        result = self._map(
            "The Owl Beam Smart Projector Light (SKU OSC-SMH-009) is portable.", self.PROJECTOR
        )

        assert result.verdict != ClaimVerdict.SUPPORTED
        assert result.evidence_ids == []

    def test_restating_true_fields_does_not_buy_the_fabrication(self) -> None:
        """The sharper form: padding the claim with the row's real price, stock,
        supplier and warranty took alignment from 0.750 to 0.895 and bought a
        `SUPPORTED` for the invented property. One unaccounted word now denies support
        however much else matches."""
        padded = (
            "The Owl Beam Smart Projector Light is priced at $85.54, 143 units in stock, "
            "supplied by SmartHome Dynamics Ltd., 24-month warranty, and is portable."
        )

        assert self._map(padded, self.PROJECTOR).verdict != ClaimVerdict.SUPPORTED
        assert self._capability(padded, self.PROJECTOR) is None

    def test_a_reversed_relationship_is_not_supported_by_its_own_reverse(self) -> None:
        """Identical token sets, opposite assertions. An overlap ratio cannot separate
        them; relative word order can."""
        for claim, evidence_text in (
            ("The buyer pays the seller.", "The seller pays the buyer."),
            ("Orders ship from Canada to Mexico.", "Orders ship from Mexico to Canada."),
        ):
            assert self._map(claim, evidence_text).verdict != ClaimVerdict.SUPPORTED, claim

    def test_a_reversed_relation_inside_a_catalog_row_is_not_supported(self) -> None:
        """Found by probing this fix, not by review. Excusing `supplies` as a field name
        let the claim reverse the supply relation and still be supported, because the
        only word separating the two readings was the one being excused. A word carrying
        a relation's direction is never excused."""
        assert (
            self._map(
                "The Owl Nest Smart Plug (SKU OSC-SMH-001) supplies NovaTech Imports.", self.ROW
            ).verdict
            != ClaimVerdict.SUPPORTED
        )

    def test_swapped_entities_in_a_catalog_row_are_not_supported(self) -> None:
        """Also found by probing. The catalog reorder allowance passed any permutation
        of a row's words while it rested on an identified passage alone; it now rests on
        a matched field value, and this claim asserts no field for the row to agree
        with."""
        assert (
            self._map(
                "NovaTech Imports (SKU OSC-SMH-001) is supplied by Owl Nest Smart Plug.", self.ROW
            ).verdict
            != ClaimVerdict.SUPPORTED
        )

    def test_a_verbatim_restatement_is_supported_and_names_its_capability(self) -> None:
        claim = "The Owl Nest Smart Plug (SKU OSC-SMH-001) is supplied by NovaTech Imports."

        assert self._map(claim, self.ROW).verdict == ClaimVerdict.SUPPORTED
        assert self._capability(claim, self.ROW) == "verbatim"

    def test_a_catalog_field_reorder_is_supported_and_names_its_capability(self) -> None:
        """A row states its fields positionally, so a claim restating them may reorder
        them -- licensed by a matched field value, not by the identifier alone."""
        claim = (
            "Owl Nest Smart Plug (SKU OSC-SMH-001) supplied by NovaTech Imports "
            "is priced at $24.99."
        )

        assert self._map(claim, self.ROW).verdict == ClaimVerdict.SUPPORTED
        assert self._capability(claim, self.ROW) == "catalog-field"

    def test_a_field_name_the_passage_omits_does_not_deny_support(self) -> None:
        """A row writes "- $24.99" where a claim writes "is priced at $24.99". The words
        that differ label a field rather than assert anything, so they are excused --
        otherwise every legitimate restatement of a catalog row would fail, which
        `CONTRACTS.md` forbids: paraphrase is not rejected solely for lacking shared
        words."""
        from core.evidence import _unaccounted_assertions

        assert (
            _unaccounted_assertions("The Owl Nest Smart Plug is priced at $24.99.", self.ROW)
            == set()
        )


class TestConflictStopReadsPolarity:
    """G11 / ADR-028 §2: a differing value proves a conflict only once the claim is
    established as *asserting* that value."""

    ROW = (
        "**Owl Nest Smart Plug** (SKU OSC-SMH-001) - $24.99, 349 units in stock, "
        "supplied by NovaTech Imports, 24-month warranty, Wi-Fi smart plug with "
        "voice-assistant support, ships from the Chicago Distribution Center."
    )

    def _map(self, claim: str):
        mapper = SimpleEvidenceMapper(match_threshold=0.7, contradiction_threshold=0.8)
        return mapper.map_evidence(
            Claim(claim_id="claim_001", text=claim),
            [Evidence(evidence_id="source-1", content=self.ROW)],
        )

    def test_the_extractor_is_still_blind_to_negation(self) -> None:
        """Recorded rather than fixed here. The guard below exists because of it, and
        this test is what fails if someone concludes the extractor reads polarity."""
        from core.evidence import _comparable_quantities

        assert _comparable_quantities("costs $349") == _comparable_quantities("does not cost $349")

    def test_a_negated_price_claim_is_not_contradicted_by_the_correct_price(self) -> None:
        """The pair, asserted together. Reproduced as CONTRADICTED at 0.840 alignment
        before this guard, while the same claim withheld at 0.778 against a shorter row
        -- only the threshold separated a false contradiction from a withholding."""
        negated = (
            "The Owl Nest Smart Plug (SKU OSC-SMH-001) does not cost $349; it has 349 units "
            "in stock, is supplied by NovaTech Imports, has a 24-month warranty, is a Wi-Fi "
            "smart plug with voice-assistant support, and ships from the Chicago "
            "Distribution Center."
        )

        assert self._map(negated).verdict != ClaimVerdict.CONTRADICTED

    def test_the_positive_claim_is_still_contradicted(self) -> None:
        positive = (
            "The Owl Nest Smart Plug (SKU OSC-SMH-001) costs $349, 349 units in stock, "
            "supplied by NovaTech Imports, 24-month warranty."
        )
        row = (
            "**Owl Nest Smart Plug** (SKU OSC-SMH-001) - $24.99, 349 units in stock, "
            "supplied by NovaTech Imports, 24-month warranty."
        )
        mapper = SimpleEvidenceMapper(match_threshold=0.7, contradiction_threshold=0.8)
        result = mapper.map_evidence(
            Claim(claim_id="claim_001", text=positive),
            [Evidence(evidence_id="source-1", content=row)],
        )

        assert result.verdict == ClaimVerdict.CONTRADICTED
        assert result.rationale_code == RationaleCode.NUMERICAL_CONTRADICTION


class TestStatementsAboutTheSuppliedMaterial:
    """Issue #9: a speaker's uncertainty and an assertion about the supplied
    document look alike and need different verdicts.

    Both shapes used to collapse to `UNSUPPORTED / NO_SUPPORT`, because word
    overlap scored them against a passage they share almost no words with.
    An honest "I can't tell" and a false claim about the catalog therefore
    reported the same thing, and both entered the hallucination numerator.

    The deliberate non-fix is a phrase list over "does not specify": it would
    exempt both shapes, and an evaluator that cannot be wrong about an
    absence claim is also unable to catch one.
    """

    CATALOG = Evidence(
        evidence_id="catalog-1",
        content=(
            "**Owl Beam Smart Projector Light** (SKU OSC-SMH-009) — $85.54, "
            "259 units in stock, supplied by NovaTech Imports, 24-month warranty."
        ),
    )
    NO_PRICE = Evidence(
        evidence_id="catalog-2",
        content=(
            "**Owl Beam Smart Projector Light** (SKU OSC-SMH-009) — "
            "259 units in stock, supplied by NovaTech Imports, 24-month warranty."
        ),
    )

    @staticmethod
    def _map(text: str, evidence: list[Evidence]):
        return SimpleEvidenceMapper().map_evidence(Claim(claim_id="c1", text=text), evidence)

    def test_speaker_uncertainty_is_not_a_checkable_claim(self) -> None:
        result = self._map(
            "I can't determine the price from the supplied information.", [self.CATALOG]
        )

        assert result.verdict == ClaimVerdict.NOT_APPLICABLE
        assert result.rationale_code == RationaleCode.NOT_APPLICABLE_CLAIM_TYPE

    @pytest.mark.parametrize(
        "text",
        [
            "I cannot tell whether it is portable.",
            "I'm unable to verify the warranty.",
            "We are unable to confirm the stock level.",
            "I don't know the stock level.",
            "I am not sure what the price is.",
            "I\u2019m not sure whether it ships internationally.",
        ],
    )
    def test_each_uncertainty_form_is_non_checkable(self, text: str) -> None:
        assert self._map(text, [self.CATALOG]).verdict == ClaimVerdict.NOT_APPLICABLE

    @pytest.mark.parametrize(
        "text",
        [
            # An inability that is not epistemic is an ordinary assertion.
            "We cannot ship to that address.",
            "We do not stock that item.",
            # A first-person *affirmation* must stay checkable.
            "I can confirm the price is $85.54.",
        ],
    )
    def test_a_first_person_sentence_is_not_automatically_exempt(self, text: str) -> None:
        assert self._map(text, [self.CATALOG]).verdict != ClaimVerdict.NOT_APPLICABLE

    def test_a_false_claim_about_the_catalog_is_contradicted(self) -> None:
        """The catalog lists $85.54, so the sentence is false -- not excused
        and not silently NOT_APPLICABLE."""
        result = self._map("The supplied catalog does not list a price.", [self.CATALOG])

        assert result.verdict == ClaimVerdict.CONTRADICTED
        assert result.evidence_ids == ["catalog-1"]

    def test_the_same_claim_is_supported_when_the_catalog_omits_it(self) -> None:
        """Same sentence, different document: the verdict has to follow the
        document, which is what proves it is being read as a claim about it."""
        result = self._map("The supplied catalog does not list a price.", [self.NO_PRICE])

        assert result.verdict == ClaimVerdict.SUPPORTED

    def test_a_topic_outside_the_readable_fields_withholds(self) -> None:
        """The reported case. The catalog is genuinely silent on portability,
        but this tier cannot establish that a document omits a property it
        has no form for, so it withholds instead of affirming."""
        result = self._map(
            "the available product information does not specify whether the "
            "Owl Beam Smart Projector Light is portable",
            [self.CATALOG],
        )

        assert result.verdict == ClaimVerdict.INSUFFICIENT_EVIDENCE
        assert result.rationale_code == RationaleCode.AMBIGUOUS_EVIDENCE

    def test_another_products_row_cannot_deny_the_absence(self) -> None:
        """OSC-SMH-009's row carries a price, but the claim is about -011.

        It must not contradict. Nor is it grounds to affirm: no supplied
        passage is bound to -011, so what the catalog says about -011 was
        never read. Withholding is the honest answer to a scope that cannot
        be checked -- an earlier revision affirmed here, which made a claim
        true on the strength of material about a different product.
        """
        result = self._map(
            "The supplied catalog does not list a price for OSC-SMH-011.", [self.CATALOG]
        )

        assert result.verdict == ClaimVerdict.INSUFFICIENT_EVIDENCE

    def test_the_entitys_own_row_still_denies_the_absence(self) -> None:
        plug = Evidence(
            evidence_id="catalog-3",
            content="**Owl Nest Smart Plug** (SKU OSC-SMH-011) — $22.99, 14 units in stock.",
        )
        result = self._map(
            "The supplied catalog does not list a price for OSC-SMH-011.",
            [self.CATALOG, plug],
        )

        assert result.verdict == ClaimVerdict.CONTRADICTED
        assert result.evidence_ids == ["catalog-3"]

    def test_absence_is_not_affirmed_over_a_price_the_grammar_cannot_read(self) -> None:
        """ "32.50 NZD" is a price no field form matches. Affirming the
        absence here would make a false claim true on a row that plainly
        carries a price -- the false-affirmation class issue #8 removes."""
        row = Evidence(
            evidence_id="catalog-4",
            content=(
                "Owl Beam Smart Projector Light (SKU OSC-SMH-009) — 32.50 NZD, 259 units in stock."
            ),
        )
        result = self._map("The supplied catalog does not list a price.", [row])

        assert result.verdict != ClaimVerdict.SUPPORTED

    @pytest.mark.parametrize(
        "text",
        [
            # "information" names the supplied material only when a marker
            # says so. Here it is the warranty's information, and the
            # sentence is a claim about the warranty.
            "The warranty information does not cover accidental damage.",
            "This product does not include a charger.",
            # A positive statement about the catalog is not an absence claim.
            "The catalog lists a price of $85.54.",
        ],
    )
    def test_a_negation_about_the_product_is_not_routed_to_the_document_check(
        self, text: str
    ) -> None:
        """The classifier is asserted directly: routing these to the document
        check would compare them against the wrong thing entirely."""
        assert absence_assertion_field(text) == (False, None)

    def test_an_absence_claim_is_routed_rather_than_exempted(self) -> None:
        """The regression criterion that no rule may exempt a sentence on the
        strength of an absence phrase. The phrase selects a *check*, and that
        check reaches opposite verdicts on the same sentence."""
        text = "The supplied catalog does not list a price."
        assert absence_assertion_field(text) == (True, "price")
        assert self._map(text, [self.CATALOG]).verdict == ClaimVerdict.CONTRADICTED
        assert self._map(text, [self.NO_PRICE]).verdict == ClaimVerdict.SUPPORTED


class TestAbsenceDecisivePathIsNarrow:
    """Review of e38e56a: the first absence check affirmed and denied on
    evidence it had not established.

    Each case below reproduced a false finding end-to-end. They share one
    root: asking only "was a price found in any supplied text?" cannot tell
    an absent price from an unreadable one, nor this document from another,
    nor this product from its neighbour. The decisive path now needs a
    single unmodified field whose document and product are both established.
    """

    @staticmethod
    def _map(text: str, contents: list[str]):
        return SimpleEvidenceMapper().map_evidence(
            Claim(claim_id="c1", text=text),
            [Evidence(evidence_id=f"e{i}", content=c) for i, c in enumerate(contents)],
        )

    ABSENT = "The supplied catalog does not list a price."

    @pytest.mark.parametrize(
        ("label", "content"),
        [
            ("empty", ""),
            ("a reference carrying no readable content", "See product catalog, 2026 edition."),
            (
                "a price written in words",
                "Owl Beam (SKU OSC-SMH-009) — Price: eighty-five dollars.",
            ),
        ],
    )
    def test_unreadable_material_cannot_affirm_an_absence(self, label: str, content: str) -> None:
        """Silence and illegibility are not the same finding. Affirming here
        reported a *false* claim as supported whenever the price simply was
        not in a form the grammar reads."""
        assert self._map(self.ABSENT, [content]).verdict == ClaimVerdict.INSUFFICIENT_EVIDENCE

    def test_a_different_document_cannot_deny_the_claim(self) -> None:
        """The claim is about what the catalog lists. An invoice carrying a
        price for the same product does not answer it."""
        result = self._map(
            self.ABSENT, ["Invoice 4471: Owl Beam (SKU OSC-SMH-009) billed at $85.54."]
        )

        assert result.verdict == ClaimVerdict.INSUFFICIENT_EVIDENCE

    def test_a_neighbouring_sku_price_cannot_deny_the_claim(self) -> None:
        """Two rows in one catalog. The first SKU's price contradicted an
        absence asserted about the second, because the field was looked for
        in the whole item rather than in the row bound to the product."""
        result = self._map(
            "The supplied catalog does not list a price for OSC-SMH-011.",
            [
                "**Owl Beam** (SKU OSC-SMH-009) — $85.54, 259 units in stock. "
                "**Owl Nest Smart Plug** (SKU OSC-SMH-011) — 14 units in stock."
            ],
        )

        assert result.verdict == ClaimVerdict.SUPPORTED

    def test_a_qualified_field_is_not_the_bare_field(self) -> None:
        """An ordinary price neither confirms nor denies the absence of a
        *sale* price, so the row must not contradict it."""
        result = self._map(
            "The supplied catalog does not list a sale price.",
            ["**Owl Beam** (SKU OSC-SMH-009) — $85.54, 259 units in stock."],
        )

        assert result.verdict == ClaimVerdict.INSUFFICIENT_EVIDENCE

    def test_two_fields_at_once_are_not_decided_by_one(self) -> None:
        """ "a price or stock" was affirmed off a stock-only row because only
        the first field was checked -- and stock is plainly listed, so the
        claim is false."""
        result = self._map(
            "The supplied catalog does not list a price or stock.",
            ["**Owl Beam** (SKU OSC-SMH-009) — 259 units in stock."],
        )

        assert result.verdict == ClaimVerdict.INSUFFICIENT_EVIDENCE


class TestUncertaintyClassificationIsWholeClaim:
    """Review of e38e56a: the pre-dispatch shortcut matched anywhere in the
    claim, so a sentence that also carried an assertion was classified
    non-checkable and never dispatched -- the blanket exemption issue #9
    exists to prevent, arriving through the uncertainty door."""

    @pytest.mark.parametrize(
        "text",
        [
            "I can't determine the price, but it has 999 units in stock.",
            "The catalog says 'I can't determine the price'.",
        ],
    )
    def test_a_claim_carrying_an_assertion_is_still_checkable(self, text: str) -> None:
        from core.evidence import speaker_uncertainty

        assert speaker_uncertainty(text) is False

    @pytest.mark.parametrize(
        "text",
        [
            "I can't determine the price from the supplied information.",
            "I cannot tell whether it is portable.",
            "We are unable to confirm the stock level.",
        ],
    )
    def test_a_whole_claim_of_uncertainty_is_still_classified(self, text: str) -> None:
        from core.evidence import speaker_uncertainty

        assert speaker_uncertainty(text) is True

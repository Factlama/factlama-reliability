"""REL-05: evidence engine. `SimpleEvidenceMapper`'s golden cases and
`EvidenceRetriever`'s port contract (evidence-engine.md: "Retrieval is an
optional EvidenceRetriever port ... No vector database is an MVP
dependency" -- there is deliberately no concrete implementation yet).
"""

import pytest

from core.evidence import EvidenceRetriever, SimpleEvidenceMapper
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

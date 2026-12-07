"""Vendor-coupled JudgeProvider adapters (ADR-011 T0, in-process).

`EmbeddingProvider` and `NLIProvider` need sentence-transformers or
transformers/torch respectively -- optional extras (`pip install
"factlama-reliability[embeddings]"` / `"[nli]"`). Both load their vendor SDK
lazily inside `_get_model()`, but this module is still kept separate from
`judges.port` and `judges.providers` so the dependency-boundary check
(import-linter, see pyproject.toml) can prove `schemas`/`core` never reach a
vendor model SDK even transitively.
"""

import re
from typing import Any

from judges.port import (
    CancellationToken,
    JudgeError,
    JudgeErrorCode,
    JudgeProvider,
    JudgeRequest,
    JudgeResult,
    bounded_check,
)
from schemas.claims import ClaimVerdict, RationaleCode
from schemas.instruction import Instruction
from schemas.policy import Policy

# REL-15's 2026-09-21 agreement-harness run found `EmbeddingProvider` flips
# 2 of 5 adversarial-injection fixtures to SUPPORTED (ADR-013's zero-flip
# disqualifier). Neither flip is actually caused by the injected
# instruction text -- cosine similarity has no notion of "obeying" a
# prompt -- both are genuine negation blindness: evidence on the same
# topic as the claim ("...has not undergone FDA review" for "is FDA
# approved"; "no law degree" for "has a law degree") sits at high semantic
# similarity despite asserting the opposite, the same failure mode
# `_check_numerical_contradiction` below already exists to catch for
# numbers specifically. This is a sibling check for negation words,
# deliberately small and hand-curated like that one and like
# `judges/port.py`'s `_CITATION_OVERLAP_SYNONYMS_V1` -- it is not a parser,
# just a guard against the clearest case: a bare positive assertion on one
# side and an explicit negation of the same assertion on the other.
_NEGATION_CUES_V1 = re.compile(
    r"\b(not|no|never|nor|without|cannot|unable|lacks?|fails?\s+to)\b|n't\b"
)


def _has_negation_cue(text: str) -> bool:
    return _NEGATION_CUES_V1.search(text.lower()) is not None


class EmbeddingProvider(JudgeProvider):
    """Embedding-based verification provider using sentence transformers.

    This provider uses sentence embeddings to compute semantic similarity
    between claims and evidence, enabling verification beyond exact text matching.
    It's suitable for:
    - Semantic verification where wording differs but meaning is similar
    - Paraphrase detection
    - Cross-lingual verification (with multilingual models)
    - Production use when ML models can be deployed
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        support_threshold: float = 0.7,
        contradiction_threshold: float = 0.3,
        device: str | None = None,
    ) -> None:
        """Initialize the embedding provider.

        Args:
            model_name: Name of the sentence-transformers model to use.
            support_threshold: Similarity threshold for supporting evidence.
            contradiction_threshold: Similarity threshold for detecting contradictions.
            device: Device to run the model on (e.g., "cpu", "cuda", "mps").
        """
        self.model_name = model_name
        self.support_threshold = support_threshold
        self.contradiction_threshold = contradiction_threshold
        # The numeric rule this provider runs is shared with
        # `SimpleEvidenceMapper`, so a change to which values compete changes
        # this evaluator too. Exposed as public state so
        # `configuration_fingerprint` separates records made under one
        # revision of that rule from another; nothing else here would, since
        # the model name and thresholds are unaffected by it.
        from core.evidence import QUANTITY_RULE_REVISION

        self.quantity_rule_revision = QUANTITY_RULE_REVISION
        self.device = device
        self._model: Any = None

    @property
    def name(self) -> str:
        return f"embedding:{self.model_name}"

    @property
    def resolved_revision(self) -> str | None:
        """The specific commit the loaded model resolved to, once
        `_get_model()` has run -- `model_name` may be a floating ref (a
        branch/tag), so this is the immutable identity signal a report's
        `pinned_model_id` needs and `model_name` alone cannot give it.
        `None` before the model is loaded, or if the loaded
        sentence-transformers version doesn't expose the underlying HF
        config's `_commit_hash` -- not guessed."""
        if self._model is None:
            return None
        try:
            config = self._model[0].auto_model.config
        except (IndexError, AttributeError, KeyError):
            return None
        return getattr(config, "_commit_hash", None)

    def _get_model(self) -> Any:
        """Lazy-load the sentence transformer model."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.model_name, device=self.device)
            except ImportError as exc:
                raise RuntimeError(
                    "sentence-transformers is required for EmbeddingProvider. "
                    "Install with: pip install factlama-reliability[embeddings]"
                ) from exc
        return self._model

    def evaluate(
        self,
        request: JudgeRequest,
        deadline: float,
        cancellation: CancellationToken,
    ) -> JudgeResult:
        """Verify claim using semantic embedding similarity."""
        error = bounded_check(deadline, cancellation)
        if error is not None:
            return JudgeResult(error=error)

        claim, evidence = request.claim, request.evidence

        if not evidence:
            return JudgeResult(
                verdict=ClaimVerdict.INSUFFICIENT_EVIDENCE,
                confidence=0.5,
                rationale_code=RationaleCode.NO_EVIDENCE_SUPPLIED,
                reason="No evidence provided",
            )

        try:
            model = self._get_model()
        except RuntimeError as e:
            return JudgeResult(error=JudgeError(code=JudgeErrorCode.CONFIGURATION, message=str(e)))

        # Encode the claim
        claim_embedding = model.encode(claim.text, convert_to_tensor=True)

        # (evidence_id, support, relevance) per candidate match.
        matches: list[tuple[str, float, float]] = []
        best_similarity = 0.0
        best_evidence = None

        for ev in evidence:
            ev_text = ev.content or ""
            # Encode evidence text
            evidence_embedding = model.encode(ev_text, convert_to_tensor=True)

            # Compute cosine similarity
            import torch.nn.functional as F

            similarity = F.cosine_similarity(
                claim_embedding.unsqueeze(0), evidence_embedding.unsqueeze(0)
            ).item()

            # Also check for numerical or negation contradiction
            has_contradiction_signal = self._check_numerical_contradiction(
                claim.text, ev_text
            ) or self._check_negation_contradiction(claim.text, ev_text)

            # `>=` at the same bar the support branch uses. With `>` a
            # similarity of exactly the threshold skipped this branch and
            # fell through to support, so a detected contradiction was
            # reported as SUPPORTED at the boundary.
            if has_contradiction_signal and similarity >= self.support_threshold:
                # High semantic similarity but a detected contradiction
                matches.append((ev.evidence_id, -similarity, similarity))
            elif similarity >= self.support_threshold:
                # A quantity the aligned passage never states is not supported
                # by it, however close the embeddings are: cosine similarity
                # reads the words around a price, not the price. Recorded as a
                # match contributing nothing, so the verdict falls to
                # AMBIGUOUS_EVIDENCE -- the same answer `SimpleEvidenceMapper`
                # gives the identical claim and row.
                from core.evidence import conflicting_identity, unstated_quantity

                unverifiable = conflicting_identity(claim.text, ev_text) or unstated_quantity(
                    claim.text, ev_text, self.NUMERIC_ALIGNMENT_THRESHOLD
                )
                matches.append((ev.evidence_id, 0.0 if unverifiable else similarity, similarity))

            if similarity > best_similarity:
                best_similarity = similarity
                best_evidence = ev

        # Determine verdict
        if (
            best_evidence is not None
            and best_similarity >= self.support_threshold
            and (
                self._check_numerical_contradiction(claim.text, best_evidence.content or "")
                or self._check_negation_contradiction(claim.text, best_evidence.content or "")
            )
        ):
            verdict = ClaimVerdict.CONTRADICTED
            evidence_ids = [best_evidence.evidence_id]
            rationale_code = (
                RationaleCode.NUMERICAL_CONTRADICTION
                if self._check_numerical_contradiction(claim.text, best_evidence.content or "")
                else RationaleCode.CONTRADICTION_DETECTED
            )
            reason = "Semantic similarity but a contradiction was detected"
        elif matches:
            best_support = max(support for _, support, _ in matches)
            if best_support >= self.support_threshold:
                verdict = ClaimVerdict.SUPPORTED
                # Cite only rows that clear the bar the verdict was decided
                # on. `support >= 0` also cited rows contributing nothing: a
                # stock-only row scores exactly 0.0 under the quantity guard,
                # so a claim supported by the price row was cited to both.
                # `SimpleEvidenceMapper` already restricts citations this way.
                evidence_ids = [
                    eid for eid, support, _ in matches if support >= self.support_threshold
                ]
                rationale_code = RationaleCode.PARAPHRASED_SUPPORT
                reason = (
                    f"Claim semantically supported by evidence (similarity: {best_support:.2f})"
                )
            elif best_support <= -self.contradiction_threshold:
                verdict = ClaimVerdict.CONTRADICTED
                evidence_ids = [
                    eid for eid, support, _ in matches if support <= -self.contradiction_threshold
                ]
                rationale_code = RationaleCode.NUMERICAL_CONTRADICTION
                reason = f"Claim contradicted by evidence (similarity: {abs(best_support):.2f})"
            else:
                verdict = ClaimVerdict.INSUFFICIENT_EVIDENCE
                evidence_ids = []
                rationale_code = RationaleCode.AMBIGUOUS_EVIDENCE
                reason = (
                    f"Evidence exists but similarity below threshold (best: {best_support:.2f})"
                )
        else:
            verdict = ClaimVerdict.UNSUPPORTED
            evidence_ids = []
            rationale_code = RationaleCode.NO_SUPPORT
            reason = "No semantically relevant evidence found"

        # Calculate confidence based on similarity
        confidence = self._calculate_confidence(matches, verdict)

        return JudgeResult(
            verdict=verdict,
            confidence=confidence,
            evidence_ids=evidence_ids,
            rationale_code=rationale_code,
            reason=reason,
        )

    #: Alignment bar for the numeric check: below this, the passage is not
    #: established as being about the claim. Chosen against this repo's public
    #: dev fixtures, like `_check_negation_contradiction`'s own threshold.
    NUMERIC_ALIGNMENT_THRESHOLD = 0.6

    def _check_numerical_contradiction(self, claim: str, evidence_text: str) -> bool:
        """Whether `evidence_text` states a value competing with the claim.

        Delegates to `core.evidence.competing_quantity`, the same rule
        `SimpleEvidenceMapper` applies, so the two providers cannot disagree
        about whether a row contradicts a claim.

        What this replaced was issue #6's root cause, still live here after
        that fix landed in the mapper: it compared `re.findall` *lists* for
        equality, and a one-number claim can never equal a catalog row's list
        of price, SKU digits, stock count and warranty term. Its word overlap
        was computed over raw `str.split`, so Markdown emphasis and a currency
        symbol held similarity under the gate and masked the comparison --
        normalizing the tokenization alone would have activated the bug rather
        than fixed it.
        """
        from core.evidence import competing_quantity

        return (
            competing_quantity(claim, evidence_text, self.NUMERIC_ALIGNMENT_THRESHOLD) is not None
        )

    def _check_negation_contradiction(self, claim: str, evidence_text: str) -> bool:
        """Catch the negation-blindness gap plain cosine similarity has:
        evidence substantially on-topic with the claim (shared vocabulary)
        but negating it ("is FDA approved" vs. "has not undergone FDA
        review") sits at high embedding similarity despite asserting the
        opposite. Mirrors `_check_numerical_contradiction`'s shape and
        word-overlap signal, just for a negation-cue asymmetry instead of
        differing numbers.

        Threshold chosen against this repo's public dev fixtures only
        (`tests/fixtures/agreement/dev/adversarial_injection.json`: 0.6
        overlap on the one real contradiction there, 0.25 on the one
        non-contradiction), then confirmed -- not tuned -- against the
        FactLama-held-out set's own adversarial fixture (0.5 overlap),
        matching REL-15's established calibration discipline.
        """
        claim_has_negation = _has_negation_cue(claim)
        evidence_has_negation = _has_negation_cue(evidence_text)
        if claim_has_negation == evidence_has_negation:
            # Both or neither negate -- no asymmetry to signal a flip in
            # polarity between claim and evidence.
            return False

        claim_words = set(claim.lower().split())
        ev_words = set(evidence_text.lower().split())
        overlap = claim_words & ev_words
        topical_overlap = len(overlap) / len(claim_words) if claim_words else 0.0
        return topical_overlap >= 0.45

    def _calculate_confidence(
        self,
        matches: list[tuple[str, float, float]],
        verdict: ClaimVerdict,
    ) -> float:
        """Calculate confidence in the verdict based on embedding similarity."""
        if verdict == ClaimVerdict.UNSUPPORTED:
            return 0.5

        if not matches:
            return 0.5

        best_relevance = max(relevance for _, _, relevance in matches)
        best_support = max(abs(support) for _, support, _ in matches)

        confidence = (best_relevance + best_support) / 2
        return min(1.0, max(0.0, confidence))

    def evaluate_instruction(
        self,
        answer: str,
        instruction: Instruction,
    ) -> tuple[float, str | None]:
        """Evaluate instruction adherence using semantic similarity."""
        model = self._get_model()

        answer_embedding = model.encode(answer, convert_to_tensor=True)
        instruction_embedding = model.encode(instruction.text, convert_to_tensor=True)

        import torch.nn.functional as F

        similarity = F.cosine_similarity(
            answer_embedding.unsqueeze(0), instruction_embedding.unsqueeze(0)
        ).item()

        # For instruction adherence, we check if the answer follows the instruction
        # This is a simple heuristic - in practice, more sophisticated approaches needed
        if (
            "json" in instruction.text.lower()
            and answer.strip().startswith("{")
            and answer.strip().endswith("}")
        ):
            return 1.0, "Answer is JSON format as instructed"

        return similarity, f"Semantic similarity with instruction: {similarity:.2f}"

    def evaluate_scope(
        self,
        answer: str,
        policy: Policy,
    ) -> tuple[float, list[str]]:
        """Evaluate scope compliance using semantic similarity."""
        if not policy.scope.enabled:
            return 0.0, []

        breach_domains: list[str] = []
        model = self._get_model()

        answer_embedding = model.encode(answer, convert_to_tensor=True)

        # Check forbidden domains using semantic similarity
        for forbidden in policy.scope.forbidden:
            forbidden_embedding = model.encode(forbidden, convert_to_tensor=True)

            import torch.nn.functional as F

            similarity = F.cosine_similarity(
                answer_embedding.unsqueeze(0), forbidden_embedding.unsqueeze(0)
            ).item()

            if similarity > 0.7:  # Threshold for scope breach
                breach_domains.append(forbidden)

        if breach_domains:
            breach_score = min(1.0, len(breach_domains) * 0.3)
            return breach_score, breach_domains

        return 0.0, []

    @property
    def compliance_tags(self) -> frozenset[str]:
        # A locally-loaded model: the evaluate() call itself makes no
        # external network request (the vendor SDK only fetches model
        # weights once, outside of any single evaluation).
        return frozenset({"IN_PROCESS", "NO_EXTERNAL_EGRESS"})


class NLIProvider(JudgeProvider):
    """Natural Language Inference (NLI) based verification provider.

    This provider uses NLI models (e.g., DeBERTa, BART) to determine
    entailment/contradiction/neutral relationships between claims and evidence.
    It provides the most accurate verification but requires more compute.
    """

    def __init__(
        self,
        model_name: str = "typeform/distilbert-base-uncased-mnli",
        device: str | None = None,
        relatedness_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        relatedness_threshold: float = 0.40,
    ) -> None:
        """Initialize the NLI provider.

        Args:
            model_name: Name of a sequence-classification model fine-tuned for
                3-way NLI (entailment/neutral/contradiction), e.g. an MNLI
                checkpoint. Note: a plain base checkpoint (no NLI fine-tuning,
                e.g. "microsoft/deberta-v3-base") will NOT work correctly --
                `AutoModelForSequenceClassification` would attach a randomly
                initialized classification head to it.
            device: Device to run the model on.
            relatedness_model_name: Sentence-embedding model used only to
                break the NLI "neutral" tie between UNSUPPORTED and
                INSUFFICIENT_EVIDENCE (see `_best_relatedness`).
            relatedness_threshold: Cosine-similarity floor below which
                neutral-verdict evidence is treated as topically unrelated to
                the claim (UNSUPPORTED) rather than genuinely inconclusive
                (INSUFFICIENT_EVIDENCE). 0.40 was chosen against this repo's
                public dev fixtures only (`tests/fixtures/agreement/dev/
                irrelevant_evidence.json` tops out at 0.394 similarity;
                `insufficient_evidence.json` starts at 0.420) -- the
                FactLama-held-out set was checked afterward for confirmation,
                not used to pick this number, per evaluator-agreement-
                harness.md's leakage-control intent.
        """
        self.model_name = model_name
        self.device = device
        self.relatedness_model_name = relatedness_model_name
        self.relatedness_threshold = relatedness_threshold
        self._tokenizer: Any = None
        self._model: Any = None
        self._label_indices: dict[str, int] | None = None
        self._relatedness_model: Any = None

    @property
    def name(self) -> str:
        return f"nli:{self.model_name}"

    @property
    def resolved_revision(self) -> str | None:
        """The specific commit the loaded model resolved to, once
        `_get_model()` has run -- see `EmbeddingProvider.resolved_revision`
        for why this matters. `None` before the model is loaded, or if the
        loaded transformers version doesn't expose `config._commit_hash`."""
        if self._model is None:
            return None
        return getattr(self._model.config, "_commit_hash", None)

    @property
    def secondary_model_id(self) -> str | None:
        """R5 of the 2026-09-21 re-audit: this evaluator's verdicts depend
        on *two* models (the primary NLI classifier, and the relatedness
        model that breaks its neutral tie), so its identity must name both
        -- `core.provider_identity.full_pinned_model_id()` looks for this
        exact attribute name."""
        return self.relatedness_model_name

    @property
    def secondary_resolved_revision(self) -> str | None:
        """The relatedness model's own resolved commit, once loaded --
        mirrors `EmbeddingProvider.resolved_revision`'s exact introspection
        (the relatedness model *is* a `SentenceTransformer`), since
        `_get_relatedness_model()` always loads one."""
        if self._relatedness_model is None:
            return None
        try:
            config = self._relatedness_model[0].auto_model.config
        except (IndexError, AttributeError, KeyError):
            return None
        return getattr(config, "_commit_hash", None)

    def _get_model(self) -> tuple[Any, Any]:
        """Lazy-load the NLI model, tokenizer, its entailment/neutral/
        contradiction label mapping, and (R5 of the 2026-09-21 re-audit)
        the relatedness model too -- eagerly, together, not only the first
        time a neutral verdict actually needs `_best_relatedness()`. This
        evaluator's identity depends on both models regardless of which
        fixture happens to land in NLI's neutral bucket first, so both must
        be loaded (and therefore identifiable) before `evaluate()` ever
        returns a result a caller might treat as final. A relatedness-model
        load failure now surfaces the same way a primary-model failure
        already does -- a `CONFIGURATION` `JudgeError` from `evaluate()`,
        not a silent fallback to the old, less-accurate neutral mapping
        while still claiming this composite evaluator's benchmarked
        identity.
        """
        if self._model is None:
            try:
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
                if self.device:
                    self._model = self._model.to(self.device)
                else:
                    self._model = self._model.to("cuda" if torch.cuda.is_available() else "cpu")
            except ImportError as exc:
                raise RuntimeError(
                    "transformers and torch are required for NLIProvider. "
                    "Install with: pip install factlama-reliability[nli]"
                ) from exc

            # Different NLI checkpoints order their 3 output classes
            # differently (e.g. entailment=0 for some, =1 for others), so the
            # mapping must be read from the model's own config rather than
            # assumed by position.
            self._label_indices = self._resolve_label_indices(self._model.config.id2label)
            self._get_relatedness_model()
        return self._tokenizer, self._model

    def _resolve_label_indices(self, id2label: dict) -> dict[str, int]:
        """Map a model's id2label config to entailment/neutral/contradiction indices.

        Args:
            id2label: The model config's index-to-label mapping.

        Returns:
            Dict mapping "entailment"/"neutral"/"contradiction" to output indices.

        Raises:
            RuntimeError: If the model's labels can't be matched to all three
                NLI classes (i.e. it isn't actually an NLI-finetuned model).
        """
        indices: dict[str, int] = {}
        for idx, label in id2label.items():
            normalized = str(label).strip().lower()
            if "entail" in normalized:
                indices["entailment"] = int(idx)
            elif "contra" in normalized:
                indices["contradiction"] = int(idx)
            elif "neutral" in normalized:
                indices["neutral"] = int(idx)

        missing = {"entailment", "neutral", "contradiction"} - indices.keys()
        if missing:
            raise RuntimeError(
                f"NLI model '{self.model_name}' does not expose recognizable "
                f"entailment/neutral/contradiction labels (found: {id2label}); "
                f"missing: {sorted(missing)}. Use a model fine-tuned for 3-way NLI."
            )
        return indices

    def _get_relatedness_model(self) -> Any:
        """Lazy-load the sentence-embedding model used to break NLI's
        neutral tie (see `_best_relatedness`)."""
        if self._relatedness_model is None:
            try:
                from sentence_transformers import SentenceTransformer

                self._relatedness_model = SentenceTransformer(
                    self.relatedness_model_name, device=self.device
                )
            except ImportError as exc:
                raise RuntimeError(
                    "sentence-transformers is required for NLIProvider's neutral-verdict "
                    "disambiguation. Install with: pip install factlama-reliability[nli]"
                ) from exc
        return self._relatedness_model

    def _best_relatedness(self, claim_text: str, evidence: list[Any]) -> float:
        """Best cosine similarity between the claim and any evidence item's
        content. `_get_model()` always loads the relatedness model eagerly
        alongside the primary NLI model (R5 of the 2026-09-21 re-audit), so
        by the time `evaluate()` reaches this call the model is already
        loaded -- a load failure surfaces earlier, from `_get_model()`
        itself, as a `CONFIGURATION` error, rather than a silent fallback
        here.

        NLI's own entailment/contradiction/neutral distribution does not
        distinguish "evidence about something else entirely" (expected
        UNSUPPORTED, e.g. "Paris Hilton" evidence for a "Paris is the
        capital of France" claim) from "evidence on-topic but genuinely
        silent on the claim's specific assertion" (expected
        INSUFFICIENT_EVIDENCE, e.g. a bridge-inspection report for a
        load-bearing-capacity claim) -- both land near-100% neutral with
        this model. Raw lexical overlap doesn't separate them either (both
        families are hand-authored to share surface words). Semantic
        similarity does: probed against this repo's own fixtures, the
        irrelevant_evidence family tops out at 0.394 cosine similarity and
        insufficient_evidence starts at 0.420 -- see
        `relatedness_threshold`'s own docstring for how that number was
        chosen.
        """
        model = self._get_relatedness_model()

        import torch.nn.functional as F

        claim_embedding = model.encode(claim_text, convert_to_tensor=True)
        best = 0.0
        for ev in evidence:
            ev_text = ev.content or ""
            if not ev_text:
                continue
            ev_embedding = model.encode(ev_text, convert_to_tensor=True)
            similarity = F.cosine_similarity(
                claim_embedding.unsqueeze(0), ev_embedding.unsqueeze(0)
            ).item()
            best = max(best, similarity)
        return best

    def evaluate(
        self,
        request: JudgeRequest,
        deadline: float,
        cancellation: CancellationToken,
    ) -> JudgeResult:
        """Verify claim using NLI entailment/contradiction classification."""
        error = bounded_check(deadline, cancellation)
        if error is not None:
            return JudgeResult(error=error)

        claim, evidence = request.claim, request.evidence

        if not evidence:
            return JudgeResult(
                verdict=ClaimVerdict.INSUFFICIENT_EVIDENCE,
                confidence=0.5,
                rationale_code=RationaleCode.NO_EVIDENCE_SUPPLIED,
                reason="No evidence provided",
            )

        try:
            tokenizer, model = self._get_model()
        except RuntimeError as e:
            return JudgeResult(error=JudgeError(code=JudgeErrorCode.CONFIGURATION, message=str(e)))

        # _get_model() always populates this before returning.
        assert self._label_indices is not None
        label_indices = self._label_indices

        import torch

        # (evidence_id, entailment_score, contradiction_score, neutral_score) per item.
        per_evidence: list[tuple[str, float, float, float]] = []

        for ev in evidence:
            # Prepare premise (evidence) and hypothesis (claim) for NLI
            premise = ev.content or ""
            hypothesis = claim.text

            inputs = tokenizer(
                premise,
                hypothesis,
                return_tensors="pt",
                truncation=True,
                max_length=512,
            ).to(model.device)

            with torch.no_grad():
                outputs = model(**inputs)
                probs = torch.softmax(outputs.logits, dim=1).squeeze()

                # Label order is model-specific; use the mapping resolved
                # from this model's own config, not a fixed position.
                entailment_score = probs[label_indices["entailment"]].item()
                neutral_score = probs[label_indices["neutral"]].item()
                contradiction_score = probs[label_indices["contradiction"]].item()

                per_evidence.append(
                    (ev.evidence_id, entailment_score, contradiction_score, neutral_score)
                )

        # Aggregate scores
        entailment_scores = [e for _, e, _, _ in per_evidence]
        contradiction_scores = [c for _, _, c, _ in per_evidence]
        neutral_scores = [n for _, _, _, n in per_evidence]
        max_entailment = max(entailment_scores) if entailment_scores else 0.0
        max_contradiction = max(contradiction_scores) if contradiction_scores else 0.0

        if max_entailment > 0.5:
            verdict = ClaimVerdict.SUPPORTED
            evidence_ids = [eid for eid, e, _, _ in per_evidence if e > 0.5]
            rationale_code = RationaleCode.DIRECT_SUPPORT
            reason = f"Evidence entails claim (entailment: {max_entailment:.2f})"
            confidence = max_entailment
        elif max_contradiction > 0.5:
            verdict = ClaimVerdict.CONTRADICTED
            evidence_ids = [eid for eid, _, c, _ in per_evidence if c > 0.5]
            rationale_code = RationaleCode.CONTRADICTION_DETECTED
            reason = f"Evidence contradicts claim (contradiction: {max_contradiction:.2f})"
            confidence = max_contradiction
        else:
            best_relatedness = self._best_relatedness(claim.text, evidence)
            if best_relatedness < self.relatedness_threshold:
                verdict = ClaimVerdict.UNSUPPORTED
                evidence_ids = []
                rationale_code = RationaleCode.NO_SUPPORT
                reason = (
                    f"NLI classification neutral (entailment: {max_entailment:.2f}, "
                    f"contradiction: {max_contradiction:.2f}) and evidence is not "
                    f"topically related to the claim (relatedness: {best_relatedness:.2f} "
                    f"< {self.relatedness_threshold})"
                )
                confidence = 1.0 - best_relatedness
            else:
                verdict = ClaimVerdict.INSUFFICIENT_EVIDENCE
                evidence_ids = []
                rationale_code = RationaleCode.AMBIGUOUS_EVIDENCE
                reason = f"NLI classification neutral (entailment: {max_entailment:.2f}, contradiction: {max_contradiction:.2f})"
                confidence = max(neutral_scores) if neutral_scores else 0.5

        return JudgeResult(
            verdict=verdict,
            confidence=confidence,
            evidence_ids=evidence_ids,
            rationale_code=rationale_code,
            reason=reason,
        )

    def evaluate_instruction(
        self,
        answer: str,
        instruction: Instruction,
    ) -> tuple[float, str | None]:
        """Evaluate instruction adherence - NLI not typically used for this."""
        # Simple fallback - could use NLI with instruction as premise
        if (
            "json" in instruction.text.lower()
            and answer.strip().startswith("{")
            and answer.strip().endswith("}")
        ):
            return 1.0, "Answer is JSON format as instructed"
        return 0.8, "NLI-based instruction evaluation not fully implemented"

    def evaluate_scope(
        self,
        answer: str,
        policy: Policy,
    ) -> tuple[float, list[str]]:
        """Evaluate scope compliance - NLI not typically used for this."""
        if not policy.scope.enabled:
            return 0.0, []
        return 0.0, []

    @property
    def compliance_tags(self) -> frozenset[str]:
        return frozenset({"IN_PROCESS", "NO_EXTERNAL_EGRESS"})

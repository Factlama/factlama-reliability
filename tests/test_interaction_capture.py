"""ADR-024 Phase 3: `core.interaction_capture.build_interaction_snapshots`.

Drives a real `Verifier` (with a small scripted `JudgeProvider`) to produce
real `VerificationRequest`/`VerificationResult` pairs, rather than
hand-building the nested `ClaimVerification`/`Attempt` objects -- matching
this repo's own preference for exercising real behavior over approximating
it, and avoiding tests that pass against a shape dispatch_claims() does not
actually produce.
"""

from datetime import datetime, timezone

from core.interaction_capture import build_interaction_snapshots
from core.verifier import Verifier
from judges.port import (
    CancellationToken,
    JudgeError,
    JudgeErrorCode,
    JudgeProvider,
    JudgeRequest,
    JudgeResult,
)
from schemas.citation import Citation
from schemas.claims import ClaimVerdict, RationaleCode
from schemas.evidence import Evidence
from schemas.interaction_snapshot import AttemptErrorCode, ContentAvailability
from schemas.verification import AbstentionReason, VerificationRequest


class _ScriptedProvider(JudgeProvider):
    """Returns a pre-scripted `JudgeResult` per claim_id -- lets a test
    control exactly which claims succeed/fail without depending on any
    real text-matching heuristic."""

    def __init__(self, outcomes: dict[str, JudgeResult]) -> None:
        self._outcomes = outcomes

    @property
    def name(self) -> str:
        return "scripted"

    def evaluate(
        self, request: JudgeRequest, deadline: float, cancellation: CancellationToken
    ) -> JudgeResult:
        return self._outcomes[request.claim.claim_id]


def _request(**overrides: object) -> VerificationRequest:
    kwargs: dict[str, object] = {
        "request_id": "req_001",
        "project_id": "proj_test",
        "application_id": "app_test",
        "answer": "irrelevant -- claims are supplied explicitly",
    }
    kwargs.update(overrides)
    return VerificationRequest(**kwargs)


def test_full_pool_evidence_captured_for_every_attempt() -> None:
    evidence = [
        Evidence(evidence_id="doc-1", content="Acme was founded in 2018."),
        Evidence(evidence_id="doc-2", content="Acme is headquartered in Reno."),
    ]
    request = _request(
        claims=[{"claim_id": "c1", "text": "Acme was founded in 2018."}],
        evidence=evidence,
    )
    provider = _ScriptedProvider(
        {
            "c1": JudgeResult(
                verdict=ClaimVerdict.SUPPORTED,
                evidence_ids=["doc-1"],
                rationale_code=RationaleCode.DIRECT_SUPPORT,
            )
        }
    )
    result = Verifier(model_provider=provider).verify(request, tenant_id="t1")

    snapshots = build_interaction_snapshots(request, result)
    assert len(snapshots) == 1
    claim_id, snapshot = snapshots[0]
    assert claim_id == "c1"
    assert snapshot.claim_text_status == ContentAvailability.PRESENT
    assert snapshot.claim_text == "Acme was founded in 2018."
    assert len(snapshot.attempts) == 1
    attempt = snapshot.attempts[0]
    assert attempt.verdict == ClaimVerdict.SUPPORTED
    assert attempt.error is None
    assert attempt.evidence_sent_status == ContentAvailability.PRESENT
    assert {item.evidence_id for item in attempt.evidence_sent} == {"doc-1", "doc-2"}
    assert attempt.evidence_cited_status == ContentAvailability.PRESENT
    assert attempt.evidence_cited_ids == ["doc-1"]
    assert snapshot.final_verdict == ClaimVerdict.SUPPORTED
    assert snapshot.final_evidence_ids == ["doc-1"]


def test_failed_attempt_captures_error_not_a_fabricated_verdict() -> None:
    evidence = [Evidence(evidence_id="doc-1", content="Some evidence.")]
    request = _request(
        claims=[{"claim_id": "c1", "text": "A claim."}],
        evidence=evidence,
    )
    provider = _ScriptedProvider(
        {"c1": JudgeResult(error=JudgeError(code=JudgeErrorCode.TIMEOUT, message="too slow"))}
    )
    result = Verifier(model_provider=provider).verify(request, tenant_id="t1")

    snapshots = build_interaction_snapshots(request, result)
    assert len(snapshots) == 1
    _, snapshot = snapshots[0]
    attempt = snapshot.attempts[0]
    # dispatch_claims() fabricates INSUFFICIENT_EVIDENCE/PROVIDER_DISPATCH_FAILED
    # on the ContributingJudgment for a dispatch failure -- this must not
    # leak through as a real verdict here.
    assert attempt.verdict is None
    assert attempt.error == AttemptErrorCode.TIMEOUT
    # The full pool was still sent before the provider failed.
    assert attempt.evidence_sent_status == ContentAvailability.PRESENT
    assert {item.evidence_id for item in attempt.evidence_sent} == {"doc-1"}
    # No real judge output exists to have cited anything.
    assert attempt.evidence_cited_status == ContentAvailability.NOT_CAPTURED
    assert attempt.evidence_cited_ids is None


def test_caller_citations_matched_to_claim_or_general() -> None:
    request = _request(
        claims=[
            {"claim_id": "c1", "text": "Claim one."},
            {"claim_id": "c2", "text": "Claim two."},
        ],
        evidence=[Evidence(evidence_id="doc-1", content="Evidence.")],
        citations=[
            Citation(citation_id="cit-specific", claim_id="c1", evidence_id="doc-1"),
            Citation(citation_id="cit-general", claim_id=None, evidence_id="doc-1"),
            Citation(citation_id="cit-other-claim", claim_id="c2", evidence_id="doc-1"),
        ],
    )
    provider = _ScriptedProvider(
        {
            "c1": JudgeResult(
                verdict=ClaimVerdict.SUPPORTED,
                evidence_ids=["doc-1"],
                rationale_code=RationaleCode.DIRECT_SUPPORT,
            ),
            "c2": JudgeResult(
                verdict=ClaimVerdict.SUPPORTED,
                evidence_ids=["doc-1"],
                rationale_code=RationaleCode.DIRECT_SUPPORT,
            ),
        }
    )
    result = Verifier(model_provider=provider).verify(request, tenant_id="t1")

    snapshots = dict(build_interaction_snapshots(request, result))
    c1_citation_ids = {c.citation_id for c in snapshots["c1"].caller_citations}
    assert c1_citation_ids == {"cit-specific", "cit-general"}
    c2_citation_ids = {c.citation_id for c in snapshots["c2"].caller_citations}
    assert c2_citation_ids == {"cit-general", "cit-other-claim"}
    assert snapshots["c1"].caller_citations_status == ContentAvailability.PRESENT


def test_evidence_reference_with_document_id_is_mapped() -> None:
    evidence = [Evidence(evidence_id="doc-2", reference={"document_id": "real-doc-id"})]
    request = _request(
        claims=[{"claim_id": "c1", "text": "A claim."}],
        evidence=evidence,
    )
    provider = _ScriptedProvider(
        {
            "c1": JudgeResult(
                verdict=ClaimVerdict.UNSUPPORTED, rationale_code=RationaleCode.NO_SUPPORT
            )
        }
    )
    result = Verifier(model_provider=provider).verify(request, tenant_id="t1")

    snapshots = build_interaction_snapshots(request, result)
    _, snapshot = snapshots[0]
    evidence_by_id = {item.evidence_id: item for item in snapshot.attempts[0].evidence_sent}
    assert evidence_by_id["doc-2"].evidence.reference.document_id == "real-doc-id"


def test_evidence_reference_without_document_id_is_not_invented() -> None:
    """ADR-024 Phase 3 followup review finding 5: a reference shape this
    allowlist has no defined mapping for (e.g. `{bucket, key}`, carrying no
    `document_id`) must be marked `NOT_CAPTURED`, never `PRESENT` with a
    fabricated `document_id` (the old behavior silently invented one from
    `evidence_id`, discarding the real, if unmapped, location)."""
    evidence = [Evidence(evidence_id="doc-1", reference={"bucket": "b", "key": "k"})]
    request = _request(
        claims=[{"claim_id": "c1", "text": "A claim."}],
        evidence=evidence,
    )
    provider = _ScriptedProvider(
        {
            "c1": JudgeResult(
                verdict=ClaimVerdict.UNSUPPORTED, rationale_code=RationaleCode.NO_SUPPORT
            )
        }
    )
    result = Verifier(model_provider=provider).verify(request, tenant_id="t1")

    snapshots = build_interaction_snapshots(request, result)
    _, snapshot = snapshots[0]
    evidence_by_id = {item.evidence_id: item for item in snapshot.attempts[0].evidence_sent}
    assert evidence_by_id["doc-1"].status == ContentAvailability.NOT_CAPTURED
    assert evidence_by_id["doc-1"].evidence is None


def test_abstained_result_produces_no_snapshots() -> None:
    request = _request(claims=[{"claim_id": "c1", "text": "A claim."}])
    result = Verifier().abstained_result(
        "t1",
        datetime.now(timezone.utc),
        request,
        reason=AbstentionReason.BUDGET_EXHAUSTED,
        error_label="BUDGET_EXHAUSTED",
        claim_count=1,
    )
    assert build_interaction_snapshots(request, result) == []


def test_source_uri_credentials_are_stripped() -> None:
    """ADR-024 Phase 3 followup review finding 2: a password embedded in
    `Evidence.source_uri`'s userinfo must never survive into
    `SnapshotEvidence.source_uri`."""
    marker = "REVIEW_PASSWORD_SENTINEL"
    evidence = [
        Evidence(
            evidence_id="doc-1",
            content="Evidence.",
            source_uri=f"https://user:{marker}@example.test/document",
        )
    ]
    request = _request(claims=[{"claim_id": "c1", "text": "A claim."}], evidence=evidence)
    provider = _ScriptedProvider(
        {
            "c1": JudgeResult(
                verdict=ClaimVerdict.UNSUPPORTED, rationale_code=RationaleCode.NO_SUPPORT
            )
        }
    )
    result = Verifier(model_provider=provider).verify(request, tenant_id="t1")

    snapshots = build_interaction_snapshots(request, result)
    _, snapshot = snapshots[0]
    source_uri = snapshot.attempts[0].evidence_sent[0].evidence.source_uri
    assert marker not in (source_uri or "")
    assert source_uri == "https://example.test/document"


def test_source_uri_query_and_fragment_are_dropped_unconditionally() -> None:
    """ADR-024 Phase 3 second followup review finding 1 (query/fragment
    credentials survived userinfo-only stripping) and third followup
    review finding 1 (a denylist of credential-shaped query parameter
    names is itself an unbounded, reactive surface -- `refresh_token` was
    an unlisted name that still leaked through it). Per the reviewer's
    explicit direction, the query string and fragment are now dropped
    unconditionally rather than selectively filtered -- there is no
    allowlist of "safe" parameter names either, since this function has
    no way to know which names are genuinely safe for an arbitrary
    caller-supplied evidence source. This is an acknowledged, intentional
    loss of any non-secret information the query string also carried
    (e.g. a page number) -- a caller needing that to survive capture must
    use `SnapshotEvidenceReference`/`Locator` instead."""
    marker = "QUERY_AUTH_SECRET_SENTINEL"
    evidence = [
        Evidence(
            evidence_id="doc-1",
            content="Evidence.",
            source_uri=f"https://example.test/doc?page=2&access_token={marker}#access_token={marker}",
        )
    ]
    request = _request(claims=[{"claim_id": "c1", "text": "A claim."}], evidence=evidence)
    provider = _ScriptedProvider(
        {
            "c1": JudgeResult(
                verdict=ClaimVerdict.UNSUPPORTED, rationale_code=RationaleCode.NO_SUPPORT
            )
        }
    )
    result = Verifier(model_provider=provider).verify(request, tenant_id="t1")

    snapshots = build_interaction_snapshots(request, result)
    _, snapshot = snapshots[0]
    source_uri = snapshot.attempts[0].evidence_sent[0].evidence.source_uri
    assert marker not in (source_uri or "")
    assert source_uri == "https://example.test/doc"


def test_source_uri_refresh_token_query_param_is_excluded() -> None:
    """ADR-024 Phase 3 third followup review: `refresh_token` (and any
    other unlisted credential-shaped name) is excluded structurally now,
    not because it was added to a denylist."""
    marker = "REFRESH_CREDENTIAL_SENTINEL"
    evidence = [
        Evidence(
            evidence_id="doc-1",
            content="Evidence.",
            source_uri=f"https://example.test/doc?page=2&refresh_token={marker}",
        )
    ]
    request = _request(claims=[{"claim_id": "c1", "text": "A claim."}], evidence=evidence)
    provider = _ScriptedProvider(
        {
            "c1": JudgeResult(
                verdict=ClaimVerdict.UNSUPPORTED, rationale_code=RationaleCode.NO_SUPPORT
            )
        }
    )
    result = Verifier(model_provider=provider).verify(request, tenant_id="t1")

    snapshots = build_interaction_snapshots(request, result)
    _, snapshot = snapshots[0]
    source_uri = snapshot.attempts[0].evidence_sent[0].evidence.source_uri
    assert marker not in (source_uri or "")


def test_oversized_evidence_content_is_marked_unavailable_not_truncated() -> None:
    """ADR-024 Phase 3 second followup review finding 2: oversized content
    must be marked `NOT_CAPTURED`, never silently truncated and still
    labeled `PRESENT` -- a truncated body no longer faithfully represents
    what the judge actually received. (It must also never raise
    ValidationError in the process -- the original followup review finding
    1 fix this preserves -- since that exception's own string form would
    embed the rejected raw input.)"""
    evidence = [Evidence(evidence_id="doc-1", content="x" * 100_000)]
    request = _request(claims=[{"claim_id": "c1", "text": "A claim."}], evidence=evidence)
    provider = _ScriptedProvider(
        {
            "c1": JudgeResult(
                verdict=ClaimVerdict.UNSUPPORTED, rationale_code=RationaleCode.NO_SUPPORT
            )
        }
    )
    result = Verifier(model_provider=provider).verify(request, tenant_id="t1")

    snapshots = build_interaction_snapshots(request, result)
    _, snapshot = snapshots[0]
    item = snapshot.attempts[0].evidence_sent[0]
    assert item.status == ContentAvailability.NOT_CAPTURED
    assert item.evidence is None


def test_invalid_citation_does_not_abort_capture_for_other_claims() -> None:
    """ADR-024 Phase 3 followup review finding 4: one claim's unrepresentable
    citation must not prevent capturing every other claim. ADR-024 Phase 3
    second followup review finding 3: that claim's own citation set must be
    reported `NOT_CAPTURED`, not a `PRESENT` empty list quietly missing the
    one citation that was actually supplied (a known-empty set misreported
    as confirmed-complete)."""
    from schemas.citation import Citation

    request = _request(
        claims=[
            {"claim_id": "c1", "text": "Claim one."},
            {"claim_id": "c2", "text": "Claim two."},
        ],
        evidence=[Evidence(evidence_id="doc-1", content="Evidence.")],
        citations=[Citation(citation_id="x" * 129, claim_id="c1", evidence_id="doc-1")],
    )
    provider = _ScriptedProvider(
        {
            "c1": JudgeResult(
                verdict=ClaimVerdict.SUPPORTED,
                evidence_ids=["doc-1"],
                rationale_code=RationaleCode.DIRECT_SUPPORT,
            ),
            "c2": JudgeResult(
                verdict=ClaimVerdict.SUPPORTED,
                evidence_ids=["doc-1"],
                rationale_code=RationaleCode.DIRECT_SUPPORT,
            ),
        }
    )
    result = Verifier(model_provider=provider).verify(request, tenant_id="t1")

    snapshots = dict(build_interaction_snapshots(request, result))
    assert "c2" in snapshots
    assert snapshots["c1"].caller_citations_status == ContentAvailability.NOT_CAPTURED
    assert snapshots["c1"].caller_citations is None
    assert snapshots["c2"].caller_citations_status == ContentAvailability.PRESENT
    assert snapshots["c2"].caller_citations == []


def test_citation_locator_failure_retains_citation_identity() -> None:
    """ADR-024 Phase 3 second followup review finding 3: a citation whose
    *locator* fails to construct (not its identity) must stay in the list
    -- only its own `locator_status` is marked unavailable -- and the
    surrounding list stays `PRESENT`, since every citation's identity is
    genuinely known."""
    from schemas.citation import Citation
    from schemas.citation import Locator as RequestLocator

    request = _request(
        claims=[{"claim_id": "c1", "text": "A claim."}],
        evidence=[Evidence(evidence_id="doc-1", content="Evidence.")],
        citations=[
            Citation(
                citation_id="cit-1",
                claim_id="c1",
                evidence_id="doc-1",
                locator=RequestLocator(section="x" * 257),
            )
        ],
    )
    provider = _ScriptedProvider(
        {
            "c1": JudgeResult(
                verdict=ClaimVerdict.SUPPORTED,
                evidence_ids=["doc-1"],
                rationale_code=RationaleCode.DIRECT_SUPPORT,
            )
        }
    )
    result = Verifier(model_provider=provider).verify(request, tenant_id="t1")

    snapshots = dict(build_interaction_snapshots(request, result))
    snapshot = snapshots["c1"]
    assert snapshot.caller_citations_status == ContentAvailability.PRESENT
    assert len(snapshot.caller_citations) == 1
    citation = snapshot.caller_citations[0]
    assert citation.citation_id == "cit-1"
    assert citation.locator_status == ContentAvailability.NOT_CAPTURED
    assert citation.locator is None

"""ADR-024 Phase 3: builds `InteractionSnapshot`s from an already-completed
`VerificationRequest`/`VerificationResult` pair.

Pure data transformation -- no storage import, consistent with `core`'s
existing storage-free layering (`worker.runner`/`api.app` are the only
callers that actually write what this module builds). `dispatch_claims`
sends every claim the same full, unfiltered `request.evidence` pool (no
per-claim narrowing exists today -- see `core.verifier`'s own docstring
note); this module faithfully records that pool verbatim for every
attempt, rather than reconstructing or inventing a narrower selection.

ADR-024 Phase 3 followup review (2026-11-22): this module's own content
construction must never let one claim's or one item's unrepresentable
content abort capture for anything else, and must never let a construction
failure's own exception text (which can embed the rejected raw input, e.g.
Pydantic's `ValidationError`) reach a log line -- see each helper's own
docstring below for the specific finding it fixes.
"""

import logging
from datetime import datetime
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from schemas.citation import Citation
from schemas.citation import Locator as RequestLocator
from schemas.claims import ClaimVerification, ContributingJudgment, TextStatus
from schemas.evidence import Evidence
from schemas.interaction_snapshot import (
    AttemptErrorCode,
    AttemptSnapshot,
    CallerCitationSnapshotItem,
    ContentAvailability,
    EvidenceSnapshotItem,
    InteractionSnapshot,
    Locator,
    SnapshotEvidence,
    SnapshotEvidenceReference,
)
from schemas.verification import Attempt, AttemptOutcome, VerificationRequest, VerificationResult

logger = logging.getLogger(__name__)

_TEXT_STATUS_TO_AVAILABILITY = {
    TextStatus.AVAILABLE: ContentAvailability.PRESENT,
    TextStatus.REDACTED: ContentAvailability.REDACTED,
    TextStatus.NOT_STORED: ContentAvailability.NOT_CAPTURED,
}

# Mirrors `schemas.interaction_snapshot.SnapshotEvidence.content`'s own
# `max_length` -- kept in sync by hand. ADR-024 Phase 3 second followup
# review finding 2: oversized content must be marked unavailable, never
# silently truncated and still labeled `PRESENT` -- a truncated body no
# longer faithfully represents what the judge actually received, and the
# schema has no "truncated" state to disclose the loss honestly. Checked
# before any construction attempt, which also keeps the original followup
# review finding 1 fix intact (never even attempting to build a
# `SnapshotEvidence` with oversized content, so there is nothing for
# Pydantic's `ValidationError` -- and its content-echoing string form --
# to ever raise on here).
_MAX_EVIDENCE_CONTENT_LENGTH = 65536


def _sanitize_source_uri(source_uri: str | None) -> str | None:
    """ADR-024 Phase 3 followup review finding 2 (userinfo), second
    followup review finding 1 (query parameters and fragment), and third
    followup review finding 1 (the query-parameter denylist itself):
    `Evidence.source_uri` is caller-supplied and may carry a live
    credential in userinfo (`https://user:password@host/...`), a query
    parameter (`?access_token=...`), or a fragment (`#access_token=...`,
    the OAuth implicit-grant shape) -- a closed schema bounds *shape*, not
    *content*, so copying any of these verbatim into `SnapshotEvidence.
    source_uri` would persist a live credential under `FULL` capture.

    The query-parameter denylist this function used to filter by was
    itself an unbounded, reactive surface -- `refresh_token`/`Refresh_Token`
    (an unlisted name, reproduced by the third followup review) proved any
    fixed list is only ever as complete as the credential-naming schemes
    already considered, and the next unconsidered name is exactly as live
    a leak as the first. Per the reviewer's own explicit direction, this
    now uses a conservative, documented policy instead of a denylist that
    must be extended forever: the query string is dropped unconditionally,
    the same as the fragment, rather than selectively filtered. There is
    no allowlist of "safe" parameter names either -- this function has no
    way to know, for an arbitrary caller-supplied evidence source, which
    names are genuinely safe for a given provider, and a wrong guess there
    is exactly the same class of mistake as an incomplete denylist.

    This is a real, acknowledged loss of information: a source URI's own
    query string occasionally carries genuinely non-secret location detail
    (e.g. a page or version number), and that detail is discarded here
    along with everything else, honestly and intentionally, rather than
    risk retaining a credential under a guessed-safe name. A caller that
    needs that location to survive capture must supply it through
    `SnapshotEvidenceReference`/`Locator` (ADR-024's own structured,
    closed-schema location fields) instead of relying on `source_uri`'s
    query string, which this function treats as unreliable in principle,
    not merely unreliable for the specific names seen so far.

    Userinfo is still stripped specifically (rather than discarding the
    whole URI) since the host/path alone remain a useful, safe pointer.
    Tolerant of a non-URL-shaped string (`urlsplit` never raises).
    """
    if source_uri is None:
        return None
    parts = urlsplit(source_uri)
    if parts.username is None and parts.password is None and not parts.query and not parts.fragment:
        return source_uri
    netloc = parts.hostname or ""
    if parts.port is not None:
        netloc = f"{netloc}:{parts.port}"
    return urlunsplit((parts.scheme, netloc, parts.path, "", ""))


def _map_evidence(evidence: Evidence) -> SnapshotEvidence | None:
    """Returns `None` when this evidence item cannot be faithfully
    represented -- the caller marks that item `NOT_CAPTURED`, never
    `PRESENT` with invented content (ADR-024 Phase 3 followup review
    finding 5): `Evidence.reference` is an open, producer-supplied `dict`
    of arbitrary shape, and `SnapshotEvidenceReference.document_id` is
    required. A reference dict that does not actually carry a
    `document_id` key (e.g. a `{"bucket", "key"}` shape this allowlist has
    no defined mapping for) has no real document identity this function
    knows how to recover -- falling back to this evidence's own
    `evidence_id` previously fabricated one, silently discarding the real
    (if unmapped) location and mislabeling the result `PRESENT`.

    Content exceeding `SnapshotEvidence.content`'s own bound also returns
    `None` (second followup review finding 2) rather than being silently
    truncated and still labeled `PRESENT` -- a truncated body is not what
    the judge actually received, and marking it `NOT_CAPTURED` is honest
    where a half-true `PRESENT` would not be.
    """
    if evidence.content is not None and len(evidence.content) > _MAX_EVIDENCE_CONTENT_LENGTH:
        return None
    reference: SnapshotEvidenceReference | None = None
    if evidence.reference is not None:
        ref: dict[str, Any] = evidence.reference
        document_id = ref.get("document_id")
        if document_id is None:
            return None
        reference = SnapshotEvidenceReference(
            document_id=str(document_id),
            source_system=ref.get("source_system"),
            collection=ref.get("collection"),
            path=ref.get("path"),
            version=ref.get("version"),
        )
    return SnapshotEvidence(
        evidence_id=evidence.evidence_id,
        content=evidence.content,
        reference=reference,
        source_uri=_sanitize_source_uri(evidence.source_uri),
        title=evidence.title,
        retrieval_rank=evidence.retrieval_rank,
        retrieval_score=evidence.retrieval_score,
        timestamp=evidence.timestamp,
        trust_label=evidence.trust_label,
    )


def _evidence_sent_items(evidence_pool: list[Evidence]) -> list[EvidenceSnapshotItem]:
    """ADR-024 Phase 3 followup review finding 4: one evidence item's own
    construction failure must not prevent capturing every other item in
    the pool -- isolated per item, with a truthful `NOT_CAPTURED` (never a
    silently-dropped item, which would misreport the pool as smaller than
    it was) for whichever one could not be represented. Never logs an
    exception's own text (finding 1) -- only this evidence_id (an opaque
    identifier, not content) and the exception's type name."""
    items: list[EvidenceSnapshotItem] = []
    for evidence in evidence_pool:
        try:
            mapped = _map_evidence(evidence)
        except Exception as exc:
            logger.error(
                "evidence %r could not be mapped for capture (%s); marking NOT_CAPTURED",
                evidence.evidence_id,
                type(exc).__name__,
            )
            mapped = None
        if mapped is None:
            items.append(
                EvidenceSnapshotItem(
                    evidence_id=evidence.evidence_id,
                    status=ContentAvailability.NOT_CAPTURED,
                    evidence=None,
                )
            )
        else:
            items.append(
                EvidenceSnapshotItem(
                    evidence_id=evidence.evidence_id,
                    status=ContentAvailability.PRESENT,
                    evidence=mapped,
                )
            )
    return items


def _map_locator(locator: RequestLocator | None) -> Locator | None:
    """`schemas.citation.Locator` and `schemas.interaction_snapshot.Locator`
    are field-for-field identical by design -- a direct copy, not a
    reinterpretation."""
    if locator is None:
        return None
    return Locator(
        page=locator.page,
        paragraph=locator.paragraph,
        character_range=locator.character_range,
        line_range=locator.line_range,
        section=locator.section,
        timestamp=locator.timestamp,
        json_path=locator.json_path,
    )


def _caller_citations_for_claim(
    citations: list[Citation], claim_id: str
) -> tuple[ContentAvailability, list[CallerCitationSnapshotItem] | None]:
    """A caller-supplied citation with `claim_id=None` is general/unscoped
    and attaches to every claim's own snapshot; one with a specific
    `claim_id` attaches only to that claim. Never narrowed further --
    ADR-024 requires faithfully recording what the request actually
    supplied, not inventing new relevance logic.

    ADR-024 Phase 3 followup review finding 4: one citation's own
    construction failure (e.g. a `citation_id` exceeding this snapshot
    type's own bound) must not prevent capturing every other citation for
    this claim, nor abort this claim's entire snapshot.

    ADR-024 Phase 3 second followup review finding 3: that isolation
    previously still reported the surrounding list `PRESENT` with the
    failed citation simply missing -- `PRESENT` asserts a complete, known
    set (`ContentAvailability`'s own contract), so a `PRESENT` list
    missing a citation that really was supplied is a known-empty-or-
    partial set misreported as confirmed-complete. Two failure shapes are
    distinguished: a citation's *locator* failing to construct (e.g. its
    own `section`/`json_path` exceeding bound) does not touch that
    citation's identity -- the item is still retained, with just its own
    `locator_status`/`locator` marked `NOT_CAPTURED`, and the surrounding
    list stays `PRESENT` (truthful: every known citation's identity really
    is present). A citation's own *identity* fields
    (`citation_id`/`claim_id`/`evidence_id`) failing to construct has no
    partial-identity form to fall back to -- when this happens for *any*
    citation matching this claim, the whole list for this claim is
    reported `NOT_CAPTURED` (`caller_citations=None`), never a `PRESENT`
    list quietly missing one -- `InteractionSnapshot`'s own presence-iff-
    status invariant forbids a non-`PRESENT` status from still carrying any
    items, so this is also the only representable honest state here.
    """
    matching = [
        citation
        for citation in citations
        if citation.claim_id is None or citation.claim_id == claim_id
    ]
    if not matching:
        return ContentAvailability.PRESENT, []

    items: list[CallerCitationSnapshotItem] = []
    any_identity_failure = False
    for citation in matching:
        try:
            if citation.locator is not None:
                locator = _map_locator(citation.locator)
                locator_status = ContentAvailability.PRESENT
            else:
                locator = None
                locator_status = ContentAvailability.NOT_CAPTURED
        except Exception as exc:
            logger.error(
                "citation %r locator could not be captured for claim %r (%s); marking NOT_CAPTURED",
                citation.citation_id,
                claim_id,
                type(exc).__name__,
            )
            locator = None
            locator_status = ContentAvailability.NOT_CAPTURED
        try:
            items.append(
                CallerCitationSnapshotItem(
                    citation_id=citation.citation_id,
                    claim_id=citation.claim_id,
                    evidence_id=citation.evidence_id,
                    locator_status=locator_status,
                    locator=locator,
                )
            )
        except Exception as exc:
            logger.error(
                "citation could not be captured for claim %r (%s); the whole "
                "caller_citations list for this claim is reported unavailable",
                claim_id,
                type(exc).__name__,
            )
            any_identity_failure = True

    if any_identity_failure:
        return ContentAvailability.NOT_CAPTURED, None
    return ContentAvailability.PRESENT, items


def _build_attempt_snapshot(
    contributing_judgment: ContributingJudgment,
    attempt: Attempt | None,
    evidence_sent: list[EvidenceSnapshotItem],
) -> AttemptSnapshot:
    """`ContributingJudgment` always carries a (possibly synthetic) verdict
    -- on a real dispatch failure, `core.verifier.dispatch_claims` fabricates
    `INSUFFICIENT_EVIDENCE`/`PROVIDER_DISPATCH_FAILED` there rather than
    leaving it unset. The real fact of success/failure, and the real error
    code, live only on the matching global `Attempt` (by `attempt_id`) --
    resolved here so a dispatch failure is captured as `error`, never as a
    fabricated verdict."""
    if attempt is not None and attempt.outcome == AttemptOutcome.FAILED:
        return AttemptSnapshot(
            attempt_id=contributing_judgment.attempt_id,
            error=AttemptErrorCode(attempt.error),
            evidence_sent_status=ContentAvailability.PRESENT,
            evidence_sent=evidence_sent,
            # No real judge output exists to have cited anything on a
            # dispatch failure -- NOT_CAPTURED, never a fabricated
            # known-empty PRESENT.
            evidence_cited_status=ContentAvailability.NOT_CAPTURED,
            evidence_cited_ids=None,
        )
    return AttemptSnapshot(
        attempt_id=contributing_judgment.attempt_id,
        verdict=contributing_judgment.verdict,
        rationale_code=contributing_judgment.rationale_code,
        evidence_sent_status=ContentAvailability.PRESENT,
        evidence_sent=evidence_sent,
        evidence_cited_status=ContentAvailability.PRESENT,
        evidence_cited_ids=contributing_judgment.evidence_ids,
    )


def _build_snapshot_for_claim(
    claim_verification: ClaimVerification,
    request: VerificationRequest,
    attempts_by_id: dict[str, Attempt],
    contributing_judgments: list[ContributingJudgment],
    evidence_sent: list[EvidenceSnapshotItem],
    captured_at: datetime,
) -> InteractionSnapshot:
    claim_text_availability = _TEXT_STATUS_TO_AVAILABILITY[claim_verification.text_status]
    attempt_snapshots = [
        _build_attempt_snapshot(
            contributing_judgment,
            attempts_by_id.get(contributing_judgment.attempt_id),
            evidence_sent,
        )
        for contributing_judgment in contributing_judgments
    ]
    caller_citations_status, caller_citations = _caller_citations_for_claim(
        request.citations, claim_verification.claim_id
    )
    return InteractionSnapshot(
        captured_at=captured_at,
        claim_text_status=claim_text_availability,
        claim_text=(
            claim_verification.text
            if claim_text_availability == ContentAvailability.PRESENT
            else None
        ),
        attempts=attempt_snapshots,
        final_verdict=claim_verification.verdict,
        final_rationale_code=claim_verification.rationale_code,
        final_evidence_ids_status=ContentAvailability.PRESENT,
        final_evidence_ids=claim_verification.evidence_ids,
        caller_citations_status=caller_citations_status,
        caller_citations=caller_citations,
    )


def build_interaction_snapshots(
    request: VerificationRequest,
    result: VerificationResult,
    *,
    attempt_claim_verifications: list[list[ClaimVerification]] | None = None,
) -> list[tuple[str, InteractionSnapshot]]:
    """Build one `(claim_id, InteractionSnapshot)` pair per claim in
    `result.claims`. Returns `[]` for every pre-dispatch abstention
    (`Verifier.abstained_result` never populates `result.claims` --
    nothing was dispatched, so there is nothing factual to capture) --
    callers do not need to special-case that themselves.

    `attempt_claim_verifications`, when supplied, is `worker.runner.
    _dispatch_with_bounded_retries`'s own per-round return value -- one
    `ClaimVerification` list per bounded-retry attempt, *before*
    `worker.reconciliation.merge_claim_verifications` combines them.
    ADR-024 Phase 3 followup review finding 3: that merge keeps only the
    *valid* (non-dispatch-failed) `ContributingJudgment`(s) for a claim
    once a valid one exists, discarding any earlier failed attempt's
    judgment entirely -- and the global `Attempt` record that failure left
    behind in `result.provenance.attempts` carries no `claim_id` of its
    own to recover that link from afterward. Building attempts from the
    *pre-merge* per-round judgments (deduplicated by `attempt_id`) instead
    of the merged `claim_verification.contributing_judgments` preserves a
    retried claim's failed attempt(s) in its snapshot, while `result.claims`
    itself is still what supplies each claim's authoritative *final*
    verdict/evidence_ids/rationale_code (the reconciled outcome, correctly
    unaffected by this). Omitted (the default) for the synchronous path,
    where `Verifier.verify()` dispatches each claim exactly once and
    `result.claims` is already the complete, unmerged picture.

    ADR-024 Phase 3 followup review finding 4: one claim's own construction
    failure must not prevent capturing every other claim -- isolated per
    claim, logged with only the claim_id and the exception's type name,
    never the exception's own text (finding 1 -- a `ValidationError`'s
    string form embeds the rejected raw input).

    `snapshot.capture_mode` is left at its schema default; the actual
    write path (`storage.postgres.backend.PostgresStorageBackend.
    write_interaction_snapshot`, via `core.interaction_governance.
    govern_interaction_snapshot`) always overwrites `capture_mode`/
    `capture_version` with the effective, tenant-grant-intersected mode
    regardless of what a caller-built snapshot happens to carry.
    """
    evidence_sent = _evidence_sent_items(request.evidence)
    attempts_by_id = {attempt.attempt_id: attempt for attempt in result.provenance.attempts}
    captured_at = result.provenance.completed_at

    rounds = (
        attempt_claim_verifications if attempt_claim_verifications is not None else [result.claims]
    )
    contributing_by_claim: dict[str, list[ContributingJudgment]] = {}
    seen_attempt_ids: set[str] = set()
    for round_claim_verifications in rounds:
        for claim_verification in round_claim_verifications:
            bucket = contributing_by_claim.setdefault(claim_verification.claim_id, [])
            for judgment in claim_verification.contributing_judgments:
                if judgment.attempt_id in seen_attempt_ids:
                    continue
                seen_attempt_ids.add(judgment.attempt_id)
                bucket.append(judgment)

    snapshots: list[tuple[str, InteractionSnapshot]] = []
    for claim_verification in result.claims:
        try:
            snapshot = _build_snapshot_for_claim(
                claim_verification,
                request,
                attempts_by_id,
                contributing_by_claim.get(claim_verification.claim_id, []),
                evidence_sent,
                captured_at,
            )
        except Exception as exc:
            logger.error(
                "claim %r could not be captured (%s); no snapshot written for this claim",
                claim_verification.claim_id,
                type(exc).__name__,
            )
            continue
        snapshots.append((claim_verification.claim_id, snapshot))
    return snapshots

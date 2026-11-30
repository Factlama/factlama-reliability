"""ADR-024 Phase 2: pre-write content governance for `InteractionSnapshot`,
gating what actually reaches `core.interaction_storage.encrypt_snapshot_content`
by `CaptureMode`.

Deliberately NOT shaped like `core.governance.governed_request_payload`,
which rebuilds a new dict from an explicit per-field allowlist specifically
*because* `VerificationRequest`/`VerificationResult` have open-ended nested
fields (`Evidence`, `Citation`, etc. all carry `additionalProperties: true`
or arbitrary dicts) -- that function's own docstring documents two prior
passes each missing a new nested content field, because a blacklist/
allowlist over an open-ended schema can never be complete.

That risk does not apply here: ADR-024 Phase 1's independent review closed
every nested object `InteractionSnapshot` can contain (`extra="forbid"` at
every level in `schemas.interaction_snapshot`). A field-by-field allowlist
governance function is therefore actually safe and complete for this
object in a way it structurally cannot be for `VerificationRequest` --
`govern_interaction_snapshot` enumerates every one of this module's own
known content fields explicitly, and Pydantic's `extra="forbid"` on the
schema itself is the structural guarantee that there is no other field for
a future producer to add without this function also being updated (an
unreviewed new content field would fail construction, not silently pass
through ungoverned).

Redaction technique: the same deterministic, content-independent spirit as
`core.governance._redact` -- not a PII scrubber or an NER-based partial
redactor -- but NOT the same representation: that function substitutes a
literal placeholder *string*, where this one clears the field to absent
and sets its status to `REDACTED`. The difference is required by
`schemas.interaction_snapshot`'s own presence-iff-`PRESENT` invariant
(every content field is "required iff status is PRESENT, and forbidden
otherwise" -- a placeholder string under `REDACTED` status would itself
fail construction). ADR-008's own bar for `REDACTED` is "writes only after
configured redaction"; clearing content outright satisfies that honestly,
rather than claiming a sophistication this pass does not build. A real
redaction engine is future work, swapped
in here without changing this function's shape or any caller.
"""

from collections.abc import Callable
from typing import TypeVar

from schemas.interaction_snapshot import (
    AttemptSnapshot,
    CallerCitationSnapshotItem,
    ContentAvailability,
    EvidenceSnapshotItem,
    InteractionSnapshot,
)
from schemas.policy import CaptureMode

GOVERNANCE_VERSION = "1"
"""ADR-024 Phase 2 review finding 6: `InteractionSnapshot.capture_version`
must record which version of *this module's* redaction/governance logic
actually produced a stored snapshot -- bump this constant, not the
per-call caller, whenever `govern_interaction_snapshot`'s own behavior
changes in a way that would matter to a later reader (e.g. a real
PII-aware redaction engine replacing the crude placeholder clearing
below)."""


class ContentMergeConflict(Exception):
    """Raised by `merge_interaction_snapshots` when two writes for the same
    `(tenant, evaluation, claim)` identity assert different *resolved*
    content for the same field -- not a legitimate completion update.
    `storage.postgres.backend` catches this and re-raises
    `storage.errors.InteractionSnapshotConflict`."""


def _governed_attempt(attempt: AttemptSnapshot, mode: CaptureMode) -> AttemptSnapshot:
    """verdict/rationale_code/error are never cleared by capture mode --
    they are the same metadata tier ADR-022 already permits regardless of
    content governance; only the content-bearing evidence fields are
    governed here."""
    if mode == CaptureMode.FULL:
        return attempt

    evidence_sent_status = attempt.evidence_sent_status
    evidence_sent = attempt.evidence_sent
    if evidence_sent_status == ContentAvailability.PRESENT:
        if mode in (CaptureMode.NONE, CaptureMode.METADATA_ONLY):
            evidence_sent_status = ContentAvailability.NOT_CAPTURED
            evidence_sent = None
        elif mode == CaptureMode.REDACTED:
            evidence_sent_status = ContentAvailability.REDACTED
            evidence_sent = None

    evidence_cited_status = attempt.evidence_cited_status
    evidence_cited_ids = attempt.evidence_cited_ids
    if evidence_cited_status == ContentAvailability.PRESENT:
        if mode in (CaptureMode.NONE, CaptureMode.METADATA_ONLY):
            evidence_cited_status = ContentAvailability.NOT_CAPTURED
            evidence_cited_ids = None
        elif mode == CaptureMode.REDACTED:
            # Cited evidence IDs are identifiers, not content, but a reader
            # could not otherwise tell REDACTED and NOT_CAPTURED apart for
            # this field without clearing it too -- kept uniform with
            # evidence_sent rather than carved out as a special case.
            evidence_cited_status = ContentAvailability.REDACTED
            evidence_cited_ids = None

    return attempt.model_copy(
        update={
            "evidence_sent_status": evidence_sent_status,
            "evidence_sent": evidence_sent,
            "evidence_cited_status": evidence_cited_status,
            "evidence_cited_ids": evidence_cited_ids,
        }
    )


def govern_interaction_snapshot(
    snapshot: InteractionSnapshot, mode: CaptureMode
) -> InteractionSnapshot:
    """Return a governed copy of `snapshot` for persistence under `mode`.
    `snapshot` itself is never mutated (every model here is frozen).

    Pydantic re-validates the result at construction (every field's own
    presence-iff-status/exactly-one-of invariant), so this function cannot
    itself produce a self-contradictory object -- a bug here fails loudly
    at construction time, not silently at read time.

    `capture_mode`/`capture_version` on the returned object are ALWAYS
    overwritten to `mode`/`GOVERNANCE_VERSION` here, regardless of whatever
    the caller-supplied `snapshot` happened to carry -- a caller handing in
    raw content cannot know in advance what the effective, tenant-grant-
    intersected mode will turn out to be (ADR-024 Phase 2 review finding 6).
    """
    if mode == CaptureMode.FULL:
        return snapshot.model_copy(
            update={"capture_mode": mode, "capture_version": GOVERNANCE_VERSION}
        )

    claim_text_status = snapshot.claim_text_status
    claim_text = snapshot.claim_text
    if claim_text_status == ContentAvailability.PRESENT:
        if mode in (CaptureMode.NONE, CaptureMode.METADATA_ONLY):
            claim_text_status = ContentAvailability.NOT_CAPTURED
            claim_text = None
        elif mode == CaptureMode.REDACTED:
            claim_text_status = ContentAvailability.REDACTED
            claim_text = None

    final_evidence_ids_status = snapshot.final_evidence_ids_status
    final_evidence_ids = snapshot.final_evidence_ids
    if final_evidence_ids_status == ContentAvailability.PRESENT:
        if mode in (CaptureMode.NONE, CaptureMode.METADATA_ONLY):
            final_evidence_ids_status = ContentAvailability.NOT_CAPTURED
            final_evidence_ids = None
        elif mode == CaptureMode.REDACTED:
            final_evidence_ids_status = ContentAvailability.REDACTED
            final_evidence_ids = None

    caller_citations_status = snapshot.caller_citations_status
    caller_citations = snapshot.caller_citations
    if caller_citations_status == ContentAvailability.PRESENT:
        if mode in (CaptureMode.NONE, CaptureMode.METADATA_ONLY):
            caller_citations_status = ContentAvailability.NOT_CAPTURED
            caller_citations = None
        elif mode == CaptureMode.REDACTED:
            caller_citations_status = ContentAvailability.REDACTED
            caller_citations = None
        # Note: under REDACTED, caller_citations is cleared wholesale rather
        # than governed per-item (unlike attempts' evidence_sent, which is
        # a list of *evidence*, not a list this function iterates
        # individually) -- consistent with the whole-field placeholder
        # discipline; a future finer-grained redactor would change this.

    return snapshot.model_copy(
        update={
            "capture_mode": mode,
            "capture_version": GOVERNANCE_VERSION,
            "claim_text_status": claim_text_status,
            "claim_text": claim_text,
            "attempts": [_governed_attempt(attempt, mode) for attempt in snapshot.attempts],
            "final_evidence_ids_status": final_evidence_ids_status,
            "final_evidence_ids": final_evidence_ids,
            "caller_citations_status": caller_citations_status,
            "caller_citations": caller_citations,
        }
    )


_TERMINAL_STATUSES = frozenset(
    {
        ContentAvailability.PRESENT,
        ContentAvailability.NOT_CAPTURED,
        ContentAvailability.REDACTED,
        ContentAvailability.EXPIRED,
        ContentAvailability.DELETED,
    }
)
_PENDING_STATUSES = frozenset(
    {ContentAvailability.PENDING_CAPTURE, ContentAvailability.TEMPORARILY_UNAVAILABLE}
)


_FieldValue = TypeVar("_FieldValue")


def _merge_field(
    existing_status: ContentAvailability,
    existing_value: _FieldValue,
    incoming_status: ContentAvailability,
    incoming_value: _FieldValue,
    field_name: str,
) -> tuple[ContentAvailability, _FieldValue]:
    """ADR-024 Phase 2 review finding 5: a write that only transitions a
    field from `PENDING_CAPTURE`/`TEMPORARILY_UNAVAILABLE` to a resolved
    state is a legitimate completion update, not a conflict (CONTRACTS.md's
    own carve-out, which this ADR's Phase 2 review found the storage layer
    did not actually implement). Any two writes that both assert different,
    already-*resolved* content for the same field are a real conflict:
    once a field is terminal, a later write must either match it exactly or
    be rejected, never silently overwritten.

    ADR-024 Phase 2 followup review finding 3 (uncovered while fixing the
    concurrent-completions race): the symmetric case matters too. A write
    that completed some *other* field still carries its own, now-stale
    `PENDING_CAPTURE` for a field it never touched -- that incoming
    "no answer yet" must not be treated as a conflicting assertion against
    an existing value this field already resolved to (whether that
    resolution came from a genuinely earlier write, or from a concurrent
    writer's own already-committed completion discovered on retry).
    Preserve the existing resolved value in that case, the mirror image of
    the already-handled existing-pending branch below."""
    if existing_status == incoming_status and existing_value == incoming_value:
        return existing_status, existing_value
    if existing_status in _PENDING_STATUSES:
        return incoming_status, incoming_value
    if incoming_status in _PENDING_STATUSES:
        return existing_status, existing_value
    raise ContentMergeConflict(
        f"{field_name} already resolved to {existing_status.value}; a later write cannot "
        f"change it to {incoming_status.value}"
    )


def _merge_evidence_items(
    existing_items: list[EvidenceSnapshotItem] | None,
    incoming_items: list[EvidenceSnapshotItem] | None,
    field_name: str,
) -> list[EvidenceSnapshotItem]:
    """ADR-024 Phase 2 followup review finding 4: `evidence_sent`'s own
    items each carry an independent `status` -- a list already `PRESENT`
    overall can still contain one individually `PENDING_CAPTURE`/
    `TEMPORARILY_UNAVAILABLE` item, and completing just that item must not
    be rejected as a conflict over the whole list. Merged by `evidence_id`;
    an item present only on one side is carried through unchanged -- a
    write is additive, never required to re-supply every item it already
    reported."""
    existing_by_id = {item.evidence_id: item for item in existing_items or []}
    merged: list[EvidenceSnapshotItem] = []
    seen_ids: set[str] = set()
    for incoming_item in incoming_items or []:
        seen_ids.add(incoming_item.evidence_id)
        existing_item = existing_by_id.get(incoming_item.evidence_id)
        if existing_item is None:
            merged.append(incoming_item)
            continue
        status, evidence = _merge_field(
            existing_item.status,
            existing_item.evidence,
            incoming_item.status,
            incoming_item.evidence,
            f"{field_name} item {incoming_item.evidence_id!r}",
        )
        merged.append(
            EvidenceSnapshotItem(
                evidence_id=incoming_item.evidence_id, status=status, evidence=evidence
            )
        )
    for existing_item in existing_items or []:
        if existing_item.evidence_id not in seen_ids:
            merged.append(existing_item)
    return merged


def _merge_caller_citation_items(
    existing_items: list[CallerCitationSnapshotItem] | None,
    incoming_items: list[CallerCitationSnapshotItem] | None,
    field_name: str,
) -> list[CallerCitationSnapshotItem]:
    """Same per-item completion rule as `_merge_evidence_items`, keyed by
    `citation_id`, merging only each item's own `locator_status`/`locator`
    -- `claim_id`/`evidence_id` identify the citation and must match
    exactly between the two sides, a genuine conflict otherwise."""
    existing_by_id = {item.citation_id: item for item in existing_items or []}
    merged: list[CallerCitationSnapshotItem] = []
    seen_ids: set[str] = set()
    for incoming_item in incoming_items or []:
        seen_ids.add(incoming_item.citation_id)
        existing_item = existing_by_id.get(incoming_item.citation_id)
        if existing_item is None:
            merged.append(incoming_item)
            continue
        if (
            existing_item.claim_id != incoming_item.claim_id
            or existing_item.evidence_id != incoming_item.evidence_id
        ):
            raise ContentMergeConflict(
                f"{field_name} citation {incoming_item.citation_id!r} already recorded a "
                "different claim_id/evidence_id"
            )
        locator_status, locator = _merge_field(
            existing_item.locator_status,
            existing_item.locator,
            incoming_item.locator_status,
            incoming_item.locator,
            f"{field_name} citation {incoming_item.citation_id!r} locator",
        )
        merged.append(
            CallerCitationSnapshotItem(
                citation_id=incoming_item.citation_id,
                claim_id=incoming_item.claim_id,
                evidence_id=incoming_item.evidence_id,
                locator_status=locator_status,
                locator=locator,
            )
        )
    for existing_item in existing_items or []:
        if existing_item.citation_id not in seen_ids:
            merged.append(existing_item)
    return merged


def _merge_list_field(
    existing_status: ContentAvailability,
    existing_items: _FieldValue,
    incoming_status: ContentAvailability,
    incoming_items: _FieldValue,
    item_merger: Callable[[_FieldValue, _FieldValue, str], _FieldValue],
    field_name: str,
) -> tuple[ContentAvailability, _FieldValue]:
    """Wraps `_merge_field`'s whole-field completion/conflict rule for a
    list field whose own items each carry independent availability
    (`evidence_sent`, `caller_citations`): when both sides already agree
    the list itself is `PRESENT`, merge item by item instead of requiring
    the two lists to be exactly equal -- an individually-pending item can
    still complete without the surrounding list being treated as a
    conflict. Falls back to `_merge_field`'s own whole-list rule for every
    other status combination (a fresh completion of the whole list, or two
    genuinely resolved-and-different lists)."""
    if (
        existing_status == ContentAvailability.PRESENT
        and incoming_status == ContentAvailability.PRESENT
    ):
        return ContentAvailability.PRESENT, item_merger(existing_items, incoming_items, field_name)
    return _merge_field(
        existing_status, existing_items, incoming_status, incoming_items, field_name
    )


def _merge_attempts(
    existing_attempts: list[AttemptSnapshot], incoming_attempts: list[AttemptSnapshot]
) -> list[AttemptSnapshot]:
    """Merge by `attempt_id` -- preserves attempt identity across retries/
    fallback (ADR-024). An `attempt_id` present only in `incoming` is a new
    attempt, appended as-is. An `attempt_id` present only in `existing` (not
    mentioned in this write) is preserved untouched -- a write is additive,
    never required to re-supply every attempt it already reported.
    """
    existing_by_id = {attempt.attempt_id: attempt for attempt in existing_attempts}
    merged: list[AttemptSnapshot] = []
    seen_ids: set[str] = set()
    for incoming_attempt in incoming_attempts:
        seen_ids.add(incoming_attempt.attempt_id)
        existing_attempt = existing_by_id.get(incoming_attempt.attempt_id)
        if existing_attempt is None:
            merged.append(incoming_attempt)
            continue
        if (
            existing_attempt.verdict != incoming_attempt.verdict
            or existing_attempt.rationale_code != incoming_attempt.rationale_code
            or existing_attempt.error != incoming_attempt.error
        ):
            raise ContentMergeConflict(
                f"attempt {incoming_attempt.attempt_id!r} already recorded a different "
                "verdict/rationale_code/error"
            )
        sent_status, sent = _merge_list_field(
            existing_attempt.evidence_sent_status,
            existing_attempt.evidence_sent,
            incoming_attempt.evidence_sent_status,
            incoming_attempt.evidence_sent,
            _merge_evidence_items,
            f"attempt {incoming_attempt.attempt_id} evidence_sent",
        )
        cited_status, cited = _merge_field(
            existing_attempt.evidence_cited_status,
            existing_attempt.evidence_cited_ids,
            incoming_attempt.evidence_cited_status,
            incoming_attempt.evidence_cited_ids,
            f"attempt {incoming_attempt.attempt_id} evidence_cited_ids",
        )
        merged.append(
            incoming_attempt.model_copy(
                update={
                    "evidence_sent_status": sent_status,
                    "evidence_sent": sent,
                    "evidence_cited_status": cited_status,
                    "evidence_cited_ids": cited,
                }
            )
        )
    for existing_attempt in existing_attempts:
        if existing_attempt.attempt_id not in seen_ids:
            merged.append(existing_attempt)
    return merged


def merge_interaction_snapshots(
    existing: InteractionSnapshot, incoming: InteractionSnapshot
) -> InteractionSnapshot:
    """Merge `incoming` (a new write's governed content) onto `existing`
    (what is currently stored) for the same identity, applying ADR-024's
    completion-update carve-out field by field. Raises `ContentMergeConflict`
    the moment any field's rule is violated -- callers must not persist a
    partially-applied merge on conflict.

    `snapshot_id`/`captured_at` are kept from `existing` -- a completion
    still describes the *same* original capture event, just filling in
    more of it; they are not re-stamped by a later completion write.
    `capture_mode`/`capture_version` are taken from `incoming` -- the most
    recent write's own authoritative governance stamp.
    """
    if (
        existing.final_verdict != incoming.final_verdict
        or existing.final_rationale_code != incoming.final_rationale_code
    ):
        raise ContentMergeConflict(
            "final_verdict/final_rationale_code already recorded differently for this claim"
        )

    claim_text_status, claim_text = _merge_field(
        existing.claim_text_status,
        existing.claim_text,
        incoming.claim_text_status,
        incoming.claim_text,
        "claim_text",
    )
    final_evidence_ids_status, final_evidence_ids = _merge_field(
        existing.final_evidence_ids_status,
        existing.final_evidence_ids,
        incoming.final_evidence_ids_status,
        incoming.final_evidence_ids,
        "final_evidence_ids",
    )
    caller_citations_status, caller_citations = _merge_list_field(
        existing.caller_citations_status,
        existing.caller_citations,
        incoming.caller_citations_status,
        incoming.caller_citations,
        _merge_caller_citation_items,
        "caller_citations",
    )
    merged_attempts = _merge_attempts(existing.attempts, incoming.attempts)

    merged = existing.model_dump(exclude_none=True)
    merged.update(
        {
            "capture_mode": incoming.capture_mode,
            "capture_version": incoming.capture_version,
            "claim_text_status": claim_text_status,
            "claim_text": claim_text,
            "attempts": merged_attempts,
            "final_evidence_ids_status": final_evidence_ids_status,
            "final_evidence_ids": final_evidence_ids,
            "caller_citations_status": caller_citations_status,
            "caller_citations": caller_citations,
        }
    )
    # Reconstruct via the constructor (not model_copy) so every validator
    # -- presence-iff-status, exactly-one-of, SUPPORTED-needs-evidence --
    # re-runs against the merged combination, not just each side
    # individually: two individually-valid objects can still combine into
    # an invalid one (e.g. status PRESENT paired with the other side's body).
    return InteractionSnapshot(**merged)

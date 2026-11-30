"""ADR-024: InteractionSnapshot -- one claim's opt-in investigation content
(claim text, per-attempt evidence actually supplied/cited, caller-supplied
citations), each field carrying its own content-availability state.

Mirrors `contracts/v0.1/schemas/interaction_snapshot.schema.json` and
`common.schema.json`'s `ContentAvailability`/`Locator`/
`SnapshotEvidence(Reference)`/`EvidenceSnapshotItem`/`AttemptSnapshot`/
`CallerCitationSnapshotItem` defs field-for-field -- keep the two in
lockstep by hand; a field added on one side without the other is a
contract drift, not a local implementation detail.

`extra="forbid"` on every model here, at every nesting level: this is the
object's own stated privacy boundary (ADR-024 Phase 1 review finding 3--
an open nested object, even one restricted only by value type, still lets
a producer smuggle arbitrary content through a property name). Widening
any of these models requires an ADR and the matching `contracts/v0.1`
change, not an additive minor made only here.

Pure lookup-key scope (tenant_id/project_id/application_id/evaluation_id/
claim_id) and pure storage-internal metadata (key_id/payload_version/
content_hash/created_at/expires_at) are deliberately NOT part of these
models -- `storage.postgres.tables.interaction_snapshots` carries them as
plaintext columns, and a caller already knows the lookup key since they
supplied it. `snapshot_id`/`capture_version`/`capture_mode`/`captured_at`
ARE part of `InteractionSnapshot` itself (ADR-024 Phase 2 review finding
6): they describe the specific capture event, which a caller cannot
reconstruct from the lookup key alone, and the wire contract
(`interaction_snapshot.schema.json`) requires them at the same top level
as everything else here.
"""

from datetime import datetime, timezone
from enum import Enum
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from schemas.claims import ClaimVerdict, RationaleCode
from schemas.policy import CaptureMode


class AttemptErrorCode(str, Enum):
    """ADR-024: mirrors `judges.port.JudgeErrorCode`'s values exactly --
    deliberately NOT imported from there. `schemas` is a pure data layer
    with no internal dependencies (this repo's import-linter contract);
    `judges` sits above it. Keep this enum's values in lockstep with
    `judges.port.JudgeErrorCode` by hand; a value added to one without the
    other is a drift to fix, not a reason to import across the layering
    boundary."""

    TIMEOUT = "TIMEOUT"
    RATE_LIMIT = "RATE_LIMIT"
    UNAVAILABLE = "UNAVAILABLE"
    INVALID_RESPONSE = "INVALID_RESPONSE"
    CANCELLED = "CANCELLED"
    CONFIGURATION = "CONFIGURATION"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"
    NO_COMPLIANT_PROVIDER = "NO_COMPLIANT_PROVIDER"
    REVOKED = "REVOKED"


class ContentAvailability(str, Enum):
    """ADR-024: per-field availability of InteractionSnapshot content.
    Distinct from `schemas.claims.TextStatus`, which `VerificationResult`/
    `ClaimResult` keep unchanged -- this is a strictly finer vocabulary used
    only by this object. `PRESENT` means the companion field is populated
    and MAY legitimately be an empty string/array (a known-empty set),
    never confused with `NOT_CAPTURED`. `EXPIRED` (automatic retention-
    window expiry) and `DELETED` (explicit tenant-driven deletion/
    revocation) are kept distinct even though ADR-024's own prose writes
    the joined phrase "expired/deleted". Absence of content under any
    non-`PRESENT` value is never evidence a judge saw nothing -- it means
    this field was not captured, was redacted, or is no longer/not yet
    retrievable, not that nothing existed.
    """

    PRESENT = "PRESENT"
    NOT_CAPTURED = "NOT_CAPTURED"
    REDACTED = "REDACTED"
    EXPIRED = "EXPIRED"
    DELETED = "DELETED"
    PENDING_CAPTURE = "PENDING_CAPTURE"
    TEMPORARILY_UNAVAILABLE = "TEMPORARILY_UNAVAILABLE"


class Locator(BaseModel):
    """Location within a cited source. Used only inside this module's own
    closed objects -- NOT referenced by `schemas.citation.Citation` (ADR-024
    Phase 1 review finding 4: adding a typed property to a previously
    open/`additionalProperties`-tolerant object is not backward compatible;
    this module's own citation type carries its own `locator` field
    instead, never borrowed from the shared `Citation`)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    page: int | None = Field(None, ge=0)
    paragraph: int | None = Field(None, ge=0)
    character_range: tuple[int, int] | None = None
    line_range: tuple[int, int] | None = None
    section: str | None = Field(None, max_length=256)
    timestamp: str | None = Field(None, max_length=64)
    json_path: str | None = Field(None, max_length=1024)


class SnapshotEvidenceReference(BaseModel):
    """ADR-024 Phase 1 review finding 3 (round 2): a true, named allowlist
    -- not an object restricted only by value type. A scalar-valued-but-
    open-keyed object still lets a producer attach arbitrary content via
    the property *name* itself (e.g. `{"credentials": "..."}`); only a
    fixed set of named fields, `extra="forbid"`, closes that channel.
    `document_id` is the one required, identifying field; the rest are
    optional reference metadata, never free-form content. A backend
    reference shape this allowlist cannot express is an additive contract
    change (a new named field), never a reason to reopen `extra`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    document_id: str = Field(..., min_length=1, max_length=512)
    source_system: str | None = Field(None, max_length=128)
    collection: str | None = Field(None, max_length=256)
    path: str | None = Field(None, max_length=2048)
    version: str | None = Field(None, max_length=64)


class SnapshotEvidence(BaseModel):
    """A closed, allowlisted evidence body for one `EvidenceSnapshotItem`.
    Deliberately NOT a reuse of `schemas.evidence.Evidence` (open,
    `additionalProperties: true`, reused as-is by `VerificationRequest`/
    `JudgeRequest`/`JudgeResult`) -- ADR-024 Phase 1 review finding 3:
    nesting an open evidence type inside this object's own closed wrapper
    would let a producer smuggle arbitrary properties (e.g.
    `raw_judge_output`, `credentials`) through, undermining the privacy
    boundary this whole module exists to enforce. Same oneOf(content xor
    reference) shape as `Evidence`, but closed and bounded throughout."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    evidence_id: str = Field(..., min_length=1, max_length=128)
    content: str | None = Field(None, max_length=65536)
    reference: SnapshotEvidenceReference | None = None
    source_uri: str | None = Field(None, max_length=2048)
    title: str | None = Field(None, max_length=512)
    retrieval_rank: int | None = Field(None, ge=0)
    retrieval_score: float | None = None
    timestamp: str | None = Field(None, max_length=64)
    trust_label: str | None = Field(None, max_length=128)

    @model_validator(mode="after")
    def _exactly_one_of_content_or_reference(self) -> "SnapshotEvidence":
        if (self.content is None) == (self.reference is None):
            raise ValueError("SnapshotEvidence requires exactly one of content or reference")
        return self


class EvidenceSnapshotItem(BaseModel):
    """One evidence item inside an `AttemptSnapshot.evidence_sent` list.
    `status` is per-item -- the surrounding list can be `PRESENT` while one
    item in it is individually `REDACTED`/`DELETED`/`EXPIRED`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    evidence_id: str = Field(..., min_length=1, max_length=128)
    status: ContentAvailability
    evidence: SnapshotEvidence | None = None

    @model_validator(mode="after")
    def _evidence_present_iff_status_present(self) -> "EvidenceSnapshotItem":
        if (self.status == ContentAvailability.PRESENT) != (self.evidence is not None):
            raise ValueError("evidence is required iff status is PRESENT, and forbidden otherwise")
        return self


class AttemptSnapshot(BaseModel):
    """One judge attempt's content-availability facts for one claim,
    preserving attempt identity across retries/fallback/disagreement.
    Deliberately NOT a reuse of `VerificationResult`'s immutable
    `ContributingJudgment`/`Attempt`: this object's own availability
    changes over time (redaction, deletion) independently of the immutable
    result it is derived from.

    `evidence_sent` is what this attempt actually received, after any
    selection/execution limits -- `factlama-reliability`'s own
    `core.verifier.dispatch_claims` does not currently narrow evidence per
    claim/attempt at all (verified during Phase 1 design), so faithfully
    recording the actual `JudgeRequest` means recording the full pool
    verbatim today; this field must never be reconstructed or assumed, only
    recorded as it actually was. `evidence_cited_ids` is what the attempt's
    result actually cited -- the two are separately statused and never
    merged.

    `verdict`/`error` mirror `judges.port.JudgeResult`'s own exactly-one-of
    shape (ADR-024 Phase 1 review finding 2): a timed-out or errored
    attempt has no verdict, and this object must capture that faithfully
    rather than fabricating one.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    attempt_id: str = Field(..., min_length=1, max_length=128)
    verdict: ClaimVerdict | None = None
    rationale_code: RationaleCode | None = None
    error: AttemptErrorCode | None = None
    evidence_sent_status: ContentAvailability
    evidence_sent: list[EvidenceSnapshotItem] | None = Field(None, max_length=256)
    evidence_cited_status: ContentAvailability
    evidence_cited_ids: list[str] | None = Field(None, max_length=256)

    @model_validator(mode="after")
    def _exactly_one_of_verdict_or_error(self) -> "AttemptSnapshot":
        if (self.verdict is None) == (self.error is None):
            raise ValueError("AttemptSnapshot requires exactly one of verdict or error")
        return self

    @model_validator(mode="after")
    def _presence_iff_status_present(self) -> "AttemptSnapshot":
        if (self.evidence_sent_status == ContentAvailability.PRESENT) != (
            self.evidence_sent is not None
        ):
            raise ValueError(
                "evidence_sent is required iff evidence_sent_status is PRESENT, and "
                "forbidden otherwise"
            )
        if (self.evidence_cited_status == ContentAvailability.PRESENT) != (
            self.evidence_cited_ids is not None
        ):
            raise ValueError(
                "evidence_cited_ids is required iff evidence_cited_status is PRESENT, "
                "and forbidden otherwise"
            )
        return self


class CallerCitationSnapshotItem(BaseModel):
    """One caller-supplied citation, separately labeled from judge-cited
    evidence. A supplied citation is never treated as an endorsement or
    proof of support."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    citation_id: str = Field(..., min_length=1, max_length=128)
    claim_id: str | None = Field(None, max_length=128)
    evidence_id: str = Field(..., min_length=1, max_length=128)
    locator_status: ContentAvailability
    locator: Locator | None = None

    @model_validator(mode="after")
    def _locator_present_iff_status_present(self) -> "CallerCitationSnapshotItem":
        if (self.locator_status == ContentAvailability.PRESENT) != (self.locator is not None):
            raise ValueError(
                "locator is required iff locator_status is PRESENT, and forbidden otherwise"
            )
        return self


class InteractionSnapshot(BaseModel):
    """ADR-024: one claim's investigation content -- the object this
    module exists for. See the module docstring for the privacy-boundary
    discipline (`extra="forbid"` throughout).

    `tenant_id`/`project_id`/`application_id`/`evaluation_id`/`claim_id`
    deliberately stay outside this model -- they are the caller's own
    lookup key (method parameters) and plaintext table columns, already
    known to whoever asked for this specific identity. `snapshot_id`/
    `capture_version`/`capture_mode`/`captured_at` are NOT scope metadata
    in that same sense, though: they describe *this specific capture
    event* and cannot be reconstructed from the lookup key alone (ADR-024
    Phase 2 review finding 6 -- these were missing from both this model
    and the storage table). `capture_version`/`capture_mode` are
    authoritatively stamped by `core.interaction_governance.
    govern_interaction_snapshot` at write time (overriding whatever a
    caller-constructed snapshot happens to carry) -- a caller supplying
    raw content cannot know in advance what the *effective*, tenant-grant-
    intersected mode will turn out to be. `snapshot_id`/`captured_at` are
    trusted from the caller instead (they describe the caller's own
    capture event/timing); the `default_factory`s below exist purely for
    Python-side construction convenience (e.g. test fixtures), never as a
    license to omit them from a real capture call that knows better.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    snapshot_id: str = Field(
        default_factory=lambda: f"snap_{uuid4().hex}", min_length=1, max_length=128
    )
    capture_version: str = Field(default="1", min_length=1, max_length=128)
    capture_mode: CaptureMode = Field(default=CaptureMode.FULL)
    captured_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    claim_text_status: ContentAvailability
    claim_text: str | None = Field(None, max_length=20000)
    attempts: list[AttemptSnapshot] = Field(..., max_length=16)
    final_verdict: ClaimVerdict
    final_rationale_code: RationaleCode | None = None
    final_evidence_ids_status: ContentAvailability
    final_evidence_ids: list[str] | None = Field(None, max_length=256)
    caller_citations_status: ContentAvailability
    caller_citations: list[CallerCitationSnapshotItem] | None = Field(None, max_length=256)

    @model_validator(mode="after")
    def _presence_iff_status_present(self) -> "InteractionSnapshot":
        if (self.claim_text_status == ContentAvailability.PRESENT) != (self.claim_text is not None):
            raise ValueError(
                "claim_text is required iff claim_text_status is PRESENT, and forbidden otherwise"
            )
        if (self.final_evidence_ids_status == ContentAvailability.PRESENT) != (
            self.final_evidence_ids is not None
        ):
            raise ValueError(
                "final_evidence_ids is required iff final_evidence_ids_status is PRESENT, "
                "and forbidden otherwise"
            )
        if (self.caller_citations_status == ContentAvailability.PRESENT) != (
            self.caller_citations is not None
        ):
            raise ValueError(
                "caller_citations is required iff caller_citations_status is PRESENT, "
                "and forbidden otherwise"
            )
        return self

    @model_validator(mode="after")
    def _supported_with_present_requires_nonempty_evidence(self) -> "InteractionSnapshot":
        """ADR-024 Phase 1 review finding 1: a SUPPORTED verdict does NOT
        require final_evidence_ids_status to equal PRESENT -- a historical
        SUPPORTED verdict must remain valid even after its evidence later
        becomes unavailable (redacted/expired/deleted/temporarily
        unavailable). The one case this still rejects: asserting PRESENT
        (the complete, currently known set) with zero entries under a
        SUPPORTED verdict, which is self-contradictory regardless of time.
        """
        if (
            self.final_verdict == ClaimVerdict.SUPPORTED
            and self.final_evidence_ids_status == ContentAvailability.PRESENT
            and not self.final_evidence_ids
        ):
            raise ValueError(
                "a SUPPORTED verdict with final_evidence_ids_status=PRESENT requires a "
                "non-empty final_evidence_ids"
            )
        return self

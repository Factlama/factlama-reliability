"""`StorageBackend`: the one atomic persistence port G5 defines (ADR-019
SS2). Jobs, idempotency, evaluations and outbox form a single logical
backend rather than four independent repositories, because several
operations below must commit changes across those views atomically --
splitting them into separate ports would let a caller (correctly) compose
them non-atomically and reintroduce the exact half-committed states this
protocol exists to rule out.

`PostgresStorageBackend` (`storage/postgres/backend.py`) is the only
implementation today. Nothing outside `storage/` may import it directly
(`pyproject.toml`'s import-linter contract enforces this); everything else
-- the future async API (PR2) and worker (PR3) -- depends on this Protocol
so a post-MVP operator-supplied backend (ADR-019) can substitute for
Postgres without touching API/worker code.

No method here takes or returns a SQLAlchemy `Connection`/`Engine`, a raw
SQL string, or a driver-specific exception (ADR-019 SS2: "Public signatures
must not expose ORM sessions, database transactions, SQL expressions, BSON
documents, driver exceptions, or vendor-specific identifiers."). Failures
are one of `storage.errors`'s typed exceptions.
"""

from datetime import datetime, timedelta
from typing import Any, Protocol

from schemas.interaction_snapshot import InteractionSnapshot
from schemas.policy import CaptureMode
from schemas.tenancy import TenantContext
from schemas.verification import VerificationRequest, VerificationResult
from storage.models import ClaimedJob, Job, OutboxEvent


class StorageBackend(Protocol):
    """One tenant-scoped, atomic backend for Reliability's async job,
    idempotency, evaluation and outbox state."""

    async def submit_or_get_job(
        self,
        tenant: TenantContext,
        route: str,
        idempotency_key: str,
        canonical_request_hash: str,
        request: VerificationRequest,
        deadline: datetime,
    ) -> Job:
        """Atomically create the job and its scoped idempotency mapping, or
        return the existing job for a matching `(tenant, route,
        project_id, idempotency_key)` with the same
        `canonical_request_hash`. Never commits a mapping without its job,
        or an orphan job on a lost race between two concurrent identical
        submissions (ADR-019 SS4.2).

        Raises `storage.errors.JobConflict` when the same key is reused
        with a different `canonical_request_hash` (API.md's 409
        `CONFLICT`). Raises `storage.errors.ExecutionStorageNotAuthorized`
        (ADR-020) when the request's effective `execution_storage.mode` is
        `NO_PERSISTENCE` -- before any insert, not after a partial write."""
        ...

    async def claim_due_job(self, worker_id: str, lease_duration: timedelta) -> ClaimedJob | None:
        """Claim one job that is `QUEUED` (and due, per any
        `release_for_retry` backoff), or `RUNNING` with an expired lease,
        with a fresh fencing token and lease; increments `attempt_count`.
        Returns `None` when no job is due. Concurrent claimers never both
        hold the same lease (ADR-019 SS4.3).

        ADR-020: every job reaching this point is `DURABLE_ENCRYPTED` by
        construction (`NO_PERSISTENCE` never creates one); `ClaimedJob.request`
        is the real, decrypted request, checked against its absolute expiry
        before decryption is even attempted; `ClaimedJob.input_expires_at`
        carries that same absolute expiry forward so a caller can bound
        dispatch by it too (A5 of the 2026-10-14 ADR-020 review). An
        already-expired, missing, corrupt, or previously-terminated
        (tombstoned -- A4 of the same review) input never produces a
        claim: it is terminalized directly, in the same transaction that
        would otherwise have claimed it, and this method returns `None`
        for that call -- never silently returns an empty-input request
        that could fabricate a passing verdict from nothing, and never
        raises in a way that would roll the claim back and leave the job
        claimable (and reselected) again (A1 of the same review)."""
        ...

    async def renew_lease(self, job_id: str, fencing_token: int, extension: timedelta) -> datetime:
        """Extend the current lease for a still-owned claim. Returns the
        new `lease_expires_at`. Raises `storage.errors.LeaseExpired` if
        `fencing_token` no longer matches the job's current lease (a newer
        worker has already reclaimed it)."""
        ...

    async def commit_evaluation_and_outbox(
        self,
        job_id: str,
        fencing_token: int,
        result: VerificationResult,
        event: OutboxEvent,
        *,
        governed_request_json: dict[str, Any] | None = None,
    ) -> None:
        """Verify the fencing token still holds, persist the immutable
        evaluation and its stable outbox event, and transition the job to
        `SUCCEEDED` -- all as one atomic operation (ADR-019 SS4.4). A
        cancelled or reclaimed job's stale commit raises
        `storage.errors.LeaseExpired` instead of silently succeeding. A
        byte-identical retry for the *same* already-committed
        `evaluation_id` succeeds without raising (idempotent); a
        conflicting retry under the same `evaluation_id` raises
        `storage.errors.EvaluationConflict` (content differs), and so does
        a second, independently-computed completion for a job already
        `SUCCEEDED` under a *different* `evaluation_id` (duplicate delivery
        of the same claimed work item; ADR-019 SS4.4 permits only a retry
        of the same logical completion, not a second one).

        `governed_request_json`, when supplied, atomically overwrites this
        job's stored `request_json` in the same transaction (F1 of the
        2026-10-13 G0-G6 code review: once a job is terminal, nothing reads
        its raw request content back again, so it no longer needs to
        persist). ADR-020: this terminal transition also atomically deletes
        the job's `job_execution_inputs` row and records a permanent
        tombstone (`execution_input_tombstones`, A4 of the 2026-10-14
        ADR-020 review) in the same transaction -- "atomically revoke
        active payload access ... and schedule deletion."

        A5 of the 2026-10-14 ADR-020 review: for a first-time completion
        (job currently `RUNNING`, not an idempotent retry of an
        already-`SUCCEEDED` job), this re-validates the input's own
        absolute expiry before committing -- raises
        `storage.errors.ExecutionInputExpired` if it has expired or was
        destroyed since the claim that produced `result`, refusing to
        commit a factual verdict over input that is no longer verified.
        """
        ...

    async def fail_job_terminal(
        self,
        job_id: str,
        fencing_token: int,
        error_code: str,
        error_message: str,
        *,
        governed_request_json: dict[str, Any] | None = None,
        terminal_provenance_json: dict[str, Any] | None = None,
    ) -> None:
        """Transition a job to terminal `FAILED` after bounded retries are
        exhausted (`docs/async-evaluation.md`: "keep a sanitized error and
        attempt history inspectable to authorized operators"). `FAILED` is
        always operational, never a factual verdict (API.md) -- a factual
        abstention is a `SUCCEEDED` job whose result's status is
        `ABSTAINED`, committed through `commit_evaluation_and_outbox`.
        Raises `storage.errors.LeaseExpired` on a stale fencing token.

        `governed_request_json`: see `commit_evaluation_and_outbox`'s own
        parameter of the same name. ADR-020: this terminal transition also
        atomically deletes the job's `job_execution_inputs` row and records
        a permanent tombstone (`execution_input_tombstones`, A4 of the
        2026-10-14 ADR-020 review), same as `commit_evaluation_and_outbox`.

        `terminal_provenance_json`: P2 of the 2026-10-14 ADR-020 closure
        review -- when a dispatch already produced real attempt/usage
        history before this specific rejection (e.g. the input expired
        between claim and commit), that safe, never content-bearing
        history is persisted here rather than discarded outright. Not
        populated by every caller -- only the ones that have real history
        to preserve.
        """
        ...

    async def release_for_retry(
        self, job_id: str, fencing_token: int, not_before: datetime
    ) -> None:
        """Release a claimed job back to `QUEUED`, eligible for
        `claim_due_job` again only once `not_before` has passed (the
        caller's own backoff+jitter delay -- `docs/async-evaluation.md`).
        `attempt_count` already increased when this claim began
        (`claim_due_job`); it is not incremented a second time here.
        Raises `storage.errors.LeaseExpired` on a stale fencing token."""
        ...

    async def request_cancel(self, tenant: TenantContext, job_id: str) -> None:
        """Best-effort cancellation request. Does not itself force a state
        transition -- `docs/async-evaluation.md`: "A cancellation request
        is best effort and must be checked before each external call and
        commit," by the worker holding the current lease. Raises
        `storage.errors.JobNotFound` for a missing or cross-tenant job id
        (CONTRACTS.md: same 404 either way)."""
        ...

    async def is_cancellation_requested(self, job_id: str) -> bool:
        """Whether `request_cancel` has been called for this job. Polled by
        a worker before each external call and before
        `commit_evaluation_and_outbox`; observing `True` does not itself
        change job state -- the worker's own subsequent
        `fail_job_terminal`/cancellation-commit path does."""
        ...

    async def get_job_status(self, tenant: TenantContext, job_id: str) -> Job | None:
        """Tenant-scoped job status for `GET
        /v0.1/verification-jobs/{job_id}`. Returns `None` for a missing or
        cross-tenant job id."""
        ...

    async def get_result(
        self, tenant: TenantContext, evaluation_id: str
    ) -> VerificationResult | None:
        """Tenant-scoped result for `GET /v0.1/verifications/{evaluation_id}`.
        Returns `None` for a missing or cross-tenant evaluation id. Content
        governance (`core.governance.apply_capture_mode`, ADR-008) already
        ran before this row was written -- `worker.runner._commit` governs
        the result at commit time, so whatever this method reads back is
        already the governed copy; there is nothing left for this method or
        its caller to filter."""
        ...

    async def claim_outbox_batch(
        self, worker_id: str, lease_duration: timedelta, limit: int
    ) -> list[OutboxEvent]:
        """Claim up to `limit` outbox events not yet acknowledged and not
        currently leased by another claimer, for at-least-once delivery to
        Observability's ingress (G6, not yet built -- this method has no
        real consumer yet, only conformance/integration tests)."""
        ...

    async def ack_outbox(self, event_id: str, worker_id: str) -> None:
        """Acknowledge successful delivery of a claimed outbox event,
        removing it from future `claim_outbox_batch` results. A stale
        acknowledgment (event reclaimed by another worker after this
        worker's lease expired) is a no-op, not an error -- delivery is
        at-least-once by design (CONTRACTS.md)."""
        ...

    async def purge_expired_execution_inputs(self) -> int:
        """ADR-020 section 4: delete every `job_execution_inputs` row past
        its absolute `expires_at`, regardless of the owning job's state --
        the independent sweep (`worker.expiry_cleanup`) that bounds
        retention even when no worker ever claims the job at all. Unlike
        `claim_outbox_batch`/`ack_outbox`, this needs no per-item
        claim/lease protocol: a plain delete-where-expired is safe to run
        concurrently from multiple workers (redundant, not racy). Returns
        the number of rows purged. `PostgresStorageBackend`'s own
        implementation also logs the oldest expiry age among purged rows
        on every sweep that finds work -- the cleanup-lag monitoring signal
        ADR-020 section 4 asks for."""
        ...

    async def write_interaction_snapshot(
        self,
        tenant: TenantContext,
        *,
        evaluation_id: str,
        claim_id: str,
        project_id: str,
        application_id: str,
        snapshot: InteractionSnapshot,
        requested_capture_mode: CaptureMode,
    ) -> None:
        """ADR-024 Phase 2: `project_id`/`application_id` are required, not
        optional -- the wire contract (`interaction_snapshot.schema.json`)
        requires them as part of this identity's own key, and `tenant.
        authorizes(project_id, application_id)` must have real values to
        check (ADR-024 Phase 2 review finding 2) -- an unscoped write is not
        a valid request this method can accept.

        Govern (`core.interaction_governance`) and encrypt
        (`core.interaction_storage`) `snapshot`'s content under the
        *effective* capture mode -- `requested_capture_mode` intersected
        against `tenant.interaction_store_capture_grant`
        (`schemas.policy.resolve_effective_interaction_capture_mode`), never
        `requested_capture_mode` trusted alone; a request can narrow
        permissions but never grant itself storage rights, the same
        reasoning ADR-020 section 1/A3 already established for execution
        storage.

        Raises `storage.errors.InteractionCaptureNotAuthorized` when
        `project_id`/`application_id` fall outside what `tenant` itself is
        authorized for, or when the effective mode is `NONE`/`METADATA_ONLY`
        -- before any insert, not after a partial write.

        A repeated write with identical governed content for the same
        `(tenant, evaluation, claim)` is a no-op. A write that only
        transitions a field from `PENDING_CAPTURE`/`TEMPORARILY_UNAVAILABLE`
        to a resolved state is merged in as a legitimate completion
        (`core.interaction_governance.merge_interaction_snapshots`); a write
        asserting different, already-*resolved* content for the same field
        raises `storage.errors.InteractionSnapshotConflict`. For
        `evidence_sent`/`caller_citations`, this completion rule applies per
        *item* (matched by `evidence_id`/`citation_id`), not to the whole
        list at once (ADR-024 Phase 2 followup review finding 4) -- a list
        already `PRESENT` overall that still contains one individually
        `PENDING_CAPTURE` item can have just that item completed without
        the whole list being rejected as a conflict.

        A write targeting an identity that `delete_interaction_snapshot` has
        already permanently tombstoned is a silent no-op, not a raised
        error -- the same existence-privacy rule every other tenant-scoped
        operation here applies (a revoked identity is invisible, not
        distinguishable from one that never existed), mirroring how
        ADR-020's own tombstone check silently refuses a claim rather than
        raising.

        ADR-024 Phase 2 followup review findings 1/3: this method's
        tombstone-check and its existing-row read/merge/write both run
        inside a `SERIALIZABLE` transaction, retried from scratch (up to a
        bounded number of attempts) on PostgreSQL's own `40001
        serialization_failure` -- a plain check-then-act under a lower
        isolation level cannot detect a concurrent `delete_interaction_snapshot`
        committing a tombstone in the gap between this method's own
        tombstone check and its insert (which would otherwise let the write
        resurrect just-deleted content), nor can it detect two concurrent
        writers completing *different* fields of the same pending snapshot
        racing their own read-merge-write sequences (which would otherwise
        let the later writer's stale read silently discard the earlier
        writer's already-committed completion). Both races are real,
        reproduced against actual PostgreSQL, not merely theoretical.
        """
        ...

    async def read_interaction_snapshot(
        self, tenant: TenantContext, *, evaluation_id: str, claim_id: str
    ) -> InteractionSnapshot | None:
        """ADR-024 Phase 2: tenant-scoped storage read -- decrypts and
        reconstructs the governed `InteractionSnapshot` that was actually
        persisted. `tenant_id` is part of the SQL predicate itself (ADR-024
        Phase 2 review finding 4) -- evaluation_id/claim_id are caller-
        generated and not guaranteed unique across tenants, so a query that
        filtered by tenant only in Python after already selecting an
        arbitrary matching row could return another tenant's content, or
        wrongly return `None` for a tenant whose own row genuinely exists.
        Returns `None` for a missing, cross-tenant, or cross-project/
        application identity (same fail-safe indistinguishability as
        `get_result`/`get_job_status`), and for an identity past its
        absolute `expires_at` -- expiry is enforced before decryption is
        even attempted (ADR-024 Phase 2 review finding 1; CONTRACTS.md:
        "EXPIRED are read-time semantics only... never an attestation of
        physical deletion" -- the purge sweep may not have removed the row
        yet, but it is already invisible to reads).

        This is NOT the authorized content-read API (ADR-024 Phase 4) --
        no content-read-permission check happens here, only the same
        tenant/project/application scoping every other storage method
        already does. A caller one layer up is responsible for the
        separate content-read-permission check before ever calling this.

        Raises `storage.errors.InteractionSnapshotCorrupted` on tampered or
        undecryptable ciphertext -- never falls back to an empty snapshot
        as if it were real."""
        ...

    async def read_interaction_snapshot_with_audit(
        self,
        tenant: TenantContext,
        *,
        evaluation_id: str,
        claim_id: str,
        credential_fingerprint: str,
        request_id: str,
    ) -> tuple[InteractionSnapshot, str, str] | None:
        """ADR-024 Phase 4: the authorized content-read API's own storage
        primitive -- unlike `read_interaction_snapshot` above (an internal,
        pre-Phase-4 building block with no permission check of its own),
        this IS the content-read path: the caller has already checked
        `tenant.interaction_store_read_grant` before calling this.

        Returns `(snapshot, project_id, application_id)` -- the latter two
        are this row's own stored scope, not `tenant`'s (which may be the
        broader whole-tenant scope the credential is authorized for). The
        wire contract (API.md, `interaction_snapshot.schema.json`) requires
        the actual scope at the response's top level, so a caller building
        that response must use these, never `tenant.project_id`/
        `tenant.application_id` directly.

        Per the project owner's explicit direction, this performs the scope
        check, the read/decrypt, and the audit-record insert as ONE atomic
        transaction -- never as a read followed by a separate best-effort
        audit write, since auditing this feature is a stated requirement,
        not a convenience. Returns `None` for the same fail-safe-
        indistinguishable reasons `read_interaction_snapshot` does (missing,
        cross-tenant, cross-project/application, or expired identity) --
        and in every one of those cases, nothing is audited: no content was
        released, so there is no `snapshot_id` to audit by
        (`CONTRACTS.md`: "audited by snapshot_id and scope").

        On a successful release, inserts exactly one row into the
        append-only `interaction_snapshot_access_audit` table (tenant/
        project/application/evaluation/claim scope, `snapshot_id`,
        `credential_fingerprint`, `request_id`, `accessed_at`, and
        `outcome="CONTENT_RELEASED"` -- recording that content left the
        storage layer, not that any human viewed it) and commits before
        returning the decrypted `InteractionSnapshot`. If the transaction
        fails for any reason, it raises rather than returning content --
        a caller must never release content it could not also durably
        audit. Raises `storage.errors.InteractionSnapshotCorrupted` on
        tampered or undecryptable ciphertext, same as
        `read_interaction_snapshot`."""
        ...

    async def delete_interaction_snapshot(
        self, tenant: TenantContext, *, evaluation_id: str, claim_id: str
    ) -> bool:
        """ADR-024 Phase 2: explicit, caller-triggered deletion of one
        `interaction_snapshots` row -- the "revocation... prevent subsequent
        reads" mechanism ADR-024 names, independent of the automatic
        `expires_at` sweep. Checks the row's own project_id/application_id
        against `tenant.authorizes(...)` before deleting (ADR-024 Phase 2
        review finding 2: filtering by `tenant_id` alone let a credential
        scoped to a *different* project/application within the *same*
        tenant delete a snapshot outside its own authorized scope). Returns
        whether a row was actually deleted (`False` for a missing, cross-
        tenant, or cross-project/application identity, not an error --
        same existence-privacy rule as every other tenant-scoped method
        here: an unauthorized caller cannot distinguish "not yours" from
        "doesn't exist").

        Atomically records a permanent tombstone (ADR-024 Phase 2 review
        finding 3) so a later, delayed or replayed capture write for this
        same identity cannot resurrect the deleted content -- see
        `write_interaction_snapshot`'s own note on this. There is no un-
        delete; this is final.

        ADR-024 Phase 2 followup review finding 1: runs inside the same
        `SERIALIZABLE`-with-retry transaction discipline as
        `write_interaction_snapshot`, so PostgreSQL's own conflict detection
        -- not a hand-rolled lock -- is what actually prevents a concurrent
        writer racing this delete for the same identity from resurrecting
        content this call is in the middle of retiring."""
        ...

    async def purge_expired_interaction_snapshots(self) -> int:
        """ADR-024 Phase 2: delete every `interaction_snapshots` row past
        its absolute `expires_at`, regardless of any other state -- the
        independent sweep (`worker.interaction_store_expiry_cleanup`) that
        bounds retention. Mirrors `purge_expired_execution_inputs`'s shape,
        simpler than it: a snapshot has no owning job/lease to reconcile.
        Returns the number of rows purged.

        ADR-024 Phase 2 followup review finding 2: natural expiry is as
        permanent as explicit deletion -- every purged row's identity gets
        a permanent tombstone written atomically with its delete (the same
        table, and the same silent-no-op write-side check, that
        `delete_interaction_snapshot` uses), so a later identical write
        cannot simply recreate the snapshot with a fresh retention window
        and defeat the TTL. Also runs `SERIALIZABLE`-with-retry (finding 1)
        for the same reason as the other two mutating methods."""
        ...

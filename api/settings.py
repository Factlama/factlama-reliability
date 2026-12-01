"""API configuration (REL-01's deferred config-model item; REL-12 is its
real home -- see docs/implementation.md's REL-01 entry). Environment-only:
there is no config service, and this repo has no other runtime to configure.
"""

import os
from functools import lru_cache

from api.auth import TenantCredentialStore
from core.execution_storage import (
    ExecutionStorageKeyring,
    parse_restore_mode,
    parse_retired_key_ids,
)
from core.interaction_storage import InteractionStorageKeyring
from core.interaction_storage import parse_restore_mode as parse_interaction_restore_mode
from core.interaction_storage import parse_retired_key_ids as parse_interaction_retired_key_ids

# One answer plus its supplied evidence is not expected to approach this;
# a request this large is already pathological before any cap on claim or
# evidence *count* (core.budgets) even applies.
DEFAULT_MAX_BODY_BYTES = 1_000_000

# docs/async-evaluation.md's "total deadline" for one job's bounded
# retries/fallback -- generous enough for a slow local model plus a retry,
# short enough that a stuck job does not sit QUEUED-eligible-for-retry
# indefinitely once G5's worker (PR3) exists to enforce it.
DEFAULT_JOB_DEADLINE_SECONDS = 300

# ADR-020: DURABLE_ENCRYPTED's absolute execution-input expiry, set once at
# submission -- generous enough for a realistic queue backlog plus bounded
# retries, short enough that an abandoned job's input does not outlive its
# own usefulness by much. No retry or lease renewal may extend this once set.
DEFAULT_EXECUTION_INPUT_TTL_SECONDS = 3600

# ADR-024: InteractionSnapshot's own absolute retention, set once at write.
# Provisional -- not a number ADR-024 itself specifies; a real default is a
# product/retention-policy decision, same "flagged as provisional, not an
# ADR-specified number" treatment Phase 1 gave its schema size bounds.
DEFAULT_INTERACTION_STORE_TTL_SECONDS = 3600


class Settings:
    """Process-wide API settings, read once from the environment."""

    def __init__(self) -> None:
        self.tenant_store = TenantCredentialStore.from_json(
            os.environ.get("FACTLAMA_TENANT_CREDENTIALS")
        )
        self.max_body_bytes = int(os.environ.get("FACTLAMA_MAX_BODY_BYTES", DEFAULT_MAX_BODY_BYTES))
        # G5: only `api/bootstrap.py`'s lifespan consumes this, and it is the
        # one that enforces "must be set" (ADR-019 SS3's "fail
        # startup/readiness explicitly") -- Settings itself stays usable
        # without a database for anything that does not need one.
        self.database_url = os.environ.get("FACTLAMA_DATABASE_URL")
        self.job_deadline_seconds = int(
            os.environ.get("FACTLAMA_JOB_DEADLINE_SECONDS", DEFAULT_JOB_DEADLINE_SECONDS)
        )
        self.execution_input_ttl_seconds = int(
            os.environ.get(
                "FACTLAMA_EXECUTION_INPUT_TTL_SECONDS", DEFAULT_EXECUTION_INPUT_TTL_SECONDS
            )
        )
        # ADR-020: only consumed by `api/bootstrap.py` when constructing the
        # real `PostgresStorageBackend` -- an empty/missing keyring is valid
        # here (fails loudly only if a DURABLE_ENCRYPTED submission actually
        # needs it, per ExecutionStorageKeyring's own fail-closed design).
        self.execution_storage_keyring = ExecutionStorageKeyring.from_env(
            os.environ.get("FACTLAMA_EXECUTION_STORAGE_KEYS"),
            os.environ.get("FACTLAMA_EXECUTION_STORAGE_ACTIVE_KEY_ID"),
        )
        # ADR-020 section 5's mandatory restore procedure, enforced
        # mechanically at startup -- see
        # `core.execution_storage.enforce_retired_keys_are_absent`, called
        # from `api/bootstrap.py`. Empty/missing in normal operation.
        self.retired_execution_storage_key_ids = parse_retired_key_ids(
            os.environ.get("FACTLAMA_EXECUTION_STORAGE_RETIRED_KEY_IDS")
        )
        # The operator's explicit restore declaration -- raises at
        # construction (not at use time) on an unrecognized value.
        self.execution_storage_restore_mode = parse_restore_mode(
            os.environ.get("FACTLAMA_EXECUTION_STORAGE_RESTORE_MODE")
        )
        self.interaction_store_ttl_seconds = int(
            os.environ.get(
                "FACTLAMA_INTERACTION_STORE_TTL_SECONDS", DEFAULT_INTERACTION_STORE_TTL_SECONDS
            )
        )
        # ADR-024: independently keyed from execution-storage above -- only
        # consumed by `api/bootstrap.py` when constructing the real
        # `PostgresStorageBackend`. An empty/missing keyring is valid here
        # (fails loudly only if an InteractionStore write actually needs
        # it, per InteractionStorageKeyring's own fail-closed design).
        self.interaction_storage_keyring = InteractionStorageKeyring.from_env(
            os.environ.get("FACTLAMA_INTERACTION_STORE_KEYS"),
            os.environ.get("FACTLAMA_INTERACTION_STORE_ACTIVE_KEY_ID"),
        )
        # ADR-024's own mandatory restore procedure, enforced mechanically
        # at startup -- see `core.interaction_storage.
        # enforce_retired_keys_are_absent`, called from `api/bootstrap.py`
        # in addition to (never instead of) the existing ADR-020 call.
        # Empty/missing in normal operation.
        self.retired_interaction_store_key_ids = parse_interaction_retired_key_ids(
            os.environ.get("FACTLAMA_INTERACTION_STORE_RETIRED_KEY_IDS")
        )
        self.interaction_store_restore_mode = parse_interaction_restore_mode(
            os.environ.get("FACTLAMA_INTERACTION_STORE_RESTORE_MODE")
        )


@lru_cache
def get_settings() -> Settings:
    """The default `Settings` singleton. Tests override this via FastAPI's
    `app.dependency_overrides`, never by mutating environment variables
    mid-process."""
    return Settings()

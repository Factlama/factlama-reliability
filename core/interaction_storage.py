"""ADR-024 Phase 2: application-level authenticated encryption for
`InteractionSnapshot` content. AES-256-GCM via `cryptography`'s `AESGCM`,
mirroring `core.execution_storage`'s exact discipline (ADR-020 section 3:
"do not implement cryptographic primitives locally"; "prefer encrypting
the complete ... payload over a blacklist of selected fields").

Deliberately NOT a shared module with `core.execution_storage` -- ADR-024:
InteractionStore content "must not become a historical investigation store
or a fallback content-read path" for execution inputs, and vice versa.
Duplicating this ~150-line, fully generic keyring/restore-enforcement shape
under its own names/env vars keeps the two systems genuinely independent
(separate keys, separate retirement/restore procedures) rather than
touching ADR-020's already-reviewed, closed module to extract a shared
helper.

Ciphertext is bound to `(tenant_id, evaluation_id, claim_id, payload_version)`
as AEAD associated data, so a substituted or replayed ciphertext from a
different claim or tenant fails authentication outright, not merely fails
to parse.
"""

import base64
import json
import os
from dataclasses import dataclass
from typing import Any

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

PAYLOAD_VERSION = 1
_NONCE_BYTES = 12  # AESGCM's standard nonce size (96 bits).
_KEY_BYTES = 32  # AES-256.


class InteractionStorageConfigurationError(Exception):
    """Raised when InteractionStore content is reachable but no usable key
    is configured. Fails loudly at construction/use time -- same "no silent
    plaintext fallback" discipline as `core.execution_storage`."""


class InteractionSnapshotDecryptionFailed(Exception):
    """Raised when stored ciphertext fails authenticated decryption --
    tampered, wrong key, or bound to a different `(tenant_id, evaluation_id,
    claim_id)` than the caller is claiming. Wraps `cryptography`'s own
    `InvalidTag` so callers in `storage.postgres` never need to import
    `cryptography` directly just to catch this one condition."""


@dataclass(frozen=True)
class EncryptedSnapshot:
    """What gets persisted in `interaction_snapshots`: opaque ciphertext
    plus exactly the metadata needed to decrypt and re-authenticate it
    later -- never the key itself."""

    key_id: str
    payload_version: int
    nonce: bytes
    ciphertext: bytes


def _associated_data(
    tenant_id: str, evaluation_id: str, claim_id: str, payload_version: int
) -> bytes:
    return f"{tenant_id}:{evaluation_id}:{claim_id}:{payload_version}".encode()


def encrypt_snapshot_content(
    content: dict[str, Any],
    *,
    tenant_id: str,
    evaluation_id: str,
    claim_id: str,
    key_id: str,
    key: bytes,
) -> EncryptedSnapshot:
    """Encrypt the complete governed content (an `InteractionSnapshot`'s own
    fields, already passed through `core.interaction_governance`) as one
    JSON blob, bound to `(tenant_id, evaluation_id, claim_id,
    payload_version)`."""
    plaintext = json.dumps(content, separators=(",", ":"), sort_keys=True).encode("utf-8")
    nonce = os.urandom(_NONCE_BYTES)
    ciphertext = AESGCM(key).encrypt(
        nonce, plaintext, _associated_data(tenant_id, evaluation_id, claim_id, PAYLOAD_VERSION)
    )
    return EncryptedSnapshot(
        key_id=key_id, payload_version=PAYLOAD_VERSION, nonce=nonce, ciphertext=ciphertext
    )


def decrypt_snapshot_content(
    payload: EncryptedSnapshot, *, tenant_id: str, evaluation_id: str, claim_id: str, key: bytes
) -> dict[str, Any]:
    """Decrypt and reconstruct the governed content dict.

    Raises `InteractionSnapshotDecryptionFailed` on any tamper, wrong key,
    or ciphertext bound to a different `(tenant_id, evaluation_id,
    claim_id)` -- callers never fall back to empty/placeholder content as
    if it were real.
    """
    try:
        plaintext = AESGCM(key).decrypt(
            payload.nonce,
            payload.ciphertext,
            _associated_data(tenant_id, evaluation_id, claim_id, payload.payload_version),
        )
    except InvalidTag as exc:
        raise InteractionSnapshotDecryptionFailed(
            f"interaction snapshot for claim {claim_id!r} (evaluation {evaluation_id!r}) "
            "failed authenticated decryption (tampered, wrong key, or bound to a "
            "different tenant/evaluation/claim)"
        ) from exc
    return json.loads(plaintext)


class InteractionStorageKeyring:
    """Config-driven `key_id -> raw key bytes` resolution -- same shape as
    `core.execution_storage.ExecutionStorageKeyring`, independently keyed.
    Supports multiple simultaneous `key_id`s so rotation adds a key without
    invalidating ciphertext encrypted under an older one; `active_key_id` is
    explicit configuration, never inferred by sorting key_id strings.
    """

    def __init__(self, keys: dict[str, bytes], active_key_id: str | None) -> None:
        if active_key_id is not None and active_key_id not in keys:
            raise InteractionStorageConfigurationError(
                f"active_key_id={active_key_id!r} is not present in the configured keyring"
            )
        self._keys = keys
        self._active_key_id = active_key_id

    @classmethod
    def from_env(
        cls, keys_json: str | None, active_key_id: str | None
    ) -> "InteractionStorageKeyring":
        """`keys_json`: a JSON object string `{"<key_id>": "<base64 32-byte key>"}`
        (`FACTLAMA_INTERACTION_STORE_KEYS`). `active_key_id`
        (`FACTLAMA_INTERACTION_STORE_ACTIVE_KEY_ID`) names which configured
        key new writes should use. Empty/missing `keys_json` yields a
        keyring with no usable keys -- fail closed: `resolve()`/`active_key()`
        raise rather than this constructor guessing a default.
        """
        if not keys_json:
            return cls({}, active_key_id)
        parsed: dict[str, str] = json.loads(keys_json)
        keys = {key_id: base64.b64decode(encoded) for key_id, encoded in parsed.items()}
        for key_id, key in keys.items():
            if len(key) != _KEY_BYTES:
                raise InteractionStorageConfigurationError(
                    f"interaction-store key {key_id!r} is {len(key)} bytes, expected "
                    f"{_KEY_BYTES} (AES-256)"
                )
        return cls(keys, active_key_id)

    def resolve(self, key_id: str) -> bytes:
        try:
            return self._keys[key_id]
        except KeyError:
            raise InteractionStorageConfigurationError(
                f"no interaction-store key configured for key_id={key_id!r}"
            ) from None

    def active_key(self) -> tuple[str, bytes]:
        """The `(key_id, key)` new writes should use. Raises
        `InteractionStorageConfigurationError` if no active key is
        configured -- the caller must fail loudly rather than silently
        falling back to plaintext storage."""
        if self._active_key_id is None:
            raise InteractionStorageConfigurationError(
                "InteractionStore content writes require an active interaction-store key "
                "(FACTLAMA_INTERACTION_STORE_ACTIVE_KEY_ID); none is configured"
            )
        return self._active_key_id, self.resolve(self._active_key_id)

    def has_any_key(self) -> bool:
        return bool(self._keys)

    def key_ids(self) -> frozenset[str]:
        return frozenset(self._keys)


def parse_retired_key_ids(env_value: str | None) -> frozenset[str]:
    """`FACTLAMA_INTERACTION_STORE_RETIRED_KEY_IDS`: a comma-separated list
    of every `key_id` that could have encrypted a row in a backup an
    operator is about to restore from. Part of the mandatory restore
    procedure (see `enforce_retired_keys_are_absent`) -- empty/missing is
    the normal, non-restore case."""
    if not env_value:
        return frozenset()
    return frozenset(key_id.strip() for key_id in env_value.split(",") if key_id.strip())


RESTORE_MODE_NORMAL = "NORMAL"
RESTORE_MODE_RESTORE = "RESTORE"
_VALID_RESTORE_MODES = frozenset({RESTORE_MODE_NORMAL, RESTORE_MODE_RESTORE})


def parse_restore_mode(env_value: str | None) -> str:
    """`FACTLAMA_INTERACTION_STORE_RESTORE_MODE`: an operator's explicit
    declaration of whether this process is starting against a database just
    restored from backup. `NORMAL` (missing/empty also defaults to this) is
    ordinary operation; `RESTORE` additionally requires a non-empty
    `FACTLAMA_INTERACTION_STORE_RETIRED_KEY_IDS` manifest (see
    `enforce_retired_keys_are_absent`). Any other value fails loudly at
    construction, rather than silently defaulting to `NORMAL` on a typo."""
    if not env_value:
        return RESTORE_MODE_NORMAL
    normalized = env_value.strip().upper()
    if normalized not in _VALID_RESTORE_MODES:
        raise InteractionStorageConfigurationError(
            f"FACTLAMA_INTERACTION_STORE_RESTORE_MODE={env_value!r} is not a "
            f"recognized restore mode (expected one of {sorted(_VALID_RESTORE_MODES)!r})"
        )
    return normalized


def enforce_retired_keys_are_absent(
    keyring: InteractionStorageKeyring,
    retired_key_ids: frozenset[str],
    restore_mode: str = RESTORE_MODE_NORMAL,
) -> None:
    """Mechanical enforcement of InteractionStore's own mandatory restore
    procedure -- same mechanism and same residual-risk caveat as
    `core.execution_storage.enforce_retired_keys_are_absent`: the one piece
    of state that survives a full-database restore unchanged is the
    interaction-store keyring itself (environment configuration, not a
    database table). This is NOT backed by an external KMS -- an operator
    who fails to run this procedure (or fails to actually remove a retired
    key from configuration) can still revive previously-deleted/expired
    ciphertext after a restore; this gate only enforces that the procedure,
    once declared, is actually followed, the same honest limit ADR-020
    already names for its own equivalent.

    Call this at every process composition root (`api/bootstrap.py`,
    `worker/bootstrap.py`, `worker/interaction_store_expiry_cleanup_bootstrap.py`)
    -- in addition to, never instead of, the existing ADR-020 call for
    execution-storage keys, since the two keyrings are independently
    rotated/retired.

    - `RESTORE_MODE_RESTORE` with an empty `retired_key_ids` refuses to
      start outright -- an operator declaring a restore must name every
      key_id that could have encrypted a row in the restored backup, not
      merely assert that a restore happened.
    - Any `retired_key_ids` still present in the live keyring refuses to
      start, regardless of `restore_mode`.
    - `RESTORE_MODE_NORMAL` with no `retired_key_ids` declared is always a
      no-op: ordinary, non-restore startup is unaffected.
    """
    if restore_mode == RESTORE_MODE_RESTORE and not retired_key_ids:
        raise InteractionStorageConfigurationError(
            "FACTLAMA_INTERACTION_STORE_RESTORE_MODE=RESTORE requires a non-empty "
            "FACTLAMA_INTERACTION_STORE_RETIRED_KEY_IDS manifest -- an operator "
            "declaring a restore must name every key_id that could have encrypted "
            "a row in the restored backup, not merely assert that a restore happened"
        )
    still_present = retired_key_ids & keyring.key_ids()
    if still_present:
        raise InteractionStorageConfigurationError(
            "interaction-store keyring still contains key_id(s) marked for mandatory "
            f"post-restore retirement: {sorted(still_present)!r}. The restore procedure "
            "requires every key_id that could have encrypted a row in the restored "
            "backup to be removed from FACTLAMA_INTERACTION_STORE_KEYS before any "
            "API/worker process touches the restored database -- refusing to start "
            "rather than risk reviving deleted/expired content."
        )

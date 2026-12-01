"""ADR-024 Phases 4-6 independent review (round 1, 2026-11-22): two
protections findings 2 and the fail-closed-audit guarantee rely on that
`tests/conformance/test_interaction_snapshot_access_audit.py` (the storage
primitive's own test) and `tests/test_api.py` (the route against a
`FakeStorageBackend`) do not actually exercise:

1. The *live* HTTP response from `GET .../interaction-snapshot`, against
   real PostgreSQL, validated against `interaction_snapshot.schema.json`
   itself -- the same "producer output, not just parser" rule
   `tests/test_wire_output_schema.py` established for
   `VerificationResult`/`ReliabilityEvent`. `FakeStorageBackend` never
   round-trips through real encryption/decryption or a real audit-insert
   transaction, and no existing test validated the merged
   `schema_version`/`tenant_id`/`project_id`/`application_id`/
   `evaluation_id`/`claim_id` response body (api/app.py's
   `get_interaction_snapshot`) against the canonical schema at all.
2. A genuine audit-insert failure against a real database (not a raised
   exception from a fake) -- per the project owner's explicit direction
   (see `project_adr024_claim_evidence_exposure` memory), content must
   never be released if its audit record did not also durably commit.
   `FakeStorageBackend`'s `raise_on_read_interaction_snapshot_with_audit`
   simulates this; this test proves the real atomic transaction actually
   rolls back and releases nothing when the INSERT itself is what fails.

The review's own reproduction (`review-evidence/adr024-phase4-2026-11-22/
test_review.py`) ran both of these only as disposable evidence -- this
file is the permanent home so they run on every conformance pass, not
just once during review.
"""

import json
import os
from pathlib import Path
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient
from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncEngine

from api.app import app, authenticate_for_content_read, get_storage_backend
from schemas.policy import CaptureMode
from schemas.tenancy import TenantContext
from storage.postgres.backend import PostgresStorageBackend
from storage.postgres.tables import interaction_snapshot_access_audit
from tests.conformance.conftest import make_interaction_snapshot, make_tenant

URL = "/v0.1/verifications/eval-review/claims/c1/interaction-snapshot"


def _contracts_dir() -> Path | None:
    """Same locate-the-sibling-repo convention as
    `tests/test_wire_output_schema.py`/`tests/test_contract_fixtures.py` --
    deliberately duplicated per-file rather than shared, matching this
    repo's existing pattern for these wire-schema test modules."""
    env = os.environ.get("FACTLAMA_CONTRACTS_DIR")
    if env:
        path = Path(env)
        return path if path.is_dir() else None
    local = Path(__file__).resolve().parents[3] / "factlama-architecture" / "contracts" / "v0.1"
    return local if local.is_dir() else None


def _running_in_ci() -> bool:
    return os.environ.get("CI", "").lower() in ("1", "true") or bool(
        os.environ.get("GITHUB_ACTIONS")
    )


CONTRACTS_DIR = _contracts_dir()

if CONTRACTS_DIR is None and _running_in_ci():
    raise RuntimeError(
        "FACTLAMA_CONTRACTS_DIR is unset or invalid in a CI run. This wire-output "
        "schema check for the ADR-024 content-read API is a required gate, not an "
        "optional local-dev check -- refusing to silently skip it."
    )

pytestmark = pytest.mark.skipif(
    CONTRACTS_DIR is None,
    reason=(
        "contracts/v0.1 not found -- set FACTLAMA_CONTRACTS_DIR, or run inside the "
        "three-repo local workspace next to ../factlama-architecture"
    ),
)


def _interaction_snapshot_validator() -> Draft202012Validator:
    schema_dir = CONTRACTS_DIR / "schemas"  # type: ignore[union-attr]
    resources = []
    for schema_path in schema_dir.glob("*.schema.json"):
        contents = json.loads(schema_path.read_text())
        resource = Resource.from_contents(contents, default_specification=DRAFT202012)
        resources.append((resource.id(), resource))
    registry = Registry().with_resources(resources)
    schema = json.loads((schema_dir / "interaction_snapshot.schema.json").read_text())
    return Draft202012Validator(schema, registry=registry)


def _assert_valid(validator: Draft202012Validator, instance: dict[str, Any]) -> None:
    errors = sorted(validator.iter_errors(instance), key=lambda e: list(e.path))
    if errors:
        joined = "\n".join(
            f"  {'/'.join(str(p) for p in e.path) or '<root>'}: {e.message}" for e in errors
        )
        pytest.fail(f"{len(errors)} schema error(s):\n{joined}")


async def _seed(backend: PostgresStorageBackend) -> TenantContext:
    tenant = make_tenant(
        interaction_store_capture_grant=CaptureMode.FULL, interaction_store_read_grant=True
    )
    await backend.write_interaction_snapshot(
        tenant,
        evaluation_id="eval-review",
        claim_id="c1",
        project_id=tenant.project_id,
        application_id=tenant.application_id,
        snapshot=make_interaction_snapshot(),
        requested_capture_mode=CaptureMode.FULL,
    )
    return tenant


async def _request(backend: PostgresStorageBackend, tenant: TenantContext) -> Any:
    previous = dict(app.dependency_overrides)
    app.dependency_overrides[get_storage_backend] = lambda: backend
    app.dependency_overrides[authenticate_for_content_read] = lambda: (
        tenant,
        "review-fingerprint",
    )
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            return await client.get(URL)
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous)


async def test_live_response_matches_accepted_snapshot_contract(
    backend: PostgresStorageBackend,
) -> None:
    tenant = await _seed(backend)
    response = await _request(backend, tenant)
    assert response.status_code == 200
    _assert_valid(_interaction_snapshot_validator(), response.json())


async def test_real_audit_insert_failure_returns_no_content(
    backend: PostgresStorageBackend, engine: AsyncEngine
) -> None:
    """A real PostgreSQL constraint violation on the audit INSERT itself
    (not a raised Python exception from a fake) must still roll back the
    whole transaction -- content is never released without its audit
    record also having durably committed."""
    tenant = await _seed(backend)
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "ALTER TABLE interaction_snapshot_access_audit "
                "ADD CONSTRAINT review_reject_audit CHECK (false) NOT VALID"
            )
        )
    response = await _request(backend, tenant)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "DEPENDENCY_UNAVAILABLE"
    assert "PRIVATE_SENTINEL" not in response.text
    async with engine.connect() as conn:
        rows = (await conn.execute(select(interaction_snapshot_access_audit))).all()
    assert rows == []

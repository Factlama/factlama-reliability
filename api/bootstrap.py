"""Composition root (ADR-019 SS3): the one module in `api/` allowed to
import `storage.postgres` directly. Constructs one `PostgresStorageBackend`
per process during FastAPI startup, validates it can actually reach the
database before the app accepts traffic, and disposes it on shutdown.
Everything else in `api/` depends only on `storage.backend.StorageBackend`
-- `pyproject.toml`'s import-linter contract carries an explicit
`ignore_imports` exception naming this module and no other.
"""

import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI
from sqlalchemy.ext.asyncio import AsyncEngine

from api.settings import get_settings
from core.execution_storage import enforce_retired_keys_are_absent
from core.interaction_storage import (
    enforce_retired_keys_are_absent as enforce_interaction_store_retired_keys_are_absent,
)
from core.logging_config import configure_logging
from core.selective_verification import SelectiveVerifier
from storage.postgres.backend import PostgresStorageBackend
from storage.postgres.engine import (
    StorageConfigurationError,
    check_ready,
    close_engine,
    create_storage_engine,
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    configure_logging()
    settings = get_settings()
    if settings.database_url is None:
        raise StorageConfigurationError(
            "FACTLAMA_DATABASE_URL must be set to start the API (ADR-019: PostgreSQL "
            "is a required dependency of the whole service, not only the async routes)"
        )
    # ADR-020 section 5's mandatory restore procedure: refuse to start
    # (never mind serve traffic) against a restored database before any
    # key_id named in FACTLAMA_EXECUTION_STORAGE_RETIRED_KEY_IDS is
    # actually gone from the configured keyring. Checked before the
    # database is even touched, since this is pure configuration.
    enforce_retired_keys_are_absent(
        settings.execution_storage_keyring,
        settings.retired_execution_storage_key_ids,
        settings.execution_storage_restore_mode,
    )
    # ADR-024: a second, independent restore-safety gate for
    # InteractionStore's own keyring -- in addition to, never instead of,
    # the ADR-020 call above, since the two keyrings are independently
    # rotated/retired.
    enforce_interaction_store_retired_keys_are_absent(
        settings.interaction_storage_keyring,
        settings.retired_interaction_store_key_ids,
        settings.interaction_store_restore_mode,
    )
    engine = create_storage_engine(settings.database_url)
    # ADR-019 SS3: "failed initialization must fail startup/readiness
    # explicitly; never silently fall back to another database." An
    # unreachable database at startup raises here and the process never
    # starts serving traffic, rather than surfacing as the first request's
    # 500.
    await check_ready(engine)
    app.state.storage_engine = engine
    app.state.storage_backend = PostgresStorageBackend(
        engine,
        execution_storage_keyring=settings.execution_storage_keyring,
        default_execution_input_ttl_seconds=settings.execution_input_ttl_seconds,
        interaction_storage_keyring=settings.interaction_storage_keyring,
        default_interaction_store_ttl_seconds=settings.interaction_store_ttl_seconds,
    )
    logger.info("storage backend ready")
    factory: Callable[[AsyncEngine], SelectiveVerifier] | None = getattr(
        app.state, "selective_verifier_factory", None
    )
    try:
        if factory is not None:
            app.state.selective_verifier = factory(engine)
        yield
    finally:
        if factory is not None and hasattr(app.state, "selective_verifier"):
            del app.state.selective_verifier
        await close_engine(engine)


async def check_storage_ready(app: FastAPI) -> bool:
    """Live readiness probe for `/health/ready` -- a fresh check against the
    database, not merely "did startup succeed once" (ADR-019 SS3's ongoing
    readiness, not just initial validation)."""
    engine = app.state.storage_engine
    try:
        await check_ready(engine)
    except Exception:
        logger.exception("storage readiness check failed")
        return False
    return True

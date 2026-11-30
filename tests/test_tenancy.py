"""Tests for TenantContext (REL-02)."""

import pytest
from pydantic import ValidationError

from schemas.tenancy import TenantContext


def test_unscoped_context_authorizes_any_project_and_application() -> None:
    context = TenantContext(tenant_id="t-acme")
    assert context.authorizes(project_id="p-1", application_id="a-1") is True
    assert context.authorizes(project_id="p-2", application_id="a-2") is True


def test_project_scoped_context_rejects_a_different_project() -> None:
    context = TenantContext(tenant_id="t-acme", project_id="p-1")
    assert context.authorizes(project_id="p-1", application_id="a-1") is True
    assert context.authorizes(project_id="p-2", application_id="a-1") is False


def test_application_scoped_context_rejects_a_different_application() -> None:
    context = TenantContext(tenant_id="t-acme", application_id="a-1")
    assert context.authorizes(project_id="p-1", application_id="a-1") is True
    assert context.authorizes(project_id="p-1", application_id="a-2") is False


def test_fully_scoped_context_requires_exact_match_on_both() -> None:
    context = TenantContext(tenant_id="t-acme", project_id="p-1", application_id="a-1")
    assert context.authorizes(project_id="p-1", application_id="a-1") is True
    assert context.authorizes(project_id="p-1", application_id="a-2") is False
    assert context.authorizes(project_id="p-2", application_id="a-1") is False


def test_empty_tenant_id_is_rejected() -> None:
    with pytest.raises(ValidationError):
        TenantContext(tenant_id="")


def test_interaction_store_read_grant_defaults_to_false() -> None:
    """ADR-024 Phase 4: a tenant that never sets this grant has no
    content-read permission, same safe-default framing as every other
    trusted grant on this model."""
    context = TenantContext(tenant_id="t-acme")
    assert context.interaction_store_read_grant is False


def test_interaction_store_read_grant_explicit_true_round_trips() -> None:
    context = TenantContext(tenant_id="t-acme", interaction_store_read_grant=True)
    assert context.interaction_store_read_grant is True


def test_interaction_store_read_grant_independent_of_capture_grant() -> None:
    """Read permission and capture (write) permission are two separately
    checked gates -- setting one must not affect the other's default."""
    from schemas.policy import CaptureMode

    context = TenantContext(tenant_id="t-acme", interaction_store_capture_grant=CaptureMode.FULL)
    assert context.interaction_store_read_grant is False

    context = TenantContext(tenant_id="t-acme", interaction_store_read_grant=True)
    assert context.interaction_store_capture_grant == CaptureMode.METADATA_ONLY

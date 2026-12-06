"""Wire checks for the registered authority client using canonical exchanges."""

import json
from copy import deepcopy
from decimal import Decimal
from typing import Any

import pytest
from pydantic import SecretStr

from core.judge_dispatch import AuthorityRefused
from judges.budget_authority import AuthorityRegistration, RegisteredBudgetAuthorityClient
from storage.judge_dispatch import (
    AttemptIdentity,
    AttemptPlan,
    AuthorityTerms,
    DeliveryReport,
    EvaluationCaps,
    EvaluationScope,
    SendState,
)
from tests.test_wire_output_schema import CONTRACTS_DIR, _assert_valid, _validator_for

pytestmark = pytest.mark.skipif(CONTRACTS_DIR is None, reason="canonical contracts required")


def _exchange(name: str) -> list[dict[str, Any]]:
    assert CONTRACTS_DIR is not None
    path = CONTRACTS_DIR / "examples" / "valid" / "budget_authority_exchange" / f"{name}.json"
    return [step for step in json.loads(path.read_text())["steps"] if "request" in step]


def _plan(reserve: dict[str, Any]) -> AttemptPlan:
    identity = AttemptIdentity.model_validate(reserve["attempt"])
    return AttemptPlan(
        identity=identity,
        scope=EvaluationScope(
            project_id="project-test",
            tenant_id=identity.tenant_id,
            application_id=identity.application_id,
            evaluation_id=identity.evaluation_id,
        ),
        bounds=reserve["attempt_bounds"],
        authority_terms=AuthorityTerms(
            policy_id=reserve["policy_id"],
            policy_version=reserve["policy_version"],
            subjects=reserve["budget_subjects"],
            required_windows=reserve["required_windows"],
        ),
    )


class _Script:
    def __init__(self, steps: list[dict[str, Any]]) -> None:
        self.steps = steps
        self.requests: list[dict[str, Any]] = []
        self.credentials: list[tuple[str, str, str]] = []
        self.registration = AuthorityRegistration(
            "https://authority.example/budget", "authority-test-ref"
        )
        self.validator = _validator_for("budget_authority_request.schema.json")

    def client(self) -> RegisteredBudgetAuthorityClient:
        return RegisteredBudgetAuthorityClient(
            {("tenant-1", "app-1"): self.registration},
            self.resolve,
            exchange=self.send,
        )

    async def resolve(self, tenant_id: str, app_id: str, alias: str) -> SecretStr:
        self.credentials.append((tenant_id, app_id, alias))
        return SecretStr("synthetic-credential")

    async def send(
        self, registration: AuthorityRegistration, credential: SecretStr, body: bytes
    ) -> bytes:
        assert registration == self.registration
        assert credential.get_secret_value() == "synthetic-credential"
        assert b"synthetic-credential" not in body
        request = json.loads(body, parse_float=Decimal)
        _assert_valid(self.validator, request)
        self.requests.append(request)
        expected = self.steps[len(self.requests) - 1]
        assert request["operation"] == expected["request"]["operation"]
        response = deepcopy(expected["response"])
        response["request_id"] = request["request_id"]
        return json.dumps(response).encode()


async def test_registered_client_round_trips_admission_authorization_and_settlement() -> None:
    steps = _exchange("aggregate_success_settled")
    script = _Script(steps)
    client = script.client()
    reserve = steps[0]["request"]
    plan = _plan(reserve)
    admission = await client.reserve(
        plan, EvaluationCaps.model_validate(reserve["evaluation_caps"]), key="reserve"
    )
    echoed, permit = await client.authorize(admission, key="authorize")
    assert echoed == admission and permit.identity == plan.identity
    report = DeliveryReport(
        reconciliation_id="report",
        send_state=SendState.SENT,
        input_tokens=20,
        cached_input_tokens=10,
        output_tokens=10,
        total_billable_tokens=30,
        cost={"amount": Decimal("0.00000003"), "currency": "USD", "pricing_version": "pricing.4"},
    )
    outcome = await client.reconcile(admission, report, supersedes=None, key="report")
    assert outcome.state == "SETTLED"
    assert len(script.requests[0]["required_windows"]) == 6
    assert script.requests[2]["actual_usage"]["cost"]["amount"] == Decimal("0.00000003")
    assert script.requests[2]["actual_usage"]["total_billable_tokens"] == 30
    assert set(script.credentials) == {("tenant-1", "app-1", "authority-test-ref")}


async def test_authority_rejects_a_mutated_authorization_snapshot() -> None:
    steps = _exchange("aggregate_success_settled")
    steps[1]["response"]["reservation"]["admitted_at"] = "2026-11-30T00:00:00Z"
    script = _Script(steps)
    client = script.client()
    reserve = steps[0]["request"]
    admission = await client.reserve(
        _plan(reserve), EvaluationCaps.model_validate(reserve["evaluation_caps"]), key="reserve"
    )
    with pytest.raises(AuthorityRefused, match="BUDGET_AUTHORITY_UNAVAILABLE"):
        await client.authorize(admission, key="authorize")


async def test_status_without_reservation_id_has_no_write_key_and_no_cross_scope_lookup() -> None:
    steps = _exchange("status_after_local_send_claim")
    status = [step for step in steps if step.get("request", {}).get("operation") == "STATUS"]
    script = _Script(status)
    client = script.client()
    identity = AttemptIdentity.model_validate(status[0]["request"]["attempt"])
    response = await client.status(identity)
    assert response.state == "DISPATCH_AUTHORIZED"
    assert (
        "idempotency_key" not in script.requests[0] and "reservation_id" not in script.requests[0]
    )
    other_tenant = identity.model_copy(update={"tenant_id": "other-tenant"})
    with pytest.raises(AuthorityRefused, match="BUDGET_AUTHORITY_UNAVAILABLE"):
        await client.status(other_tenant)
    assert len(script.requests) == len(script.credentials) == 1


async def test_reserve_rejects_an_inactive_window_even_when_bounds_increase() -> None:
    steps = _exchange("aggregate_success_settled")
    inactive = steps[0]["response"]["reservation"]["windows"][0]
    inactive.update(starts_at="2026-11-28T00:00:00Z", ends_at="2026-11-29T00:00:00Z")
    client = _Script(steps).client()
    reserve = steps[0]["request"]
    with pytest.raises(AuthorityRefused, match="BUDGET_AUTHORITY_UNAVAILABLE"):
        await client.reserve(
            _plan(reserve), EvaluationCaps.model_validate(reserve["evaluation_caps"]), key="reserve"
        )

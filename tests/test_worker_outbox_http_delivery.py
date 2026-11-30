"""Fast, mocked-transport tests for `worker.outbox_http_delivery`'s
`DeliverFn`: request shape, success/duplicate acknowledgement, and the
retry-by-raising behavior `worker.outbox_delivery.run_outbox_delivery_loop`
depends on for every non-2xx/transport-failure case. The real cross-repo
behavior (an actual Observability ingress, real PostgreSQL persistence,
genuine duplicate delivery) is proven separately in
`tests/conformance/test_outbox_cross_repo_delivery.py`, not here.
"""

from dataclasses import replace
from datetime import datetime, timezone

import httpx
import pytest

from core.verifier import Verifier
from schemas.verification import OverallVerdict, ResultStatus, Usage, VerificationRequest
from storage.models import ClaimFinding, ClaimSummary, OutboxEvent
from storage.postgres.backend import _dict_to_outbox_event, _outbox_event_to_dict
from tests.test_wire_output_schema import _assert_valid, _reliability_event_validator
from worker.outbox import build_outbox_event
from worker.outbox_http_delivery import (
    INGRESS_PATH,
    HttpOutboxDeliveryError,
    build_http_deliver,
    event_to_reliability_event_json,
)
from worker.settings import WorkerSettings


def _settings(token: str = "shared-secret") -> WorkerSettings:
    settings = WorkerSettings.__new__(WorkerSettings)
    settings.observability_workload_token = token
    return settings


def _event(event_id: str = "event-1") -> OutboxEvent:
    return OutboxEvent(
        event_id=event_id,
        tenant_id="tenant-a",
        evaluation_id="eval-1",
        project_id="project-a",
        application_id="app-a",
        occurred_at=datetime(2026, 10, 16, 12, 0, 0, tzinfo=timezone.utc),
        status=ResultStatus.COMPLETED.value,
        verdict=OverallVerdict.PASS.value,
        scores={},
        evaluator_version="0.0.0",
        calibration_class="class-1",
        qualification_status="QUALIFIED",
        usage_summary=Usage(),
    )


def test_wire_json_matches_reliability_event_shape() -> None:
    body = event_to_reliability_event_json(_event())
    assert body["schema_version"] == "0.1"
    # Corrected 2026-10-29: this previously asserted "...+00:00", which is
    # the same instant but violates contracts/v0.1's `Timestamp` pattern
    # ("Z suffix required"). The new `ReliabilityEvent` producer-output
    # schema suite (tests/test_wire_output_schema.py) caught the real
    # violation; `storage.models.to_wire_timestamp` is the fix.
    assert body["occurred_at"] == "2026-10-16T12:00:00Z"
    assert body["status"] == "COMPLETED"
    assert body["verdict"] == "PASS"
    # Unset optional fields are omitted; the event fixture is scoped so the
    # ADR-026 context revision field is contract-valid when present.
    assert body["project_id"] == "project-a"
    assert body["application_id"] == "app-a"
    assert "trace_id" not in body
    # ADR-022: `usage_summary`'s own unknown-cost leaves are likewise
    # omitted rather than nulled -- the schema types them number/string.
    assert "amount" not in body["usage_summary"]["cost"]
    assert "application_context_version" not in body


def test_application_context_version_is_delivered_when_known() -> None:
    result = Verifier().verify(
        VerificationRequest(
            request_id="req-context-wire",
            project_id="project-a",
            application_id="app-a",
            question="What does the evidence say?",
            answer="The answer is supported.",
            application_context_version="ctx-2026.11",
        ),
        tenant_id="tenant-a",
    )
    event = build_outbox_event(result)
    body = event_to_reliability_event_json(event)
    _assert_valid(_reliability_event_validator(), body)
    assert body["application_context_version"] == "ctx-2026.11"
    assert _dict_to_outbox_event(_outbox_event_to_dict(event)).application_context_version == (
        "ctx-2026.11"
    )


def test_legacy_prefixed_outbox_ids_are_normalized_for_collector() -> None:
    old_sync = replace(
        _event(),
        trace_id=f"trace_{'a' * 32}",
        span_id=f"span_{'b' * 16}",
        application_context_version="ctx-2026.11",
    )
    body = event_to_reliability_event_json(old_sync)
    _assert_valid(_reliability_event_validator(), body)
    assert body["trace_id"] == "a" * 32
    assert body["span_id"] == "b" * 16
    assert body["application_context_version"] == "ctx-2026.11"

    # Older async IDs include the job key rather than a plain hex suffix;
    # normalization must remain stable when the outbox retries delivery.
    old_async = replace(_event(), trace_id=f"trace_job_{'c' * 32}", span_id=f"span_job_{'c' * 32}")
    first = event_to_reliability_event_json(old_async)
    second = event_to_reliability_event_json(old_async)
    assert first["trace_id"] == second["trace_id"]
    assert first["span_id"] == second["span_id"]
    assert len(first["trace_id"]) == 32
    assert len(first["span_id"]) == 16


def test_caller_supplied_prefixed_correlation_ids_survive_delivery() -> None:
    event = replace(_event(), trace_id="trace_customer", span_id="span_customer")
    body = event_to_reliability_event_json(event)
    assert body["trace_id"] == "trace_customer"
    assert body["span_id"] == "span_customer"


def test_claim_summary_round_trips_through_the_wire_json() -> None:
    """ADR-022: a projection present on the event reaches the body; an
    absent one omits the key entirely (the contract's spelling of
    "unavailable"), never sends `null`."""
    with_summary = replace(
        _event(),
        claim_summary=ClaimSummary(
            total_claim_count=2,
            findings={"c1": ClaimFinding(status="SUPPORTED", rationale_code="DIRECT_SUPPORT")},
        ),
    )
    body = event_to_reliability_event_json(with_summary)
    assert body["claim_summary"] == {
        "total_claim_count": 2,
        "findings": {"c1": {"status": "SUPPORTED", "rationale_code": "DIRECT_SUPPORT"}},
    }

    assert "claim_summary" not in event_to_reliability_event_json(_event())


async def test_delivered_on_200_accepted() -> None:
    captured: dict[str, httpx.Request] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["request"] = request
        return httpx.Response(200, json={"event_id": "event-1", "status": "accepted"})

    client = httpx.AsyncClient(
        base_url="http://observability.test", transport=httpx.MockTransport(handler)
    )
    deliver = build_http_deliver(client, _settings(token="shared-secret"))
    assert await deliver(_event()) is True
    await client.aclose()

    request = captured["request"]
    assert request.url.path == INGRESS_PATH
    assert request.headers["authorization"] == "Bearer shared-secret"


async def test_delivered_on_200_duplicate() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"event_id": "event-1", "status": "duplicate"})

    client = httpx.AsyncClient(
        base_url="http://observability.test", transport=httpx.MockTransport(handler)
    )
    deliver = build_http_deliver(client, _settings())
    assert await deliver(_event()) is True
    await client.aclose()


@pytest.mark.parametrize("status_code", [400, 401, 429, 503])
async def test_non_200_response_raises_for_retry(status_code: int) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, json={"error": {"code": "X", "message": "nope"}})

    client = httpx.AsyncClient(
        base_url="http://observability.test", transport=httpx.MockTransport(handler)
    )
    deliver = build_http_deliver(client, _settings())
    with pytest.raises(HttpOutboxDeliveryError):
        await deliver(_event())
    await client.aclose()


async def test_200_with_a_different_events_receipt_raises_for_retry() -> None:
    """P2, `review-evidence/g6-2026-10-22/REVIEW.md`: a 200 alone does not
    prove the ingress accepted *this* event -- a misconfigured base_url or
    an intermediary proxy could return 200 for something else entirely."""

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"event_id": "some-other-event", "status": "accepted"})

    client = httpx.AsyncClient(
        base_url="http://observability.test", transport=httpx.MockTransport(handler)
    )
    deliver = build_http_deliver(client, _settings())
    with pytest.raises(HttpOutboxDeliveryError):
        await deliver(_event())
    await client.aclose()


async def test_200_with_an_unrecognized_status_raises_for_retry() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"event_id": "event-1", "status": "queued"})

    client = httpx.AsyncClient(
        base_url="http://observability.test", transport=httpx.MockTransport(handler)
    )
    deliver = build_http_deliver(client, _settings())
    with pytest.raises(HttpOutboxDeliveryError):
        await deliver(_event())
    await client.aclose()


async def test_200_with_a_non_json_body_raises_for_retry() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"OK")

    client = httpx.AsyncClient(
        base_url="http://observability.test", transport=httpx.MockTransport(handler)
    )
    deliver = build_http_deliver(client, _settings())
    with pytest.raises(HttpOutboxDeliveryError):
        await deliver(_event())
    await client.aclose()


async def test_transport_failure_raises_for_retry() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    client = httpx.AsyncClient(
        base_url="http://observability.test", transport=httpx.MockTransport(handler)
    )
    deliver = build_http_deliver(client, _settings())
    with pytest.raises(HttpOutboxDeliveryError):
        await deliver(_event())
    await client.aclose()

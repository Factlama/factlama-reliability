"""Deploy the real API, worker, Collector and Query on disposable databases."""

import base64
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

import httpx
import pytest
from testcontainers.community.postgres import PostgresContainer

from tests.conformance.test_adr026_selective_entrypoints import _request
from tests.conformance.test_outbox_cross_repo_delivery import (
    OBSERVABILITY_DIR,
    WORKLOAD_TOKEN,
    _asyncpg_url,
    _free_tcp_port,
    _observability_python,
    _wait_until_ready,
)
from tests.conformance.test_outbox_cross_repo_delivery import (
    observability_database_url as observability_database_url,
)
from tests.conformance.test_outbox_cross_repo_delivery import (
    observability_postgres_container as observability_postgres_container,
)
from tests.conformance.test_outbox_cross_repo_delivery import (
    observability_service as observability_service,
)
from tests.test_wire_output_schema import (
    _assert_valid,
    _reliability_event_validator,
    _verification_result_validator,
)

pytestmark = pytest.mark.skipif(
    OBSERVABILITY_DIR is None, reason="the provisioned Observability checkout is required"
)
_ROOT = Path(__file__).resolve().parents[2]
_TOKEN = "adr026-tenant-token"
_OTHER_TOKEN = "adr026-other-tenant-token"
_HEADERS = {"Authorization": f"Bearer {_TOKEN}"}


@contextmanager
def _process(
    args: list[str], cwd: Path, env: dict[str, str], log: Path | None = None
) -> Iterator[subprocess.Popen]:
    with log.open("a") if log is not None else nullcontext() as stream:
        proc = subprocess.Popen(
            args,
            cwd=cwd,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT if stream is not None else None,
        )
    try:
        yield proc
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)


@contextmanager
def _uvicorn(
    python: str, application: str, cwd: Path, env: dict[str, str], log: Path | None = None
) -> Iterator[str]:
    port = _free_tcp_port()
    url = f"http://127.0.0.1:{port}"
    with _process(
        [python, "-m", "uvicorn", application, "--host", "127.0.0.1", "--port", str(port)],
        cwd,
        env,
        log,
    ):
        _wait_until_ready(url)
        yield url


def _test_env() -> dict[str, str]:
    return {name: value for name, value in os.environ.items() if not name.startswith("FACTLAMA_")}


def _credentials() -> str:
    return json.dumps(
        {
            _TOKEN: {
                "tenant_id": "tenant-a",
                "project_id": "proj-a",
                "application_id": "app-a",
                "execution_storage_grant": "DURABLE_ENCRYPTED",
            },
            _OTHER_TOKEN: {
                "tenant_id": "other-tenant",
                "project_id": "proj-a",
                "application_id": "app-a",
            },
        }
    )


@pytest.fixture
def deployed(
    tmp_path: Path, observability_service: str, observability_database_url: str
) -> Iterator[tuple[str, str, Path, Path]]:
    assert OBSERVABILITY_DIR is not None
    send_file = tmp_path / "synthetic-sends"
    log_file = tmp_path / "reliability.log"
    test_env = _test_env()
    query_environment = {
        **test_env,
        "FACTLAMA_DATABASE_URL": observability_database_url,
        "FACTLAMA_TENANT_CREDENTIALS": _credentials(),
        "FACTLAMA_QUERY_CURSOR_SECRET": "0123456789abcdefghijklmnopqrstuvwxyz0123456789",
    }
    with PostgresContainer("postgres:16-alpine") as database:
        reliability_environment = {
            **test_env,
            "FACTLAMA_DATABASE_URL": _asyncpg_url(database),
            "FACTLAMA_TENANT_CREDENTIALS": _credentials(),
            "FACTLAMA_EXECUTION_STORAGE_KEYS": json.dumps(
                {"synthetic-key": base64.b64encode(b"e" * 32).decode()}
            ),
            "FACTLAMA_EXECUTION_STORAGE_ACTIVE_KEY_ID": "synthetic-key",
            "FACTLAMA_OBSERVABILITY_INGRESS_URL": observability_service,
            "FACTLAMA_OBSERVABILITY_WORKLOAD_TOKEN": WORKLOAD_TOKEN,
            "FACTLAMA_ADR026_TEST_SENDS": str(send_file),
            "FACTLAMA_RELIABILITY_DEFAULT_JUDGE_PROFILE": json.dumps(
                {
                    "profile_id": "offline-profile",
                    "configuration_version": "v1",
                    "credential_ref": "offline-key",
                }
            ),
        }
        subprocess.run(
            [sys.executable, "-m", "alembic", "upgrade", "head"],
            cwd=_ROOT,
            env=reliability_environment,
            check=True,
            capture_output=True,
            text=True,
        )
        with (
            _uvicorn(
                _observability_python(), "query.api.app:app", OBSERVABILITY_DIR, query_environment
            ) as query,
            _uvicorn(
                sys.executable,
                "tests.adr026_deployment_fixture:app",
                _ROOT,
                reliability_environment,
                log_file,
            ) as api,
            _process(
                [sys.executable, "-m", "tests.adr026_deployment_fixture"],
                _ROOT,
                reliability_environment,
                log_file,
            ),
        ):
            yield api, query, send_file, log_file


def _poll(
    client: httpx.Client, url: str, predicate: Callable[[httpx.Response], bool]
) -> httpx.Response:
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        response = client.get(url)
        if predicate(response):
            return response
        time.sleep(0.10)
    raise AssertionError(
        f"result did not become visible at {url}: {response.status_code} {response.text}"
    )


def _submit(
    client: httpx.Client, base_url: str, payload: dict[str, Any], key: str
) -> dict[str, Any]:
    submitted = client.post(
        f"{base_url}/v0.1/verification-jobs", json=payload, headers={"Idempotency-Key": key}
    )
    assert submitted.status_code == 202, submitted.text
    job_url = f"{base_url}/v0.1/verification-jobs/{submitted.json()['job_id']}"
    job = _poll(
        client,
        job_url,
        lambda response: (
            response.status_code == 200 and response.json()["state"] in ("SUCCEEDED", "FAILED")
        ),
    )
    assert job.json()["state"] == "SUCCEEDED", job.text
    result = client.get(f"{base_url}/v0.1/verifications/{job.json()['evaluation_id']}")
    assert result.status_code == 200, result.text
    _assert_valid(_verification_result_validator(), result.json())
    return result.json()


def test_deployed_synthetic_budget_context_and_metadata_projection(
    deployed: tuple[str, str, Path, Path],
) -> None:
    api, query, sends, logs = deployed
    first = _request().model_dump(mode="json", exclude_none=True, exclude={"judge_profile"})
    first["policy"]["capture"]["mode"] = "NONE"
    first.update(trace_id="a" * 32, span_id="a" * 16)
    assert first["application_context_version"] == "context-v7"
    second = {
        **first,
        "application_context_version": "context-v8",
        "request_id": "request-v8",
        "evidence": [],
        "disable_judge_call": True,
        "trace_id": "b" * 32,
        "span_id": "b" * 16,
    }
    with httpx.Client(headers=_HEADERS, timeout=5) as client:
        synchronous = client.post(f"{api}/v0.1/verifications", json=first)
        assert synchronous.status_code == 200, synchronous.text
        sync_result = synchronous.json()
        _assert_valid(_verification_result_validator(), sync_result)
        assert sync_result["provenance"]["application_context_version"] == "context-v7"
        assert sync_result["provenance"]["judge_coverage"] == "INCOMPLETE"
        assert sync_result["abstention_reason"] == "BUDGET_EXHAUSTED"
        disabled = client.post(f"{api}/v0.1/verifications", json=second)
        assert (
            disabled.status_code == 200
            and disabled.json()["provenance"]["judge_coverage"] == "NOT_REQUIRED"
        )
        assert sends.read_text().splitlines() == ["send"]

        durable_first = _submit(client, api, first, "job-v7")
        durable_second = _submit(client, api, second, "job-v8")
        assert durable_first["evaluation_id"] != durable_second["evaluation_id"]
        assert durable_first["evaluation_id"] != sync_result["evaluation_id"]
        assert durable_first["provenance"]["application_context_version"] == "context-v7"
        assert durable_second["provenance"]["application_context_version"] == "context-v8"
        assert all(
            claim["text_status"] == "NOT_STORED" and "text" not in claim
            for claim in durable_first["claims"] + durable_second["claims"]
        )
        assert sends.read_text().splitlines() == ["send", "send"]

        event_urls = [
            f"{query}/v0.1/ai/evaluations/{result['evaluation_id']}"
            for result in (durable_first, durable_second)
        ]
        event_first, event_second = [
            _poll(client, url, lambda response: response.status_code == 200) for url in event_urls
        ]
        _assert_valid(_reliability_event_validator(), event_first.json())
        _assert_valid(_reliability_event_validator(), event_second.json())
        assert event_first.json()["application_context_version"] == "context-v7"
        assert event_second.json()["application_context_version"] == "context-v8"
        assert event_first.json()["judge_summary"] == {
            "mode": "FORCE_LLM",
            "coverage": "INCOMPLETE",
            "judged": 1,
            "unavailable": 1,
            "failed": 0,
            "uncertain": 0,
            "budget_exhausted": 1,
        }
        assert event_second.json()["judge_summary"]["coverage"] == "NOT_REQUIRED"
        assert event_first.json()["usage_summary"]["total_tokens"] == 30
        assert "total_tokens" not in event_second.json()["usage_summary"]
        assert event_second.json()["usage_summary"]["cost"]["status"] == "UNAVAILABLE"
        for event_url, finding in zip(
            event_urls, ("SUPPORTED", "INSUFFICIENT_EVIDENCE"), strict=True
        ):
            claims = client.get(f"{event_url}/claims")
            assert claims.status_code == 200, claims.text
            assert {claim["status"] for claim in claims.json()["claims"]} == {finding}
            wrong_scope = client.get(event_url, headers={"Authorization": f"Bearer {_OTHER_TOKEN}"})
            assert wrong_scope.status_code == 404
            wrong_scope_claims = client.get(
                f"{event_url}/claims", headers={"Authorization": f"Bearer {_OTHER_TOKEN}"}
            )
            assert wrong_scope_claims.status_code == 404
        listed = client.get(f"{query}/v0.1/ai/evaluations")
        assert listed.status_code == 200, listed.text
        by_id = {item["evaluation_id"]: item for item in listed.json()["items"]}
        for event in (event_first.json(), event_second.json()):
            assert by_id[event["evaluation_id"]]["occurred_at"] == event["occurred_at"]
            _assert_valid(_reliability_event_validator(), by_id[event["evaluation_id"]])
        # The sync API returns its result without creating an outbox row.
        assert (
            client.get(f"{query}/v0.1/ai/evaluations/{sync_result['evaluation_id']}").status_code
            == 404
        )

    raw_logs = logs.read_text()
    for marker in ("Paris", "synthetic-only-key", "offline-key", "provider_request_id"):
        assert (
            marker not in event_first.text
            and marker not in event_second.text
            and marker not in raw_logs
        )
    events = [
        json.loads(line.split("core.evaluation_logging: ", 1)[1])
        for line in raw_logs.splitlines()
        if "core.evaluation_logging: {" in line
    ]
    actual = {
        (event["evaluation_id"], event["execution"], event["application_context_version"])
        for event in events
    }
    assert {
        (sync_result["evaluation_id"], "SYNCHRONOUS", "context-v7"),
        (disabled.json()["evaluation_id"], "SYNCHRONOUS", "context-v8"),
        (durable_first["evaluation_id"], "DURABLE_WORKER", "context-v7"),
        (durable_second["evaluation_id"], "DURABLE_WORKER", "context-v8"),
    } <= actual
    expected_correlation = {
        result["evaluation_id"]: (result["trace_id"], result["span_id"])
        for result in (sync_result, disabled.json(), durable_first, durable_second)
    }
    assert {
        event["evaluation_id"]: (event["trace_id"], event["span_id"]) for event in events
    } == expected_correlation
    assert all(
        set(event)
        == {
            "event",
            "evaluation_id",
            "execution",
            "application_context_version",
            "tenant_id",
            "project_id",
            "application_id",
            "status",
            "verdict",
            "judge_coverage",
            "trace_id",
            "span_id",
        }
        for event in events
    )

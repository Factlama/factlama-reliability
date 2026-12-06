"""Metadata-only structured completion logs shared by API and worker."""

import json
import logging
import re
from typing import Literal

from schemas.verification import VerificationResult

logger = logging.getLogger(__name__)


def log_evaluation(
    result: VerificationResult, execution: Literal["SYNCHRONOUS", "DURABLE_WORKER"]
) -> None:
    revision = result.provenance.application_context_version
    coverage = result.provenance.judge_coverage
    if revision is None and coverage is None:
        return
    fields = {
        "event": "verification.completed",
        "execution": execution,
        "tenant_id": result.tenant_id,
        "project_id": result.project_id,
        "application_id": result.application_id,
        "evaluation_id": result.evaluation_id,
        "status": result.status.value,
        "verdict": result.verdict.value,
    }
    if revision is not None:
        fields["application_context_version"] = revision
    if coverage is not None:
        fields["judge_coverage"] = coverage
    for name, value, width in (("trace_id", result.trace_id, 32), ("span_id", result.span_id, 16)):
        if (
            value is not None
            and re.fullmatch(rf"[0-9a-f]{{{width}}}", value)
            and value != "0" * width
        ):
            fields[name] = value
    logger.info("%s", json.dumps(fields, sort_keys=True, separators=(",", ":")))

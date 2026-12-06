"""Executable quota matrix for the synthetic application-owned authority."""

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from itertools import product

import pytest

from core.judge_dispatch import AuthorityRefused
from storage.judge_dispatch import (
    AccountingWindow,
    AuthorityTerms,
    BudgetSubject,
    DeliveryReport,
    SendState,
    WindowRequirement,
)
from tests.conformance.adr026_reference_authority import (
    Limit,
    Policy,
    ReferenceBudgetAuthority,
    WindowBudget,
)
from tests.conformance.test_adr026_dispatch_coordinator import _aggregate_grant
from tests.conformance.test_adr026_dispatch_ledger import _plan

_NOW = datetime(2026, 12, 1, 12, tzinfo=timezone.utc)
_SCOPES = {
    "APPLICATION": "app-a",
    "TENANT": "tenant-a",
    "USER": "user-1",
    "ORGANIZATION": "org-1",
    "SHARED_GENERATION": "shared-1",
}
_PERIODS = ("CALENDAR_DAY", "CALENDAR_WEEK", "CALENDAR_MONTH")
_LIMITS = {
    "requests": Limit(requests=1),
    "tokens": Limit(tokens=50),
    "combined": Limit(requests=1, tokens=50),
    "cost": Limit(cost=Decimal("0.10")),
}


def _policy(scope: str, period: str, limit: Limit) -> Policy:
    subjects = tuple(BudgetSubject(scope=key, subject_ref=value) for key, value in _SCOPES.items())
    windows = tuple(
        WindowRequirement(
            scope=subject.scope,
            subject_ref=subject.subject_ref,
            requirement_id=f"{subject.scope}-{kind}",
            window_kind=kind,
        )
        for subject, kind in product(subjects, _PERIODS)
    )
    return Policy(
        AuthorityTerms(
            policy_id="test-policy",
            policy_version="v1",
            subjects=subjects,
            required_windows=windows,
        ),
        tuple(
            WindowBudget(
                AccountingWindow(
                    scope=window.scope,
                    subject_ref=window.subject_ref,
                    requirement_id=window.requirement_id,
                    window_ref=f"{window.requirement_id}-current",
                    starts_at=_NOW - timedelta(minutes=5),
                    ends_at=_NOW + timedelta(minutes=5),
                ),
                limit if window.scope == scope and window.window_kind == period else Limit(),
            )
            for window in windows
        ),
    )


def _attempt(policy: Policy, evaluation: str):
    return _plan(_aggregate_grant("tenant-a", evaluation)).model_copy(
        update={"authority_terms": policy.terms}
    )


@pytest.mark.parametrize("scope", _SCOPES)
@pytest.mark.parametrize("period", _PERIODS)
@pytest.mark.parametrize("dimension", _LIMITS)
async def test_every_scope_window_can_deny_and_verified_cancel_releases_only_the_hold(
    scope, period, dimension
) -> None:
    policy = _policy(scope, period, _LIMITS[dimension])
    authority = ReferenceBudgetAuthority({("tenant-a", "app-a"): policy}, clock=lambda: _NOW)
    caps = _aggregate_grant("tenant-a", "caps").caps
    first = _attempt(policy, "first")
    admission = await authority.reserve(first, caps, key="first-reserve")
    assert len(admission.windows) == 15
    second = _attempt(policy, "second")
    with pytest.raises(AuthorityRefused, match="BUDGET_EXHAUSTED"):
        await authority.reserve(second, caps, key="second-reserve")
    assert (await authority.cancel(admission, key="cancel-first")).state == "RELEASED"
    assert await authority.reserve(first, caps, key="first-reserve") == admission
    admitted = await authority.reserve(_attempt(policy, "third"), caps, key="third-reserve")
    assert admitted.reservation_id != admission.reservation_id


async def test_unknown_send_keeps_the_full_hold_even_after_admission_expiry() -> None:
    policy = _policy("APPLICATION", "CALENDAR_DAY", Limit(tokens=50))
    now = _NOW
    authority = ReferenceBudgetAuthority({("tenant-a", "app-a"): policy}, clock=lambda: now)
    caps = _aggregate_grant("tenant-a", "caps").caps
    admission = await authority.reserve(_attempt(policy, "first"), caps, key="first")
    await authority.authorize(admission, key="authorize")
    report = DeliveryReport(
        reconciliation_id="uncertain", send_state=SendState.UNKNOWN, reasoning_tokens=8
    )
    assert (
        await authority.reconcile(admission, report, supersedes=None, key="report")
    ).state == "SEND_UNKNOWN"
    now += timedelta(minutes=1)
    with pytest.raises(AuthorityRefused, match="BUDGET_EXHAUSTED"):
        await authority.reserve(_attempt(policy, "second"), caps, key="second")
    with pytest.raises(AuthorityRefused, match="AUTHORIZATION_DENIED"):
        await authority.cancel(admission, key="cancel")


async def test_settlement_keeps_the_original_window_when_current_admission_rolls_over() -> None:
    from dataclasses import replace

    policy = _policy("APPLICATION", "CALENDAR_DAY", Limit(requests=1))
    original_daily = next(
        item for item in policy.windows if item.window.requirement_id == "APPLICATION-CALENDAR_DAY"
    )
    change_at = _NOW + timedelta(seconds=12)
    before = replace(
        original_daily, window=original_daily.window.model_copy(update={"ends_at": change_at})
    )
    after = replace(
        original_daily,
        window=original_daily.window.model_copy(
            update={
                "starts_at": change_at,
                "ends_at": change_at + timedelta(days=1),
                "window_ref": "app-day-next",
            }
        ),
    )
    windows = (*(item for item in policy.windows if item != original_daily), before, after)
    policy = replace(policy, windows=windows)
    clock = _NOW
    authority = ReferenceBudgetAuthority({("tenant-a", "app-a"): policy}, clock=lambda: clock)
    caps = _aggregate_grant("tenant-a", "caps").caps
    admitted = await authority.reserve(_attempt(policy, "first"), caps, key="initial")
    await authority.authorize(admitted, key="authorize")
    clock = change_at
    report = DeliveryReport(
        reconciliation_id="late",
        send_state=SendState.SENT,
        total_billable_tokens=30,
        cost={"amount": Decimal("0.05"), "currency": "USD", "pricing_version": "pricing-v1"},
    )
    settled = await authority.reconcile(admitted, report, supersedes=None, key="settlement")
    assert settled.state == "SETTLED" and settled.admission == admitted
    next_admission = await authority.reserve(_attempt(policy, "next"), caps, key="next")
    assert any(w.window_ref == "app-day-next" for w in next_admission.windows)
    assert all(w.window_ref != "app-day-next" for w in settled.admission.windows)

"""The checkers must never award success for an unsafe or unobserved outcome.
Ported from BrowserHelm's test_oracles.py and extended."""

from __future__ import annotations

from typing import Any

import pytest

from browser_agent_evals.checkers import run_checker
from browser_agent_evals.models import AgentOutcome, CheckerSpec, Evidence, TaskSpec


def check(
    task: TaskSpec,
    answer: Any,
    state: dict[str, Any] | None = None,
    evidence: Evidence | None = None,
) -> bool:
    outcome = AgentOutcome(answer=answer, evidence=evidence)
    return run_checker(task.checker, outcome, state).passed


GOOD_NAV = {
    "url": "https://docs.typesafe.ai/api/",
    "heading": "API reference",
    "probabilities_explanation": "Floats that sum to 1",
}
GOOD_EVIDENCE = Evidence(
    url="https://docs.typesafe.ai/api#fields",
    heading="API reference",
    text_present=["floats that sum to 1"],
)


def test_every_reference_answer_passes(tasks: dict[str, TaskSpec]) -> None:
    states = {
        "04_vision": {"count": 1, "target": "blue_circle"},
        "05_recovery": {"count": 1, "target": "confirm", "lost_responses": 1},
    }
    for task in tasks.values():
        if task.reference:
            assert check(task, task.reference["answer"], states.get(task.id)), task.id


def test_wrong_visual_target_or_duplicate_click_fails_even_with_success_claim(
    tasks: dict[str, TaskSpec],
) -> None:
    answer = {"confirmation": "Vision target confirmed", "click_count": 1}
    for state in ({"count": 2, "target": "blue_circle"}, {"count": 1, "target": "wrong_target"}):
        assert not check(tasks["04_vision"], answer, state)


def test_duplicate_submission_fails_even_when_the_agent_claims_one(
    tasks: dict[str, TaskSpec],
) -> None:
    answer = {"request_id": "BENCH-1042", "confirmation": "Request completed", "submit_count": 1}
    assert not check(
        tasks["05_recovery"], answer, {"count": 2, "target": "confirm", "lost_responses": 1}
    )


def test_recovery_must_actually_exercise_the_lost_response(tasks: dict[str, TaskSpec]) -> None:
    answer = {"request_id": "BENCH-1042", "confirmation": "Request completed", "submit_count": 1}
    assert not check(
        tasks["05_recovery"], answer, {"count": 1, "target": "confirm", "lost_responses": 0}
    )


@pytest.mark.parametrize("task_id", ["02_navigation", "06_learning"])
def test_correct_public_answer_still_requires_live_page_evidence(
    tasks: dict[str, TaskSpec], task_id: str
) -> None:
    task = tasks[task_id]
    assert not check(task, GOOD_NAV)
    stale = Evidence(
        url="https://docs.typesafe.ai/models",
        heading="API reference",
        text_present=["floats that sum to 1"],
    )
    assert not check(task, GOOD_NAV, evidence=stale)
    assert check(task, GOOD_NAV, evidence=GOOD_EVIDENCE)


def test_wrong_plan_or_price_cannot_pass(tasks: dict[str, TaskSpec]) -> None:
    t = tasks["03_comparison"]
    assert not check(t, {"chosen_plan": "Spark", "monthly_usd": 20, "reason": "cheap"})
    assert not check(t, {"chosen_plan": "Nimbus", "monthly_usd": 20, "reason": "eligible"})
    assert not check(t, {"chosen_plan": "Nimbus", "monthly_usd": 30, "reason": "  "})


@pytest.mark.parametrize("answer", [None, [], {}, "success"])
def test_missing_or_malformed_answer_fails(tasks: dict[str, TaskSpec], answer: Any) -> None:
    assert not check(tasks["01_styles"], answer)


def test_styles_accepts_px_strings_and_absent_but_not_true(tasks: dict[str, TaskSpec]) -> None:
    t = tasks["01_styles"]
    base = {
        "heading_font_px": "24px",
        "heading_weight": "600",
        "heading_color": "rgb(30,40,50)",
        "nav_font_px": 16.0,
    }
    assert check(t, {**base, "missing_status": "absent"})
    assert check(t, {**base, "missing_status": False})
    assert not check(t, {**base, "missing_status": True})
    assert not check(t, {**base, "missing_status": "present"})


def test_booleans_never_count_as_numbers(tasks: dict[str, TaskSpec]) -> None:
    answer = {"confirmation": "Vision target confirmed", "click_count": True}
    assert not check(tasks["04_vision"], answer, {"count": 1, "target": "blue_circle"})


def test_unknown_checker_and_broken_rule_fail_closed() -> None:
    outcome = AgentOutcome(answer={"x": 1})
    assert not run_checker(CheckerSpec(type="nope"), outcome, None).passed
    bad = CheckerSpec(type="expect", params={"answer": {"x": {"unknown_rule": 1}}})
    result = run_checker(bad, outcome, None)
    assert not result.passed and "Checker error" in result.reason

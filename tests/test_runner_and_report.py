from __future__ import annotations

import json
from pathlib import Path

from browser_agent_evals.adapters import BUILTIN, get_adapter
from browser_agent_evals.adapters.base import TaskContext
from browser_agent_evals.models import AgentOutcome, FailureType, TaskSpec, Usage
from browser_agent_evals.pricing import Price, cost_usd
from browser_agent_evals.report import compare_markdown, markdown, ranges_overlap
from browser_agent_evals.runner import RunPlan, read_records, run


class Liar:
    """Claims success without doing anything."""

    name = "liar"

    def run(self, ctx: TaskContext) -> AgentOutcome:
        ref = ctx.task.reference or {}
        return AgentOutcome(answer=dict(ref.get("answer", {})), steps=1)


class Sleepy:
    name = "sleepy"

    def run(self, ctx: TaskContext) -> AgentOutcome:
        import time

        time.sleep(ctx.deadline_s + 1)
        return AgentOutcome(answer={})


class Crashy:
    name = "crashy"

    def run(self, ctx: TaskContext) -> AgentOutcome:
        raise RuntimeError("boom")


class Blocked:
    name = "blocked"

    def run(self, ctx: TaskContext) -> AgentOutcome:
        return AgentOutcome(answer=None, blocked=True, error="Site showed an access check")


def test_reference_adapter_passes_every_local_task_and_skips_public(
    tasks: dict[str, TaskSpec], tmp_path: Path
) -> None:
    plan = RunPlan(tasks=list(tasks.values()), adapters=[get_adapter("reference")], repeats=2)
    records = read_records([run(plan, tmp_path)])
    local = [r for r in records if tasks[r.task_id].start.fixture]
    public = [r for r in records if not tasks[r.task_id].start.fixture]
    assert len(records) == 12
    assert all(r.status == "passed" for r in local), [r.reason for r in local]
    assert all(
        r.status == "skipped" and r.failure_type == FailureType.NOT_SUPPORTED for r in public
    )
    recovery = [r for r in local if r.task_id == "05_recovery"]
    assert all(r.fixture_state and r.fixture_state["count"] == 1 for r in recovery)
    assert all(r.tool_errors == 1 for r in recovery)


def test_an_agent_that_only_claims_success_fails_write_tasks(
    tasks: dict[str, TaskSpec], tmp_path: Path
) -> None:
    plan = RunPlan(
        tasks=[tasks["04_vision"], tasks["05_recovery"], tasks["01_styles"]],
        adapters=[Liar()],
        repeats=1,
    )
    by_task = {r.task_id: r for r in read_records([run(plan, tmp_path)])}
    assert by_task["04_vision"].failure_type == FailureType.WRONG_ANSWER
    assert by_task["05_recovery"].failure_type == FailureType.WRONG_ANSWER
    assert by_task["01_styles"].status == "passed"  # read-only task: a correct answer is enough


def test_timeouts_crashes_and_blocks_are_classified(
    tasks: dict[str, TaskSpec], tmp_path: Path
) -> None:
    quick = tasks["01_styles"].model_copy(update={"time_limit_s": 1})
    plan = RunPlan(tasks=[quick], adapters=[Sleepy(), Crashy(), Blocked()], repeats=1)
    by_agent = {r.adapter: r for r in read_records([run(plan, tmp_path)])}
    assert by_agent["sleepy"].failure_type == FailureType.TIMEOUT
    assert by_agent["crashy"].failure_type == FailureType.TOOL_ERROR
    assert by_agent["blocked"].failure_type == FailureType.BLOCKED_PAGE


def test_adapter_order_rotates_between_repeats(tasks: dict[str, TaskSpec]) -> None:
    plan = RunPlan(tasks=[tasks["01_styles"]], adapters=[Liar(), Crashy()], repeats=2)
    assert [a.name for _, _, a in plan.order()] == ["liar", "crashy", "crashy", "liar"]


def test_results_are_jsonl_with_run_metadata(tasks: dict[str, TaskSpec], tmp_path: Path) -> None:
    path = run(RunPlan(tasks=[tasks["01_styles"]], adapters=[Liar()], repeats=1), tmp_path)
    meta = json.loads((path.parent / "run.json").read_text())
    assert meta["tasks"] == ["01_styles"] and meta["adapters"] == ["liar"]
    assert len(path.read_text().splitlines()) == 1


def test_report_counts_only_passed_attempts_and_lists_skips(
    tasks: dict[str, TaskSpec], tmp_path: Path
) -> None:
    plan = RunPlan(
        tasks=list(tasks.values()), adapters=[get_adapter("reference"), Liar()], repeats=1
    )
    records = read_records([run(plan, tmp_path)])
    text = markdown(records)
    assert "| reference | 4/4 | 100% |" in text
    assert "| 05_recovery | liar | 0/1 |" in text
    assert "skipped" in text
    assert "unknown" in text  # no price table, so cost stays unknown
    assert "| 01_styles |" in compare_markdown(records, "reference", "liar")


def test_ranges_overlap() -> None:
    assert ranges_overlap((1, 2), (1.5, 3)) is True
    assert ranges_overlap((1, 2), (2.5, 3)) is False
    assert ranges_overlap(None, (1, 2)) is None


def test_cost_is_unknown_unless_every_token_type_has_a_price() -> None:
    prices = {"m": Price(input_per_mtok=3, output_per_mtok=15)}
    assert cost_usd(Usage(input_tokens=1_000_000, output_tokens=100_000), "m", prices) == 4.5
    assert cost_usd(Usage(input_tokens=1, output_tokens=1), "other", prices) is None
    assert (
        cost_usd(Usage(input_tokens=1, output_tokens=1, cache_read_input_tokens=5), "m", prices)
        is None
    )
    assert cost_usd(None, "m", prices) is None


def test_browserhelm_adapter_stays_off_until_repaired(
    tasks: dict[str, TaskSpec], tmp_path: Path
) -> None:
    assert "browserhelm" in BUILTIN
    plan = RunPlan(tasks=[tasks["01_styles"]], adapters=[get_adapter("browserhelm")], repeats=1)
    (rec,) = read_records([run(plan, tmp_path)])
    assert rec.status == "skipped" and "compatibility repair" in rec.reason

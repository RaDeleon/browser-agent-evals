"""Run tasks against adapters, check every attempt, and write JSONL."""

from __future__ import annotations

import concurrent.futures
import datetime as dt
import json
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from browser_agent_evals import __version__
from browser_agent_evals.adapters.base import Adapter, NotSupported, TaskContext, build_prompt
from browser_agent_evals.checkers import run_checker
from browser_agent_evals.fixtures import FixtureServer
from browser_agent_evals.models import AgentOutcome, FailureType, RunRecord, TaskSpec
from browser_agent_evals.pricing import Price, cost_usd


@dataclass(frozen=True)
class RunPlan:
    tasks: Sequence[TaskSpec]
    adapters: Sequence[Adapter]
    repeats: int = 3

    def order(self) -> Iterator[tuple[int, TaskSpec, Adapter]]:
        """Rotate adapter order each repeat so no agent always goes first."""
        n = len(self.adapters)
        for repeat in range(self.repeats):
            shift = repeat % n if n else 0
            rotated = list(self.adapters[shift:]) + list(self.adapters[:shift])
            for task in self.tasks:
                for adapter in rotated:
                    yield repeat + 1, task, adapter


def _classify(outcome: AgentOutcome) -> FailureType | None:
    if outcome.blocked:
        return FailureType.BLOCKED_PAGE
    if not isinstance(outcome.answer, dict):
        return FailureType.TOOL_ERROR if outcome.error else FailureType.NO_ANSWER
    return None


def run_one(
    run_id: str,
    repeat: int,
    task: TaskSpec,
    adapter: Adapter,
    server: FixtureServer,
    prices: dict[str, Price],
) -> RunRecord:
    started_at = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    if task.start.fixture:
        start_url = server.new_attempt(task.start.fixture, task.fixture_options)
    else:
        assert task.start.url is not None
        start_url = task.start.url
    ctx = TaskContext(
        task=task,
        start_url=start_url,
        deadline_s=float(task.time_limit_s),
        prompt=build_prompt(task, start_url),
    )

    def record(
        status: str,
        failure: FailureType | None,
        reason: str,
        elapsed: float,
        outcome: AgentOutcome | None,
    ) -> RunRecord:
        state = server.state(start_url) if task.start.fixture else None
        return RunRecord.model_validate(
            {
                "run_id": run_id,
                "task_id": task.id,
                "group": task.group,
                "adapter": adapter.name,
                "repeat": repeat,
                "status": status,
                "failure_type": failure,
                "reason": reason,
                "elapsed_s": round(elapsed, 3),
                "steps": outcome.steps if outcome else 0,
                "tool_errors": outcome.tool_errors if outcome else 0,
                "usage": outcome.usage if outcome else None,
                "model": outcome.model if outcome else None,
                "cost_usd": cost_usd(outcome.usage, outcome.model, prices) if outcome else None,
                "answer": outcome.answer if outcome else None,
                "fixture_state": state,
                "started_at": started_at,
                "harness_version": __version__,
            }
        )

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    clock = time.monotonic()
    future = pool.submit(adapter.run, ctx)
    try:
        outcome = future.result(timeout=ctx.deadline_s)
    except concurrent.futures.TimeoutError:
        pool.shutdown(wait=False, cancel_futures=True)
        return record("failed", FailureType.TIMEOUT, "Time limit reached", ctx.deadline_s, None)
    except NotSupported as exc:
        pool.shutdown(wait=False)
        return record("skipped", FailureType.NOT_SUPPORTED, str(exc), 0.0, None)
    except Exception as exc:
        pool.shutdown(wait=False)
        elapsed = time.monotonic() - clock
        return record(
            "failed", FailureType.TOOL_ERROR, f"Adapter raised {type(exc).__name__}", elapsed, None
        )
    elapsed = time.monotonic() - clock  # start URL to final answer; checking is outside
    pool.shutdown(wait=False)

    failure = _classify(outcome)
    if failure is not None:
        return record("failed", failure, outcome.error or failure.value, elapsed, outcome)
    state = server.state(start_url) if task.start.fixture else None
    check = run_checker(task.checker, outcome, state)
    if check.passed:
        return record("passed", None, check.reason, elapsed, outcome)
    return record("failed", FailureType.WRONG_ANSWER, check.reason, elapsed, outcome)


def run(
    plan: RunPlan,
    out_dir: Path,
    prices: dict[str, Price] | None = None,
    on_record: Callable[[RunRecord], None] | None = None,
) -> Path:
    """Run the plan and return the path of the results JSONL. Each record is
    written as soon as it exists, so an interrupted run keeps what it did."""
    run_id = dt.datetime.now(dt.UTC).strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    folder = out_dir / run_id
    folder.mkdir(parents=True, exist_ok=False)
    meta = {
        "run_id": run_id,
        "harness_version": __version__,
        "repeats": plan.repeats,
        "tasks": [t.id for t in plan.tasks],
        "adapters": [a.name for a in plan.adapters],
    }
    (folder / "run.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    path = folder / "results.jsonl"
    with FixtureServer() as server, path.open("w", encoding="utf-8") as fh:
        for repeat, task, adapter in plan.order():
            rec = run_one(run_id, repeat, task, adapter, server, prices or {})
            fh.write(rec.model_dump_json() + "\n")
            fh.flush()
            if on_record:
                on_record(rec)
    return path


def read_records(paths: Sequence[Path]) -> list[RunRecord]:
    records: list[RunRecord] = []
    for p in paths:
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(RunRecord.model_validate_json(line))
    return records

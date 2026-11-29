"""Summaries and Markdown reports.

Rules the numbers follow:
- Time, steps and cost count only passed attempts, so a fast wrong answer
  never looks good.
- Skipped attempts are listed, never counted as passes or failures.
- Cost is reported only when every passed attempt had a known cost.
- A time difference is called real only when the two ranges don't overlap.
"""

from __future__ import annotations

import statistics
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from browser_agent_evals.models import RunRecord


@dataclass(frozen=True)
class Cell:
    task_id: str
    adapter: str
    attempts: int
    passed: int
    skipped: int
    times: tuple[float, ...]
    steps: tuple[int, ...]
    costs: tuple[float | None, ...]
    failures: tuple[str, ...]

    @property
    def scored(self) -> int:
        return self.attempts - self.skipped

    @property
    def success_rate(self) -> float | None:
        return self.passed / self.scored if self.scored else None

    @property
    def median_s(self) -> float | None:
        return statistics.median(self.times) if self.times else None

    @property
    def time_range(self) -> tuple[float, float] | None:
        return (min(self.times), max(self.times)) if self.times else None

    @property
    def median_cost(self) -> float | None:
        if not self.costs or any(c is None for c in self.costs):
            return None
        return statistics.median([c for c in self.costs if c is not None])


def summarize(records: Sequence[RunRecord]) -> list[Cell]:
    keys = sorted({(r.task_id, r.adapter) for r in records})
    cells = []
    for task_id, adapter in keys:
        group = [r for r in records if r.task_id == task_id and r.adapter == adapter]
        ok = [r for r in group if r.status == "passed"]
        cells.append(
            Cell(
                task_id=task_id,
                adapter=adapter,
                attempts=len(group),
                passed=len(ok),
                skipped=sum(r.status == "skipped" for r in group),
                times=tuple(r.elapsed_s for r in ok),
                steps=tuple(r.steps for r in ok),
                costs=tuple(r.cost_usd for r in ok),
                failures=tuple(
                    r.failure_type.value for r in group if r.status == "failed" and r.failure_type
                ),
            )
        )
    return cells


def ranges_overlap(a: tuple[float, float] | None, b: tuple[float, float] | None) -> bool | None:
    if a is None or b is None:
        return None
    return not (a[1] < b[0] or b[1] < a[0])


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:.0f}%"


def _secs(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.2f}s"


def _usd(x: float | None) -> str:
    return "unknown" if x is None else f"${x:.4f}"


def markdown(records: Sequence[RunRecord], title: str = "Browser agent eval report") -> str:
    cells = summarize(records)
    adapters = sorted({c.adapter for c in cells})
    runs = sorted({r.run_id for r in records})
    lines = [f"# {title}", "", f"Runs: {', '.join(runs)}. Attempts: {len(records)}.", ""]

    lines += ["## By agent", "", "| Agent | Passed | Success | Median time (passed) | Skipped |"]
    lines += ["| --- | ---: | ---: | ---: | ---: |"]
    for a in adapters:
        mine = [c for c in cells if c.adapter == a]
        scored = sum(c.scored for c in mine)
        passed = sum(c.passed for c in mine)
        times = [t for c in mine for t in c.times]
        lines.append(
            f"| {a} | {passed}/{scored} | {_pct(passed / scored if scored else None)} | "
            f"{_secs(statistics.median(times) if times else None)} | "
            f"{sum(c.skipped for c in mine)} |"
        )

    lines += ["", "## By task", ""]
    lines += [
        "| Task | Agent | Passed | Median time | Range | Median steps | Median cost | Failures |"
    ]
    lines += ["| --- | --- | ---: | ---: | --- | ---: | ---: | --- |"]
    for c in cells:
        rng = c.time_range
        fails = ", ".join(f"{k} x{v}" for k, v in Counter(c.failures).items()) or "none"
        steps = statistics.median(c.steps) if c.steps else None
        lines.append(
            f"| {c.task_id} | {c.adapter} | {c.passed}/{c.scored} | {_secs(c.median_s)} | "
            f"{'n/a' if rng is None else f'{rng[0]:.2f}-{rng[1]:.2f}s'} | "
            f"{'n/a' if steps is None else f'{steps:g}'} | {_usd(c.median_cost)} | "
            f"{fails if c.skipped < c.attempts else 'skipped'} |"
        )
    lines += ["", _NOTES]
    return "\n".join(lines) + "\n"


def compare_markdown(records: Sequence[RunRecord], a: str, b: str) -> str:
    cells = {(c.task_id, c.adapter): c for c in summarize(records)}
    tasks = sorted({t for t, _ in cells})
    lines = [f"# {a} vs {b}", "", f"| Task | {a} median | {b} median | Real difference? |"]
    lines += ["| --- | ---: | ---: | --- |"]
    for t in tasks:
        ca, cb = cells.get((t, a)), cells.get((t, b))
        ra = ca.time_range if ca else None
        rb = cb.time_range if cb else None
        overlap = ranges_overlap(ra, rb)
        if overlap is None:
            verdict = "not enough passed runs"
        elif overlap:
            verdict = "no, ranges overlap"
        else:
            a_faster = ca is not None and cb is not None and (ca.median_s or 0) < (cb.median_s or 0)
            verdict = f"yes, {a if a_faster else b} faster"
        lines.append(
            f"| {t} | {_secs(ca.median_s if ca else None)} | "
            f"{_secs(cb.median_s if cb else None)} | {verdict} |"
        )
    lines += ["", _NOTES]
    return "\n".join(lines) + "\n"


_NOTES = (
    "Time, steps and cost count passed attempts only. Cost is API-equivalent list price from "
    "prices.yaml and shows unknown when any passed attempt lacked usage or a price. A "
    "difference is called real only when the passed-time ranges don't overlap. A few runs "
    "per task cannot establish general speed or reliability claims."
)

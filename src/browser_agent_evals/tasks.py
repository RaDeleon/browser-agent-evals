"""Load and validate task files."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import ValidationError

from browser_agent_evals.checkers import checker_types
from browser_agent_evals.fixtures.pages import PAGES
from browser_agent_evals.models import TaskSpec


class TaskFileError(ValueError):
    pass


def load_task(path: Path) -> TaskSpec:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        task = TaskSpec.model_validate(raw)
    except (yaml.YAMLError, ValidationError) as exc:
        raise TaskFileError(f"{path.name}: {exc}") from exc
    if task.id != path.stem:
        raise TaskFileError(f"{path.name}: id {task.id!r} must match the file name")
    if task.checker.type not in checker_types():
        raise TaskFileError(f"{path.name}: unknown checker type {task.checker.type!r}")
    if task.start.fixture and task.start.fixture not in PAGES:
        raise TaskFileError(f"{path.name}: unknown fixture page {task.start.fixture!r}")
    return task


def load_tasks(directory: Path, only: list[str] | None = None) -> list[TaskSpec]:
    tasks = [load_task(p) for p in sorted(directory.glob("*.yaml"))]
    if only:
        wanted = set(only)
        missing = wanted - {t.id for t in tasks}
        if missing:
            raise TaskFileError(f"No such task(s): {', '.join(sorted(missing))}")
        tasks = [t for t in tasks if t.id in wanted]
    return tasks

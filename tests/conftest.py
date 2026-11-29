from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from browser_agent_evals.fixtures import FixtureServer
from browser_agent_evals.models import TaskSpec
from browser_agent_evals.tasks import load_tasks

TASKS_DIR = Path(__file__).resolve().parents[1] / "tasks"


@pytest.fixture(scope="session")
def tasks() -> dict[str, TaskSpec]:
    return {t.id: t for t in load_tasks(TASKS_DIR)}


@pytest.fixture
def server() -> Iterator[FixtureServer]:
    with FixtureServer() as s:
        yield s

"""The one interface every agent plugs in through."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from browser_agent_evals.models import AgentOutcome, TaskSpec


class NotSupported(Exception):
    """The adapter cannot attempt this kind of task (recorded as skipped)."""


@dataclass(frozen=True)
class TaskContext:
    """What an adapter gets for one attempt."""

    task: TaskSpec
    start_url: str
    deadline_s: float
    prompt: str


@runtime_checkable
class Adapter(Protocol):
    name: str

    def run(self, ctx: TaskContext) -> AgentOutcome:
        """Attempt one task and return the agent's answer plus what the
        adapter observed. Must not raise for ordinary agent failure: put
        that in AgentOutcome.error. Raise NotSupported to skip."""
        ...


def build_prompt(task: TaskSpec, start_url: str) -> str:
    keys = ", ".join(task.answer_keys)
    where = (
        f"Your page is {start_url}. It is a local test page; use only this page."
        if task.start.fixture
        else f"Start at {start_url}. Open only tabs you need for this public task."
    )
    return (
        f"{task.goal}\n{where}\n"
        "Do not use other sites or accounts, and make no real-world writes. "
        "If you are blocked, stop and report failure honestly instead of guessing.\n"
        f"Return only a JSON object with these keys: {keys}."
    )

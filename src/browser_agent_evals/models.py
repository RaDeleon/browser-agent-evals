"""Typed models for task files, agent outcomes and run results."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Start(Strict):
    """Where a task begins: a page the harness serves itself, or a public URL."""

    fixture: str | None = None
    url: str | None = None

    @model_validator(mode="after")
    def _exactly_one(self) -> Start:
        if (self.fixture is None) == (self.url is None):
            raise ValueError("start needs exactly one of 'fixture' or 'url'")
        return self


class FixtureOptions(Strict):
    """Behaviour of a local fixture page during one attempt."""

    # Record the first commit, then answer it with an error so the agent
    # cannot tell whether it went through. Tests observe-before-retry.
    lose_first_response: bool = False


class CheckerSpec(Strict):
    type: str
    params: dict[str, Any] = Field(default_factory=dict)


class TaskSpec(Strict):
    """One task file under tasks/. Adding a task needs no code change unless
    it needs a new checker type."""

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    name: str
    group: str
    goal: str
    start: Start
    answer_keys: list[str]
    time_limit_s: int = Field(default=180, gt=0, le=3600)
    fixture_options: FixtureOptions = FixtureOptions()
    checker: CheckerSpec
    # A known-good solution used only by the reference adapter, which tests
    # the harness itself. Real agents never see it.
    reference: dict[str, Any] | None = None


class Usage(Strict):
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_creation_input_tokens: int | None = None
    cache_read_input_tokens: int | None = None


class Evidence(Strict):
    """What the agent's browser actually shows at the end, read by the
    adapter from the live page rather than taken from the agent's answer."""

    url: str | None = None
    heading: str | None = None
    text_present: list[str] = Field(default_factory=list)


class AgentOutcome(Strict):
    """What an adapter hands back after one attempt. ``answer`` is whatever
    the agent returned; anything but a JSON object counts as no answer."""

    answer: Any
    steps: int = 0
    usage: Usage | None = None
    model: str | None = None
    evidence: Evidence | None = None
    error: str | None = None
    blocked: bool = False  # the site refused or held the agent (not a wrong answer)
    tool_errors: int = 0


class FailureType(StrEnum):
    TIMEOUT = "timeout"
    WRONG_ANSWER = "wrong_answer"
    NO_ANSWER = "no_answer"
    BLOCKED_PAGE = "blocked_page"
    TOOL_ERROR = "tool_error"
    NOT_SUPPORTED = "not_supported"


class CheckResult(Strict):
    passed: bool
    reason: str
    observed: dict[str, Any] = Field(default_factory=dict)


Status = Literal["passed", "failed", "skipped"]


class RunRecord(Strict):
    """One line of results JSONL: one attempt of one task by one adapter."""

    run_id: str
    task_id: str
    group: str
    adapter: str
    repeat: int
    status: Status
    failure_type: FailureType | None
    reason: str
    elapsed_s: float
    steps: int
    tool_errors: int
    usage: Usage | None
    model: str | None
    cost_usd: float | None
    answer: Any
    fixture_state: dict[str, Any] | None
    started_at: str
    harness_version: str

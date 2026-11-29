from __future__ import annotations

import json
import re
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from browser_agent_evals.adapters import get_adapter
from browser_agent_evals.adapters.base import NotSupported, TaskContext, build_prompt
from browser_agent_evals.adapters.baseline import DEFAULT_MODEL, BaselineAdapter, tool_specs
from browser_agent_evals.fixtures import FixtureServer
from browser_agent_evals.models import TaskSpec
from browser_agent_evals.runner import RunPlan, read_records, run


class FakePage:
    """Records actions. Pages on 127.0.0.1 are fetched from the real fixture
    server; any other URL shows the text given for it."""

    def __init__(self, pages: dict[str, tuple[str, str]] | None = None) -> None:
        self.pages = pages or {}
        self._url = "about:blank"
        self.actions: list[tuple[str, ...]] = []
        self.link_target: str | None = None

    @property
    def url(self) -> str:
        return self._url

    def goto(self, url: str) -> None:
        self.actions.append(("goto", url))
        self._url = url

    def click(self, selector: str) -> None:
        self.actions.append(("click", selector))
        if selector == "#missing":
            raise TimeoutError("no element")
        if self.link_target:
            self._url = self.link_target

    def fill(self, selector: str, text: str) -> None:
        self.actions.append(("fill", selector, text))

    def click_at(self, x: float, y: float) -> None:
        self.actions.append(("click_at", str(x), str(y)))

    def _html(self) -> str:
        if self._url.startswith("http://127.0.0.1"):
            with urllib.request.urlopen(self._url, timeout=5) as r:
                return str(r.read().decode())
        return ""

    def text(self) -> str:
        if self._url in self.pages:
            return self.pages[self._url][1]
        return re.sub(r"<[^>]+>", " ", self._html())

    def heading(self) -> str | None:
        if self._url in self.pages:
            return self.pages[self._url][0]
        m = re.search(r"<h1[^>]*>(.*?)</h1>", self._html(), re.S)
        return m.group(1).strip() if m else None

    def elements(self) -> list[str]:
        return ["button#confirm Confirm"]

    def computed_style(self, selector: str, prop: str) -> str | None:
        return None if selector == "#nope" else "16px"

    def screenshot_b64(self) -> str:
        return "aW1n"


def call(name: str, args: Any, cid: str = "c1") -> dict[str, Any]:
    raw = args if isinstance(args, str) else json.dumps(args)
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": raw}}


def reply(*calls: dict[str, Any], usage: bool = True) -> dict[str, Any]:
    resp: dict[str, Any] = {"choices": [{"message": {"content": None, "tool_calls": list(calls)}}]}
    if usage:
        resp["usage"] = {"prompt_tokens": 100, "completion_tokens": 10}
    return resp


class Scripted:
    def __init__(self, *responses: dict[str, Any]) -> None:
        self.responses = list(responses)
        self.seen: list[list[dict[str, Any]]] = []

    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        self.seen.append([dict(m) for m in messages])
        return self.responses.pop(0)


def adapter_with(page: FakePage, client: Scripted, **kw: Any) -> BaselineAdapter:
    @contextmanager
    def opener() -> Iterator[FakePage]:
        yield page

    return BaselineAdapter(client=client, open_page=opener, **kw)


def ctx(task: TaskSpec, url: str) -> TaskContext:
    return TaskContext(task=task, start_url=url, deadline_s=60, prompt=build_prompt(task, url))


def test_finish_returns_answer_usage_and_evidence(tasks: dict[str, TaskSpec]) -> None:
    task = tasks["02_navigation"]
    page = FakePage(
        {
            "https://docs.typesafe.ai/models": ("Models", "Model list"),
            "https://docs.typesafe.ai/api": (
                "API reference",
                "probabilities: floats that sum to 1",
            ),
        }
    )
    client = Scripted(
        reply(call("read_page", {})),
        reply(call("navigate", {"url": "https://docs.typesafe.ai/api"})),
        reply(call("finish", {"answer": {"url": "https://docs.typesafe.ai/api"}})),
    )
    out = adapter_with(page, client).run(ctx(task, "https://docs.typesafe.ai/models"))
    assert out.answer == {"url": "https://docs.typesafe.ai/api"}
    assert out.steps == 3
    assert out.usage is not None and out.usage.input_tokens == 300
    assert out.model == DEFAULT_MODEL
    assert out.evidence is not None
    assert out.evidence.heading == "API reference"
    assert out.evidence.text_present == ["floats that sum to 1"]
    tool_msgs = [m for m in client.seen[1] if m["role"] == "tool"]
    assert "Model list" in tool_msgs[0]["content"]


def test_navigation_off_the_task_site_is_refused(tasks: dict[str, TaskSpec]) -> None:
    page = FakePage()
    client = Scripted(
        reply(call("navigate", {"url": "https://evil.example/"})),
        reply(call("give_up", {"reason": "stuck"})),
    )
    out = adapter_with(page, client).run(
        ctx(tasks["02_navigation"], "https://docs.typesafe.ai/models")
    )
    assert ("goto", "https://evil.example/") not in page.actions
    assert "only docs.typesafe.ai" in client.seen[1][-1]["content"]
    assert out.answer is None and out.error == "stuck"


def test_a_click_that_leaves_the_site_goes_back(tasks: dict[str, TaskSpec]) -> None:
    page = FakePage()
    page.link_target = "https://elsewhere.example/"
    client = Scripted(
        reply(call("click", {"selector": "a"})), reply(call("give_up", {"reason": "x"}))
    )
    adapter_with(page, client).run(ctx(tasks["02_navigation"], "https://docs.typesafe.ai/models"))
    assert page.url == "https://docs.typesafe.ai/models"
    assert "went back" in client.seen[1][-1]["content"]


def test_tool_errors_are_counted_and_fed_back(tasks: dict[str, TaskSpec]) -> None:
    page = FakePage()
    client = Scripted(
        reply(call("click", {"selector": "#missing"}, "a"), call("click", "not json", "b")),
        reply(call("computed_style", {"selector": "#nope", "property": "color"})),
        reply(call("finish", {"answer": {"ok": True}})),
    )
    out = adapter_with(page, client).run(ctx(tasks["01_styles"], "http://127.0.0.1:1/run/x"))
    assert out.tool_errors == 2
    assert "No element matches" in client.seen[2][-1]["content"]
    assert out.answer == {"ok": True}  # kept although the page could not be read
    assert out.evidence is not None and out.evidence.heading is None


def test_give_up_blocked_and_missing_usage(tasks: dict[str, TaskSpec]) -> None:
    client = Scripted(reply(call("give_up", {"reason": "captcha", "blocked": True}), usage=False))
    out = adapter_with(FakePage(), client).run(
        ctx(tasks["02_navigation"], "https://docs.typesafe.ai/models")
    )
    assert out.blocked and out.usage is None


def test_step_limit(tasks: dict[str, TaskSpec]) -> None:
    client = Scripted(*[reply(call("read_page", {})) for _ in range(3)])
    out = adapter_with(FakePage(), client, max_steps=3).run(
        ctx(tasks["02_navigation"], "https://docs.typesafe.ai/models")
    )
    assert out.error == "Step limit reached" and out.answer is None


def test_screenshot_tool_only_with_vision() -> None:
    def names(vision: bool) -> set[str]:
        return {t["function"]["name"] for t in tool_specs(vision)}

    assert "screenshot" not in names(False)
    assert "screenshot" in names(True)


def test_no_key_means_skipped(monkeypatch: pytest.MonkeyPatch, tasks: dict[str, TaskSpec]) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(NotSupported, match="OPENROUTER_API_KEY"):
        BaselineAdapter().run(ctx(tasks["03_comparison"], "http://127.0.0.1:1/"))


def test_model_comes_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BHEVAL_BASELINE_MODEL", "some/other-model")
    assert BaselineAdapter().model == "some/other-model"
    assert isinstance(get_adapter("baseline"), BaselineAdapter)


def test_checked_end_to_end_on_a_local_task(
    tasks: dict[str, TaskSpec], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Through the real runner, fixture server and checker. Only the model and
    the browser are stand-ins."""
    answer = {"chosen_plan": "Nimbus", "monthly_usd": 30, "reason": "meets every constraint"}

    class Agent(BaselineAdapter):
        def __init__(self) -> None:
            page = FakePage()
            client = Scripted(
                reply(call("read_page", {})), reply(call("finish", {"answer": answer}))
            )

            @contextmanager
            def opener() -> Iterator[FakePage]:
                yield page

            super().__init__(client=client, open_page=opener)

    path = run(RunPlan(tasks=[tasks["03_comparison"]], adapters=[Agent()], repeats=1), tmp_path)
    [rec] = read_records([path])
    assert rec.status == "passed", rec.reason
    assert rec.adapter == "baseline" and rec.steps == 2
    assert rec.cost_usd is None  # no price for the model in an empty table


def test_fixture_page_text_reaches_the_model(
    server: FixtureServer, tasks: dict[str, TaskSpec]
) -> None:
    url = server.new_attempt("plan_comparison", tasks["03_comparison"].fixture_options)
    client = Scripted(reply(call("read_page", {})), reply(call("give_up", {"reason": "done"})))
    adapter_with(FakePage(), client).run(ctx(tasks["03_comparison"], url))
    assert "Nimbus" in client.seen[1][-1]["content"]

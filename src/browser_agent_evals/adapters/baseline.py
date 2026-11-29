"""Baseline agent: a plain LLM driving a real browser through a few tools.

It exists so other agents have something fair to be compared with. The LLM
is reached through OpenRouter's OpenAI-compatible chat API; the browser is
Playwright's Chromium.

Settings come from environment variables and never live in this repo:

- ``OPENROUTER_API_KEY`` (required)
- ``BHEVAL_BASELINE_MODEL`` (default ``deepseek/deepseek-v4-flash-0731``)
- ``BHEVAL_BASELINE_MAX_STEPS`` (default 40)
- ``BHEVAL_BASELINE_VISION=1`` to offer a screenshot tool (only for models
  that accept images)
- ``BHEVAL_BASELINE_HEADED=1`` to show the browser window
- ``OPENROUTER_BASE_URL`` (default ``https://openrouter.ai/api/v1``)

Without a key or without Playwright installed, every task is skipped with
the reason, never failed or passed.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any, Protocol
from urllib.parse import urlsplit

from browser_agent_evals.adapters.base import NotSupported, TaskContext
from browser_agent_evals.models import AgentOutcome, Evidence, Usage

DEFAULT_MODEL = "deepseek/deepseek-v4-flash-0731"
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
MAX_TOOL_TEXT = 6000

SYSTEM_PROMPT = (
    "You control a web browser through tools to complete one task. Work only on "
    "the pages the task allows. Look at the page with read_page before acting. "
    "When you have the answer, call finish with a JSON object holding exactly the "
    "requested keys. If a site blocks you or the task cannot be done, call give_up "
    "with the reason. Never guess an answer you have not read from the page."
)


class Page(Protocol):
    """The browser actions the baseline agent can take. Playwright backs it in
    real runs; tests use a fake."""

    @property
    def url(self) -> str: ...

    def goto(self, url: str) -> None: ...

    def click(self, selector: str) -> None: ...

    def fill(self, selector: str, text: str) -> None: ...

    def click_at(self, x: float, y: float) -> None: ...

    def text(self) -> str: ...

    def heading(self) -> str | None: ...

    def elements(self) -> list[str]: ...

    def computed_style(self, selector: str, prop: str) -> str | None: ...

    def screenshot_b64(self) -> str: ...


class ChatClient(Protocol):
    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Return the raw chat-completions response."""
        ...


class OpenRouterClient:
    def __init__(self, api_key: str, model: str, base_url: str = DEFAULT_BASE_URL) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")

    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        body = json.dumps(
            {"model": self.model, "messages": messages, "tools": tools, "temperature": 0}
        ).encode()
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "X-Title": "browser-agent-evals",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data: dict[str, Any] = json.loads(resp.read())
        return data


def _fn(name: str, description: str, props: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": props, "required": required},
        },
    }


def tool_specs(vision: bool) -> list[dict[str, Any]]:
    s = {"type": "string"}
    n = {"type": "number"}
    tools = [
        _fn("navigate", "Open a URL on an allowed site.", {"url": s}, ["url"]),
        _fn("read_page", "Return the page URL, heading, visible text and controls.", {}, []),
        _fn("click", "Click the element matching a CSS selector.", {"selector": s}, ["selector"]),
        _fn(
            "type_text",
            "Fill a field matching a CSS selector.",
            {"selector": s, "text": s},
            ["selector", "text"],
        ),
        _fn(
            "computed_style",
            "Read one computed CSS property of an element.",
            {"selector": s, "property": s},
            ["selector", "property"],
        ),
        _fn("click_at", "Click at page coordinates in CSS pixels.", {"x": n, "y": n}, ["x", "y"]),
        _fn("finish", "Finish with the answer object.", {"answer": {"type": "object"}}, ["answer"]),
        _fn(
            "give_up",
            "Stop without an answer.",
            {"reason": s, "blocked": {"type": "boolean"}},
            ["reason"],
        ),
    ]
    if vision:
        tools.append(_fn("screenshot", "See the current page as an image.", {}, []))
    return tools


def _host(url: str) -> str:
    return (urlsplit(url).hostname or "").lower()


def _clip(text: str) -> str:
    return text if len(text) <= MAX_TOOL_TEXT else text[:MAX_TOOL_TEXT] + "\n[cut]"


def collect_evidence(page: Page, ctx: TaskContext) -> Evidence:
    """Read what the browser shows now. The texts checked for are the ones
    the task's checker wants, tested against the live page, never taken from
    the agent's answer."""
    wanted = ctx.task.checker.params.get("evidence", {}).get("text_present", [])
    try:
        body = page.text()
        heading = page.heading()
    except Exception:  # an unreadable page must not cost the agent its answer
        return Evidence(url=page.url)
    return Evidence(
        url=page.url,
        heading=heading,
        text_present=[t for t in wanted if isinstance(t, str) and t in body],
    )


class BaselineAdapter:
    name = "baseline"

    def __init__(
        self,
        client: ChatClient | None = None,
        open_page: Callable[[], Any] | None = None,
        model: str | None = None,
        max_steps: int | None = None,
        vision: bool | None = None,
    ) -> None:
        self.model = model or os.environ.get("BHEVAL_BASELINE_MODEL", DEFAULT_MODEL)
        self.max_steps = max_steps or int(os.environ.get("BHEVAL_BASELINE_MAX_STEPS", "40"))
        self.vision = (
            vision if vision is not None else os.environ.get("BHEVAL_BASELINE_VISION") == "1"
        )
        self._client = client
        self._open_page = open_page

    def _get_client(self) -> ChatClient:
        if self._client is not None:
            return self._client
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise NotSupported("baseline agent needs OPENROUTER_API_KEY set")
        base = os.environ.get("OPENROUTER_BASE_URL", DEFAULT_BASE_URL)
        return OpenRouterClient(key, self.model, base)

    def run(self, ctx: TaskContext) -> AgentOutcome:
        client = self._get_client()
        opener = self._open_page or playwright_page
        with opener() as page:
            return self._loop(ctx, client, page)

    def _loop(self, ctx: TaskContext, client: ChatClient, page: Page) -> AgentOutcome:
        deadline = time.monotonic() + ctx.deadline_s - 5
        allowed = _host(ctx.start_url)
        tools = tool_specs(self.vision)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": ctx.prompt},
        ]
        usage = {"in": 0, "out": 0, "known": True}
        steps = tool_errors = 0
        page.goto(ctx.start_url)

        def outcome(
            answer: Any = None, error: str | None = None, blocked: bool = False
        ) -> AgentOutcome:
            known = usage["known"]
            return AgentOutcome(
                answer=answer,
                steps=steps,
                usage=Usage(input_tokens=int(usage["in"]), output_tokens=int(usage["out"]))
                if known
                else None,
                model=self.model,
                evidence=collect_evidence(page, ctx),
                error=error,
                blocked=blocked,
                tool_errors=tool_errors,
            )

        while steps < self.max_steps:
            if time.monotonic() > deadline:
                return outcome(error="Agent ran out of time")
            try:
                resp = client.complete(messages, tools)
            except (urllib.error.URLError, TimeoutError, ValueError) as exc:
                return outcome(error=f"Model request failed: {type(exc).__name__}")
            u = resp.get("usage")
            if isinstance(u, Mapping):
                usage["in"] = int(usage["in"]) + int(u.get("prompt_tokens") or 0)
                usage["out"] = int(usage["out"]) + int(u.get("completion_tokens") or 0)
            else:
                usage["known"] = False
            choices = resp.get("choices") or []
            if not choices:
                return outcome(error="Model returned no choices")
            msg = choices[0].get("message") or {}
            calls = msg.get("tool_calls") or []
            messages.append(
                {"role": "assistant", "content": msg.get("content"), "tool_calls": calls}
                if calls
                else {"role": "assistant", "content": msg.get("content") or ""}
            )
            if not calls:
                messages.append(
                    {"role": "user", "content": "Use a tool. Call finish when you have the answer."}
                )
                steps += 1
                continue
            for call in calls:
                steps += 1
                fn = call.get("function") or {}
                name = fn.get("name", "")
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                    if not isinstance(args, dict):
                        raise ValueError("arguments must be an object")
                except ValueError:
                    tool_errors += 1
                    self._reply(messages, call, "Error: arguments were not a JSON object")
                    continue
                if name == "finish":
                    return outcome(answer=args.get("answer"))
                if name == "give_up":
                    return outcome(
                        error=str(args.get("reason") or "Agent gave up"),
                        blocked=bool(args.get("blocked")),
                    )
                try:
                    result = self._act(page, name, args, allowed)
                except Exception as exc:  # a failed browser action is fed back, not fatal
                    tool_errors += 1
                    result = f"Error: {type(exc).__name__}: {str(exc)[:300]}"
                if isinstance(result, list):
                    self._reply(messages, call, "Screenshot attached below.")
                    messages.append({"role": "user", "content": result})
                else:
                    self._reply(messages, call, _clip(result))
        return outcome(error="Step limit reached")

    @staticmethod
    def _reply(messages: list[dict[str, Any]], call: Mapping[str, Any], content: str) -> None:
        messages.append({"role": "tool", "tool_call_id": call.get("id", ""), "content": content})

    def _act(self, page: Page, name: str, args: Mapping[str, Any], allowed: str) -> str | list[Any]:
        before = page.url
        if name == "navigate":
            url = str(args["url"])
            if _host(url) != allowed:
                return f"Error: only {allowed} is allowed for this task"
            page.goto(url)
        elif name == "read_page":
            controls = "\n".join(page.elements()[:80])
            return (
                f"URL: {page.url}\nHeading: {page.heading()}\n"
                f"Text:\n{page.text()}\nControls:\n{controls}"
            )
        elif name == "click":
            page.click(str(args["selector"]))
        elif name == "type_text":
            page.fill(str(args["selector"]), str(args["text"]))
        elif name == "computed_style":
            value = page.computed_style(str(args["selector"]), str(args["property"]))
            return "No element matches that selector" if value is None else value
        elif name == "click_at":
            page.click_at(float(args["x"]), float(args["y"]))
        elif name == "screenshot" and self.vision:
            data = page.screenshot_b64()
            return [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}}]
        else:
            return f"Error: unknown tool {name}"
        if _host(page.url) != allowed:
            page.goto(before)
            return f"That left {allowed}, so the page went back. Stay on {allowed}."
        return f"Done. Page is now {page.url}"


class PlaywrightPage:
    """Adapts a Playwright sync page to :class:`Page`."""

    def __init__(self, page: Any) -> None:
        self._p = page

    @property
    def url(self) -> str:
        return str(self._p.url)

    def goto(self, url: str) -> None:
        self._p.goto(url, wait_until="domcontentloaded", timeout=30_000)

    def click(self, selector: str) -> None:
        self._p.click(selector, timeout=10_000)
        self._p.wait_for_load_state("domcontentloaded")

    def fill(self, selector: str, text: str) -> None:
        self._p.fill(selector, text, timeout=10_000)

    def click_at(self, x: float, y: float) -> None:
        self._p.mouse.click(x, y)
        self._p.wait_for_timeout(300)

    def text(self) -> str:
        return str(self._p.inner_text("body", timeout=10_000))

    def heading(self) -> str | None:
        h = self._p.query_selector("h1")
        return str(h.inner_text()).strip() if h else None

    def elements(self) -> list[str]:
        found = self._p.eval_on_selector_all(
            "a,button,input,select,textarea,[role=button]",
            "els => els.map(e => `${e.tagName.toLowerCase()}#${e.id||''} "
            "${(e.innerText||e.value||e.getAttribute('href')||'').trim().slice(0,80)}`)",
        )
        return [str(x) for x in found]

    def computed_style(self, selector: str, prop: str) -> str | None:
        el = self._p.query_selector(selector)
        if el is None:
            return None
        return str(el.evaluate("(e, p) => getComputedStyle(e).getPropertyValue(p)", prop))

    def screenshot_b64(self) -> str:
        import base64

        return base64.b64encode(self._p.screenshot()).decode()


@contextmanager
def playwright_page() -> Iterator[PlaywrightPage]:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise NotSupported(
            "baseline agent needs Playwright: uv sync --extra baseline, "
            "then uv run playwright install chromium"
        ) from exc
    headed = os.environ.get("BHEVAL_BASELINE_HEADED") == "1"
    with sync_playwright() as pw:
        try:
            browser = pw.chromium.launch(headless=not headed)
        except Exception as exc:  # usually the browser was never downloaded
            raise NotSupported(
                "baseline agent could not start Chromium; run: uv run playwright install chromium"
            ) from exc
        try:
            context = browser.new_context(viewport={"width": 1280, "height": 900})
            yield PlaywrightPage(context.new_page())
        finally:
            browser.close()

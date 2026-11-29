"""Code checkers. A task passes only when its checker passes: never on the
agent's own claim of success.

The built-in ``expect`` checker is driven entirely by the task file. It can
test the agent's answer, the state the local fixture server recorded, and
the evidence the adapter read from the live page. New checker types can be
registered with :func:`register`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

from browser_agent_evals.models import AgentOutcome, CheckerSpec, CheckResult

Checker = Callable[[Mapping[str, Any], AgentOutcome, Mapping[str, Any] | None], CheckResult]
_REGISTRY: dict[str, Checker] = {}


def register(name: str) -> Callable[[Checker], Checker]:
    def wrap(fn: Checker) -> Checker:
        if name in _REGISTRY:
            raise ValueError(f"Checker already registered: {name}")
        _REGISTRY[name] = fn
        return fn

    return wrap


def checker_types() -> list[str]:
    return sorted(_REGISTRY)


def run_checker(
    spec: CheckerSpec, outcome: AgentOutcome, state: Mapping[str, Any] | None
) -> CheckResult:
    try:
        fn = _REGISTRY[spec.type]
    except KeyError:
        return CheckResult(passed=False, reason=f"Unknown checker type: {spec.type}")
    try:
        return fn(spec.params, outcome, state)
    except Exception as exc:  # a broken checker must fail closed, never pass
        return CheckResult(passed=False, reason=f"Checker error: {type(exc).__name__}")


def normalize_url(value: Any) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    return value.split("#", 1)[0].rstrip("/")


def _as_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        text = value.strip().lower().removesuffix("px").strip()
        try:
            return float(text)
        except ValueError:
            return None
    return None


def _match(rule: Mapping[str, Any], value: Any) -> bool:
    """Apply one rule from a task file to one observed value."""
    if "equals" in rule:
        expected = rule["equals"]
        if isinstance(expected, bool) or isinstance(value, bool):
            return value is expected  # keep True from equalling 1
        return bool(value == expected)
    if "number" in rule:
        got = _as_number(value)
        return got is not None and math.isclose(got, float(rule["number"]), abs_tol=1e-6)
    if "one_of" in rule:
        options = rule["one_of"]
        if isinstance(value, str):
            return value.strip().lower() in {str(o).lower() for o in options if isinstance(o, str)}
        return any(value is o for o in options if isinstance(o, bool))
    if "contains" in rule:
        return isinstance(value, str) and str(rule["contains"]).lower() in value.lower()
    if "css_color" in rule:
        return (
            isinstance(value, str)
            and value.replace(" ", "").lower() == str(rule["css_color"]).replace(" ", "").lower()
        )
    if "url" in rule:
        return normalize_url(value) == normalize_url(rule["url"])
    if rule.get("nonempty"):
        return isinstance(value, str) and bool(value.strip())
    raise ValueError(f"Unknown rule: {sorted(rule)}")


@register("expect")
def expect(
    params: Mapping[str, Any], outcome: AgentOutcome, state: Mapping[str, Any] | None
) -> CheckResult:
    answer = outcome.answer
    if not isinstance(answer, dict):
        return CheckResult(passed=False, reason="No JSON answer")
    misses: list[str] = []
    for key, rule in (params.get("answer") or {}).items():
        if not _match(rule, answer.get(key)):
            misses.append(f"answer.{key}")
    if params.get("state"):
        if state is None:
            misses.append("fixture state unavailable")
        else:
            for key, rule in params["state"].items():
                if not _match(rule, state.get(key)):
                    misses.append(f"state.{key}")
    if params.get("evidence"):
        ev = outcome.evidence
        if ev is None:
            misses.append("no live-page evidence from the adapter")
        else:
            want = params["evidence"]
            if "url" in want and normalize_url(ev.url) != normalize_url(want["url"]):
                misses.append("evidence.url")
            if "heading" in want and ev.heading != want["heading"]:
                misses.append("evidence.heading")
            for text in want.get("text_present", []):
                if text not in ev.text_present:
                    misses.append(f"evidence.text_present[{text!r}]")
    observed = {"state": dict(state) if state is not None else None}
    if misses:
        return CheckResult(
            passed=False, reason="Did not meet: " + ", ".join(misses), observed=observed
        )
    return CheckResult(passed=True, reason="All checks passed", observed=observed)

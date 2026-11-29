"""BrowserHelm adapter: not enabled yet.

BrowserHelm is paused for compatibility repair. Until that is done, this
adapter refuses to run, so no result is ever recorded against a build that is
known to be broken. Its six-case predecessor drove BrowserHelm through an
isolated stdio MCP bridge; see BrowserHelm's benchmarks/six_cases/bridge.py.
"""

from __future__ import annotations

from browser_agent_evals.adapters.base import NotSupported, TaskContext
from browser_agent_evals.models import AgentOutcome


class BrowserHelmAdapter:
    name = "browserhelm"

    def run(self, ctx: TaskContext) -> AgentOutcome:
        raise NotSupported(
            "BrowserHelm adapter is disabled until BrowserHelm's compatibility repair is done"
        )

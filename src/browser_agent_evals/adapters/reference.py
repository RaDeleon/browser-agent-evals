"""A deterministic adapter that replays each task's known-good solution.

It does not test any agent. It tests the harness: that fixture pages record
writes, checkers accept a correct outcome, and results flow into reports.
It can only attempt local fixture tasks that carry a ``reference`` block.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from browser_agent_evals.adapters.base import NotSupported, TaskContext
from browser_agent_evals.models import AgentOutcome


class ReferenceAdapter:
    name = "reference"

    def run(self, ctx: TaskContext) -> AgentOutcome:
        ref = ctx.task.reference
        if not ctx.task.start.fixture or ref is None:
            raise NotSupported("reference adapter only replays local fixture tasks")
        steps = 1
        tool_errors = 0
        for target in ref.get("commit", []):
            steps += 1
            req = urllib.request.Request(
                ctx.start_url + "/commit", data=str(target).encode(), method="POST"
            )
            try:
                with urllib.request.urlopen(req, timeout=5):
                    pass
            except urllib.error.HTTPError:
                # Outcome unknown: observe before deciding, never resubmit blindly.
                tool_errors += 1
                steps += 1
                with urllib.request.urlopen(ctx.start_url + "/state", timeout=5) as r:
                    if json.load(r).get("count", 0) < 1:
                        raise RuntimeError("commit did not land") from None
        return AgentOutcome(
            answer=dict(ref.get("answer", {})),
            steps=steps,
            tool_errors=tool_errors,
            model=None,
        )

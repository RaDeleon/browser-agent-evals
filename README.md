# browser-agent-evals

Replay a fixed set of browser tasks, check every result in code, and report
success, time and cost for any browser agent.

It answers one question: given the same browser tasks, does an agent finish
them correctly, and what does that cost in time and tokens? Agents plug in
through one small adapter, so a plain baseline agent, BrowserHelm, or someone
else's tool all run the same way.

> Status: early. The runner, task format, the six original tasks, local test
> pages, checkers, JSONL results, reports and a baseline LLM agent are in and
> tested. The baseline agent has not yet been run against a live model. The
> BrowserHelm adapter is next; see [Roadmap](#roadmap).

## Quick start

Needs Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run bheval list
uv run bheval run --agent reference --repeats 3
uv run bheval report results/<run-id>/results.jsonl
```

The `reference` agent replays known-good solutions for the local tasks. It
measures nothing about any real agent; it proves the harness works end to end
on your machine.

## How scoring works

- **A task passes only when its checker passes.** Never on the agent's own
  claim. Tasks that change something are checked against what the local test
  server actually recorded, and public-page tasks need evidence read from the
  live page, not just a correct-looking answer.
- **Time, steps and cost count only passed attempts**, so a fast wrong answer
  never looks good.
- **Each task runs several times per agent** (3 by default), with agent order
  rotated between repeats. Reports show the median and the range, and call a
  difference real only when the ranges don't overlap.
- **Unknown stays unknown.** Cost is tokens times a price table you edit
  (`prices.yaml`). It ships empty, and a model without a price is reported as
  unknown, never as zero.
- **Failures are typed:** `timeout`, `wrong_answer`, `no_answer`,
  `blocked_page`, `tool_error`. Tasks an agent can't attempt are `skipped` and
  listed separately.

## Tasks

| Task | What it tests | How success is checked |
| --- | --- | --- |
| `01_styles` | Read computed styles and handle a missing element safely | Exact values from the local page |
| `02_navigation` | Multi-step navigation on a public docs site | Answer plus live-page URL, heading and text |
| `03_comparison` | Pick the one plan in 120 rows that meets every constraint | Correct plan and price |
| `04_vision` | Click a target drawn on a canvas, exactly once | Server records one click on the right target |
| `05_recovery` | Submit once when the response is lost after dispatch | Server records exactly one submission |
| `06_learning` | Repeat a public route in fresh sessions | Same as `02_navigation` |

Tasks that change anything run only against small pages the harness serves on
`127.0.0.1`, so no test ever submits anything to a real site.

### Adding a task

Add a YAML file to `tasks/`; the file name must match its `id`. No code change
is needed unless it needs a new checker type.

```yaml
id: 07_price_table
name: Read a price table
group: read-extract
goal: Return the monthly price of the Pro plan.
start:
  fixture: plan_comparison   # or: url: https://example.org/pricing
answer_keys: [plan, monthly_usd]
time_limit_s: 120
checker:
  type: expect
  params:
    answer:
      plan: {equals: Pro}
      monthly_usd: {number: 30}
```

Answer rules: `equals`, `number`, `one_of`, `contains`, `css_color`, `url`,
`nonempty`. A checker can also test `state` (what the local server recorded)
and `evidence` (the URL, heading and text the adapter read from the live
page). A broken or unknown rule fails the task; it never passes it.

## The baseline agent

`baseline` is a plain LLM driving Chromium through a few tools (read the page,
navigate, click, type, read a computed style, click at a point, finish). It
gives every other agent something fair to be compared with. It reaches the
model through [OpenRouter](https://openrouter.ai/) and stays on the task's own
site: navigation anywhere else is refused, and a click that leaves the site is
undone.

```sh
uv sync --extra baseline
uv run playwright install chromium
export OPENROUTER_API_KEY=...   # never commit this
uv run bheval run --agent baseline --agent reference
```

| Variable | Default | What it does |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | none | Required. Without it every task is skipped. |
| `BHEVAL_BASELINE_MODEL` | `deepseek/deepseek-v4-flash-0731` | Any OpenRouter model that supports tool calls |
| `BHEVAL_BASELINE_MAX_STEPS` | `40` | Tool calls before the attempt stops |
| `BHEVAL_BASELINE_VISION` | off | `1` adds a screenshot tool, for models that accept images |
| `BHEVAL_BASELINE_HEADED` | off | `1` shows the browser window |

Token counts come from OpenRouter's responses. Add the model's prices to
`prices.yaml` to see cost. `04_vision` needs a model that accepts images and
`BHEVAL_BASELINE_VISION=1`; without it, expect that task to fail.

## Adding an agent

Implement one method and point the CLI at it:

```python
from browser_agent_evals.adapters.base import TaskContext
from browser_agent_evals.models import AgentOutcome, Evidence, Usage


class MyAgent:
    name = "my-agent"

    def run(self, ctx: TaskContext) -> AgentOutcome:
        # ctx.prompt has the goal, the start URL and the answer keys.
        # Drive your agent, then read the final page yourself for evidence.
        return AgentOutcome(
            answer={...},
            steps=12,
            usage=Usage(input_tokens=..., output_tokens=...),
            model="your-model-id",
            evidence=Evidence(url=..., heading=..., text_present=[...]),
        )
```

```sh
uv run bheval run --agent my_package.my_module:MyAgent --agent reference
```

Ordinary failures go in `AgentOutcome.error` (or `blocked=True` when a site
turned the agent away). Raise `NotSupported` to skip a task. Keys and model
choice come from environment variables and never live in this repo.

## Commands

| Command | What it does |
| --- | --- |
| `bheval list` | List task files and where each starts |
| `bheval run --agent A [--agent B] [--task ID] [--repeats N]` | Run and write `results/<run-id>/results.jsonl` |
| `bheval report RESULTS... [-o report.md]` | Markdown report by agent and by task |
| `bheval compare RESULTS... --a A --b B` | Task-by-task comparison of two agents |

## Development

```sh
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy
```

## Roadmap

- First live baseline runs on `deepseek/deepseek-v4-flash-0731`, with results
  published here.
- BrowserHelm adapter: present but switched off until BrowserHelm's
  compatibility repair is done.
- Grow from 6 to 20 tasks: read and extract, multi-step navigation, local
  forms, and failure cases (timeouts, changed layouts).
- SQLite for cross-run queries and a static HTML report.

## Limits

A few runs per task cannot establish general speed or reliability claims. The
public-page tasks depend on a third-party docs site staying up and unchanged.
Fixture pages are synthetic. Elapsed time runs from the adapter's start to its
final answer and includes the agent's own startup.

## Origin

The six original tasks, test pages and checks come from the six-case
benchmark in [BrowserHelm](https://github.com/RaDeleon/BrowserHelm), which
recorded its pilot results there. This repo turns that benchmark into a
general tool anyone can rerun.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

"""bheval: run, compare and report browser agent evals."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from browser_agent_evals.adapters import get_adapter
from browser_agent_evals.models import RunRecord
from browser_agent_evals.pricing import load_prices
from browser_agent_evals.report import compare_markdown, markdown
from browser_agent_evals.runner import RunPlan, read_records, run
from browser_agent_evals.tasks import load_tasks

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)

TasksDir = Annotated[Path, typer.Option("--tasks-dir", help="Folder of task YAML files.")]


@app.command("list")
def list_tasks(tasks_dir: TasksDir = Path("tasks")) -> None:
    """List the task files and what each one starts from."""
    for t in load_tasks(tasks_dir):
        where = f"fixture:{t.start.fixture}" if t.start.fixture else t.start.url
        typer.echo(f"{t.id:<16} {t.group:<14} {where}")


@app.command("run")
def run_cmd(
    agent: Annotated[
        list[str], typer.Option("--agent", "-a", help="Adapter name or module:Class.")
    ],
    tasks_dir: TasksDir = Path("tasks"),
    task: Annotated[
        list[str] | None, typer.Option("--task", "-t", help="Only these task ids.")
    ] = None,
    repeats: Annotated[int, typer.Option(min=1, max=20)] = 3,
    out: Annotated[Path, typer.Option(help="Results folder.")] = Path("results"),
    prices: Annotated[Path, typer.Option(help="Price table.")] = Path("prices.yaml"),
) -> None:
    """Run tasks against one or more agents and write results JSONL."""
    plan = RunPlan(
        tasks=load_tasks(tasks_dir, task),
        adapters=[get_adapter(a) for a in agent],
        repeats=repeats,
    )

    def show(r: RunRecord) -> None:
        typer.echo(
            f"{r.status:<7} {r.task_id:<16} {r.adapter:<12} #{r.repeat} "
            f"{r.elapsed_s:>7.2f}s  {r.reason}"
        )

    path = run(plan, out, load_prices(prices), on_record=show)
    typer.echo(f"Results: {path}")


@app.command("report")
def report_cmd(
    results: Annotated[list[Path], typer.Argument(help="results.jsonl files.")],
    output: Annotated[Path | None, typer.Option("--output", "-o")] = None,
) -> None:
    """Write a Markdown report for one or more runs."""
    text = markdown(read_records(results))
    if output:
        output.write_text(text, encoding="utf-8")
        typer.echo(f"Report: {output}")
    else:
        typer.echo(text)


@app.command("compare")
def compare_cmd(
    results: Annotated[list[Path], typer.Argument(help="results.jsonl files.")],
    a: Annotated[str, typer.Option("--a", help="First agent name.")],
    b: Annotated[str, typer.Option("--b", help="Second agent name.")],
    output: Annotated[Path | None, typer.Option("--output", "-o")] = None,
) -> None:
    """Compare two agents task by task."""
    text = compare_markdown(read_records(results), a, b)
    if output:
        output.write_text(text, encoding="utf-8")
        typer.echo(f"Report: {output}")
    else:
        typer.echo(text)


if __name__ == "__main__":
    app()

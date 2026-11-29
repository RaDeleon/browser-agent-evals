from __future__ import annotations

from pathlib import Path

import pytest

from browser_agent_evals.models import TaskSpec
from browser_agent_evals.tasks import TaskFileError, load_task, load_tasks
from tests.conftest import TASKS_DIR


def test_six_original_tasks_load(tasks: dict[str, TaskSpec]) -> None:
    assert sorted(tasks) == [
        "01_styles",
        "02_navigation",
        "03_comparison",
        "04_vision",
        "05_recovery",
        "06_learning",
    ]
    assert {t.group for t in tasks.values()} == {"original-six"}


def test_form_writes_only_go_to_local_fixtures(tasks: dict[str, TaskSpec]) -> None:
    for t in tasks.values():
        if t.checker.params.get("state"):
            assert t.start.fixture, f"{t.id} checks write state but does not start on a fixture"


def test_only_filter_and_unknown_ids() -> None:
    assert [t.id for t in load_tasks(TASKS_DIR, ["03_comparison"])] == ["03_comparison"]
    with pytest.raises(TaskFileError):
        load_tasks(TASKS_DIR, ["99_missing"])


@pytest.mark.parametrize(
    "body, message",
    [
        ("id: x\n", "Field required"),
        (
            "id: other\nname: n\ngroup: g\ngoal: g\nstart: {fixture: typography}\n"
            "answer_keys: [a]\nchecker: {type: expect}\n",
            "must match the file name",
        ),
        (
            "id: bad\nname: n\ngroup: g\ngoal: g\nstart: {fixture: typography, url: http://x}\n"
            "answer_keys: [a]\nchecker: {type: expect}\n",
            "exactly one",
        ),
        (
            "id: bad\nname: n\ngroup: g\ngoal: g\nstart: {fixture: nowhere}\n"
            "answer_keys: [a]\nchecker: {type: expect}\n",
            "unknown fixture page",
        ),
        (
            "id: bad\nname: n\ngroup: g\ngoal: g\nstart: {fixture: typography}\n"
            "answer_keys: [a]\nchecker: {type: vibes}\n",
            "unknown checker type",
        ),
        (
            "id: bad\nname: n\ngroup: g\ngoal: g\nstart: {fixture: typography}\n"
            "answer_keys: [a]\nchecker: {type: expect}\nsurprise: 1\n",
            "Extra inputs",
        ),
    ],
)
def test_bad_task_files_are_rejected(tmp_path: Path, body: str, message: str) -> None:
    name = {"x": "x.yaml", "other": "mismatch.yaml"}.get(body.split()[1], "bad.yaml")
    path = tmp_path / name
    path.write_text(body)
    with pytest.raises(TaskFileError, match=message):
        load_task(path)

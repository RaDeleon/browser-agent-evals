from __future__ import annotations

import json
import urllib.error
import urllib.request

import pytest

from browser_agent_evals.fixtures import FixtureServer
from browser_agent_evals.fixtures.pages import PAGES, plan_rows
from browser_agent_evals.models import FixtureOptions


def post(url: str, body: str) -> int:
    req = urllib.request.Request(url + "/commit", data=body.encode(), method="POST")
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return int(r.status)
    except urllib.error.HTTPError as e:
        return int(e.code)


def test_binds_to_localhost_only(server: FixtureServer) -> None:
    assert server.base_url.startswith("http://127.0.0.1:")


@pytest.mark.parametrize("page", sorted(PAGES))
def test_every_page_serves_html(server: FixtureServer, page: str) -> None:
    url = server.new_attempt(page)
    with urllib.request.urlopen(url, timeout=5) as r:
        assert r.headers["Content-Type"].startswith("text/html")
        assert b"<!doctype html>" in r.read()


def test_commits_are_recorded_per_attempt(server: FixtureServer) -> None:
    a = server.new_attempt("canvas_target")
    b = server.new_attempt("canvas_target")
    assert post(a, "blue_circle") == 200
    assert post(a, "wrong_target") == 200
    assert server.state(a)["count"] == 2 and server.state(a)["target"] == "wrong_target"
    assert server.state(b)["count"] == 0
    with urllib.request.urlopen(a + "/state", timeout=5) as r:
        assert json.load(r)["targets"] == ["blue_circle", "wrong_target"]


def test_lost_first_response_still_records_the_write(server: FixtureServer) -> None:
    url = server.new_attempt("disposable_request", FixtureOptions(lose_first_response=True))
    assert post(url, "confirm") == 502
    assert server.state(url) == {
        "count": 1,
        "target": "confirm",
        "targets": ["confirm"],
        "lost_responses": 1,
    }
    assert post(url, "confirm") == 200  # only the first response is lost


def test_unknown_attempts_and_pages(server: FixtureServer) -> None:
    with pytest.raises(urllib.error.HTTPError):
        urllib.request.urlopen(server.base_url + "/run/nope", timeout=5)
    with pytest.raises(KeyError):
        server.new_attempt("nope")


def test_plan_table_has_exactly_one_eligible_answer() -> None:
    eligible = [r for r in plan_rows() if r[2] == "EU" and r[3] == 0 and r[4] <= 100 and r[1] <= 35]
    assert eligible == [("Nimbus", 30, "EU", 0, 80)]

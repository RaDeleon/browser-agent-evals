"""A small local HTTP server that serves fixture pages and records what
agents actually did on them, so checkers judge the real outcome rather than
the agent's own claim."""

from __future__ import annotations

import json
import threading
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import TracebackType
from typing import Any

from browser_agent_evals.fixtures.pages import PAGES
from browser_agent_evals.models import FixtureOptions

MAX_BODY = 4096


@dataclass
class Attempt:
    page: str
    options: FixtureOptions
    count: int = 0
    targets: list[str] = field(default_factory=list)
    lost_responses: int = 0

    def snapshot(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "target": self.targets[-1] if self.targets else None,
            "targets": list(self.targets),
            "lost_responses": self.lost_responses,
        }


class FixtureServer:
    """Serves /run/<attempt>/ (page), /run/<attempt>/state (JSON) and
    accepts POST /run/<attempt>/commit. Binds to 127.0.0.1 only."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0) -> None:
        self._attempts: dict[str, Attempt] = {}
        self._lock = threading.Lock()
        self._httpd = ThreadingHTTPServer((host, port), self._handler())
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host!s}:{port}"

    def start(self) -> FixtureServer:
        self._thread.start()
        return self

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()

    def __enter__(self) -> FixtureServer:
        return self.start()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop()

    def new_attempt(self, page: str, options: FixtureOptions | None = None) -> str:
        if page not in PAGES:
            raise KeyError(f"Unknown fixture page: {page}")
        key = uuid.uuid4().hex[:12]
        with self._lock:
            self._attempts[key] = Attempt(page=page, options=options or FixtureOptions())
        return f"{self.base_url}/run/{key}"

    def state(self, url: str) -> dict[str, Any]:
        key = url.rstrip("/").split("/run/", 1)[1].split("/", 1)[0]
        with self._lock:
            return self._attempts[key].snapshot()

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _attempt(self) -> tuple[Attempt | None, str]:
                parts = self.path.split("?", 1)[0].strip("/").split("/")
                if len(parts) < 2 or parts[0] != "run":
                    return None, ""
                with server._lock:
                    found = server._attempts.get(parts[1])
                return found, "/".join(parts[2:])

            def _send(self, status: int, body: bytes, content_type: str) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                attempt, rest = self._attempt()
                if attempt is None:
                    self.send_error(404)
                elif rest == "state":
                    with server._lock:
                        data = json.dumps(attempt.snapshot()).encode()
                    self._send(200, data, "application/json")
                elif rest == "":
                    page = PAGES[attempt.page]().encode()
                    self._send(200, page, "text/html; charset=utf-8")
                else:
                    self.send_error(404)

            def do_POST(self) -> None:
                attempt, rest = self._attempt()
                if attempt is None or rest != "commit":
                    self.send_error(404)
                    return
                length = min(int(self.headers.get("Content-Length", "0") or 0), MAX_BODY)
                target = self.rfile.read(length).decode("utf-8", "replace")
                with server._lock:
                    attempt.count += 1
                    attempt.targets.append(target)
                    lose = attempt.options.lose_first_response and attempt.lost_responses == 0
                    if lose:
                        attempt.lost_responses += 1
                    data = json.dumps({"count": attempt.count}).encode()
                if lose:
                    self._send(502, b'{"error":"upstream lost"}', "application/json")
                else:
                    self._send(200, data, "application/json")

        return Handler

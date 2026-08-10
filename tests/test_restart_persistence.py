"""Issue 08 (live, opt-in): Agent Server restores a thread after a process restart.

This exercises the *actual* Agent Server persistence path (``langgraph dev`` writing
to ``.langgraph_api``), which the deterministic in-memory tests deliberately do not
claim. It is skipped unless ``LIVINIT_LIVE_TESTS=1`` because it starts the real
server and performs a live model turn (so provider credentials must be configured,
per ``docs/DEVELOPMENT.md``).

Procedure: start ``langgraph dev``, run one turn on a fresh thread, stop the process,
start it again against the same working directory (and thus the same
``.langgraph_api`` data), and confirm the same thread continues with its prior
user-visible messages intact.
"""

from __future__ import annotations

import os
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    not os.environ.get("LIVINIT_LIVE_TESTS"),
    reason="live Agent Server restart test; set LIVINIT_LIVE_TESTS=1 with provider credentials",
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PORT = int(os.environ.get("LIVINIT_LIVE_PORT", "2024"))
_URL = f"http://127.0.0.1:{_PORT}"
_GRAPH = "design_conversation"


def _empty_baseline() -> dict[str, object]:
    from tests.factories import studio_document

    return studio_document()


def _start_server() -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        ["langgraph", "dev", "--port", str(_PORT), "--no-browser"],
        cwd=_REPO_ROOT,
    )


def _wait_until_ready(client: object, timeout: float = 60.0) -> None:
    deadline = time.monotonic() + timeout
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            client.assistants.search(limit=1)  # type: ignore[attr-defined]
            return
        except Exception as exc:  # server not up yet
            last_error = exc
            time.sleep(1.0)
    raise TimeoutError(f"Agent Server did not become ready: {last_error}")


@pytest.fixture()
def sync_client() -> Iterator[object]:
    from langgraph_sdk import get_sync_client

    yield get_sync_client(url=_URL)


def test_thread_survives_agent_server_restart(sync_client: object) -> None:
    client = sync_client
    server = _start_server()
    try:
        _wait_until_ready(client)
        thread = client.threads.create()  # type: ignore[attr-defined]
        thread_id = thread["thread_id"]
        client.runs.wait(  # type: ignore[attr-defined]
            thread_id,
            _GRAPH,
            input={"message": "how big is the room?", "baseline": _empty_baseline(),
                   "baseline_revision": 1},
        )
        before = client.threads.get_state(thread_id)  # type: ignore[attr-defined]
        assert before["values"]["messages"]
    finally:
        server.terminate()
        server.wait(timeout=30)

    # Restart against the same working directory / .langgraph_api data.
    server = _start_server()
    try:
        _wait_until_ready(client)
        after = client.threads.get_state(thread_id)  # type: ignore[attr-defined]
        assert after["values"]["messages"] == before["values"]["messages"]
        client.runs.wait(  # type: ignore[attr-defined]
            thread_id,
            _GRAPH,
            input={"message": "and the door count?", "baseline": _empty_baseline(),
                   "baseline_revision": 1},
        )
        final = client.threads.get_state(thread_id)  # type: ignore[attr-defined]
        assert len(final["values"]["messages"]) > len(before["values"]["messages"])
    finally:
        server.terminate()
        server.wait(timeout=30)

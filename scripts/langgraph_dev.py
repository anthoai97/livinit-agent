#!/usr/bin/env python3
"""Run ``langgraph dev`` without watching generated persistence files."""

from __future__ import annotations

import sys
from typing import Any

from langgraph_cli.cli import cli
from uvicorn.supervisors.watchfilesreload import WatchFilesReload
from watchfiles import DefaultFilter, watch

_ORIGINAL_INIT = WatchFilesReload.__init__
_FILTER = DefaultFilter(
    ignore_dirs=[
        *DefaultFilter.ignore_dirs,
        ".langgraph_api",
        ".ipynb_checkpoints",
    ],
)


def _patched_init(
    self: WatchFilesReload, config: Any, target: Any, sockets: list[Any]
) -> None:
    _ORIGINAL_INIT(self, config, target, sockets)
    self.watcher = watch(
        *self.reload_dirs,
        watch_filter=_FILTER,
        stop_event=self.should_exit,
        yield_on_timeout=True,
        ignore_permission_denied=True,
    )


def main() -> None:
    """Start the LangGraph development server with the generated-path filter."""
    WatchFilesReload.__init__ = _patched_init  # type: ignore[method-assign]
    cli.main(args=["dev", *sys.argv[1:]], prog_name="langgraph-dev")


if __name__ == "__main__":
    main()

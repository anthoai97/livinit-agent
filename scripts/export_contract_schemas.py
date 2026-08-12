"""Export the versioned public JSON Schema consumed by the FE."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter

from livinit_agent.contracts.io import TerminalResult

_ROOT = Path(__file__).resolve().parents[1]
_RESULT_SCHEMA = _ROOT / "docs/contracts/design-run-result.v1.schema.json"


def _write_schema(path: Path, schema: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n")


def main() -> None:
    """Write the canonical `design-run-result.v1` schema fixture."""
    _write_schema(_RESULT_SCHEMA, TypeAdapter(TerminalResult).json_schema())


if __name__ == "__main__":
    main()

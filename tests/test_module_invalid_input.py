"""Seam 1: the Module rejects bad input as a typed `invalid_input` before any model runs.

Direct graph tests compile the builder with an in-memory saver (per
``docs/DEVELOPMENT.md``); they make no restart-durability claim.
"""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import InMemorySaver

from livinit_agent.graph import build_design_conversation

from .factories import studio_document

_L_SHAPE = {
    "room_area": [4.0, 3.0],
    "room_vertices": [[0, 0], [4, 0], [4, 3], [2, 3], [2, 5], [0, 5]],
    "wall_height": 2.5,
    "room_doors": [],
    "room_windows": [],
}


def _run(payload: dict[str, Any]) -> dict[str, Any]:
    module = build_design_conversation().compile(checkpointer=InMemorySaver())
    state = module.invoke(payload, config={"configurable": {"thread_id": "t-1"}})
    result: dict[str, Any] = state["result"]
    return result


def test_valid_baseline_is_provisionally_unsupported() -> None:
    result = _run({"message": "hi", "baseline": studio_document(), "baseline_revision": 0})
    # Classification + the four branches arrive in ticket 02.
    assert result["result"] == "unsupported"


def test_malformed_document_returns_invalid_input() -> None:
    result = _run({"message": "hi", "baseline": {"schema_version": "nope"}, "baseline_revision": 0})
    assert result["result"] == "invalid_input"
    assert result["code"] == "malformed_input"


def test_non_rectangular_room_returns_invalid_input() -> None:
    result = _run(
        {"message": "hi", "baseline": studio_document(geometry=_L_SHAPE), "baseline_revision": 0}
    )
    assert result["result"] == "invalid_input"
    assert result["code"] == "unsupported_room_shape"


def test_empty_message_returns_invalid_input() -> None:
    result = _run({"message": "", "baseline": studio_document(), "baseline_revision": 0})
    assert result["result"] == "invalid_input"


def test_negative_revision_returns_invalid_input() -> None:
    result = _run({"message": "hi", "baseline": studio_document(), "baseline_revision": -1})
    assert result["result"] == "invalid_input"


def test_invalid_input_carries_no_operation_batch() -> None:
    result = _run({"message": "", "baseline": studio_document(), "baseline_revision": 0})
    assert "batch" not in result

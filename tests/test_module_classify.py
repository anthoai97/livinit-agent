"""Issue 02, seam B: the Module classifies and routes deterministically."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import InMemorySaver

from livinit_agent.classify import Classification
from livinit_agent.graph import build_design_conversation

from .factories import studio_document
from .scripted_model import ScriptedStructuredModel


def _run(payload: dict[str, Any], model: ScriptedStructuredModel) -> dict[str, Any]:
    module = build_design_conversation(model=model).compile(checkpointer=InMemorySaver())
    state = module.invoke(payload, config={"configurable": {"thread_id": "t"}})
    result: dict[str, Any] = state["result"]
    return result


def test_unsupported_request_returns_unsupported_with_one_model_request() -> None:
    model = ScriptedStructuredModel([Classification(action="unsupported_or_unclear")])

    result = _run(
        {"message": "paint the walls blue", "baseline": studio_document(), "baseline_revision": 0},
        model,
    )

    assert result["result"] == "unsupported"
    assert "batch" not in result
    assert model.request_count == 1


def test_recognized_but_unimplemented_action_is_provisional() -> None:
    model = ScriptedStructuredModel([Classification(action="move_product_instances")])

    result = _run(
        {"message": "move the sofa left", "baseline": studio_document(), "baseline_revision": 0},
        model,
    )

    # Handlers for the supported actions arrive in tickets 03/04/06.
    assert result["result"] == "run_failed"
    assert result["code"] == "not_implemented"


def test_malformed_input_never_invokes_the_model() -> None:
    model = ScriptedStructuredModel([])  # any parse() call would raise

    result = _run(
        {"message": "hi", "baseline": {"schema_version": "nope"}, "baseline_revision": 0},
        model,
    )

    assert result["result"] == "invalid_input"
    assert model.request_count == 0

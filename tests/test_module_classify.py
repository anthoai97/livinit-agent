"""Issue 02, seam B: the Module classifies and routes deterministically."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import InMemorySaver

from livinit_agent.classify import Classification
from livinit_agent.graph import build_design_conversation
from livinit_agent.model import ModelError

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
    # new_design has no handler until ticket 06, so it still lands on not_implemented.
    model = ScriptedStructuredModel([Classification(action="new_design")])

    result = _run(
        {"message": "design a whole room", "baseline": studio_document(), "baseline_revision": 0},
        model,
    )

    assert result["result"] == "run_failed"
    assert result["code"] == "not_implemented"


def test_classifier_failure_returns_run_failed_without_escaping() -> None:
    # A provider/invocation/structured-output failure surfaces as ModelError at the
    # seam; the graph maps it to a stable run_failed and produces no partial result.
    model = ScriptedStructuredModel([], raises=ModelError("provider down"))

    result = _run(
        {"message": "design a whole room", "baseline": studio_document(), "baseline_revision": 0},
        model,
    )

    assert result["result"] == "run_failed"
    assert result["code"] == "classifier_failed"
    assert "batch" not in result
    assert "root_action" not in result
    assert model.request_count == 1


def test_malformed_input_never_invokes_the_model() -> None:
    model = ScriptedStructuredModel([])  # any parse() call would raise

    result = _run(
        {"message": "hi", "baseline": {"schema_version": "nope"}, "baseline_revision": 0},
        model,
    )

    assert result["result"] == "invalid_input"
    assert model.request_count == 0

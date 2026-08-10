"""Issue 02, seam B: the Module classifies and routes deterministically."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import InMemorySaver

from livinit_agent.classify import Classification
from livinit_agent.graph import build_design_conversation
from livinit_agent.model import ModelConfigError, ModelError

from .factories import studio_document
from .scripted_model import ScriptedDesigner, ScriptedStructuredModel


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


def test_classifier_model_config_failure_returns_model_unavailable() -> None:
    # A configuration / provider-initialization failure crosses the boundary as a
    # stable, safe run_failed rather than escaping the graph.
    model = ScriptedStructuredModel([], raises=ModelConfigError("unknown model profile 'nope'"))

    result = _run(
        {"message": "design a room", "baseline": studio_document(), "baseline_revision": 0},
        model,
    )

    assert result["result"] == "run_failed"
    assert result["code"] == "model_unavailable"
    assert "nope" in result["message"]  # actionable operator diagnostics


def test_designer_model_config_failure_returns_model_unavailable() -> None:
    model = ScriptedStructuredModel([Classification(action="design_question")])
    designer = ScriptedDesigner(raises=ModelConfigError("could not initialize profile 'openai'"))
    module = build_design_conversation(model=model, designer=designer).compile(
        checkpointer=InMemorySaver()
    )
    state = module.invoke(
        {"message": "how big is it?", "baseline": studio_document(), "baseline_revision": 0},
        config={"configurable": {"thread_id": "t"}},
    )
    result = state["result"]
    assert result["result"] == "run_failed"
    assert result["code"] == "model_unavailable"
    assert state.get("messages", []) == []  # no partial turn on a config failure


def test_malformed_input_never_invokes_the_model() -> None:
    model = ScriptedStructuredModel([])  # any parse() call would raise

    result = _run(
        {"message": "hi", "baseline": {"schema_version": "nope"}, "baseline_revision": 0},
        model,
    )

    assert result["result"] == "invalid_input"
    assert model.request_count == 0

"""Issue 03: the Designer answers design questions with bounded context."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import InMemorySaver

from livinit_agent.classify import Classification
from livinit_agent.contracts.studio import StudioDesignDocument
from livinit_agent.designer import DesignAnswer, DesignerError, DesignerLimitError
from livinit_agent.graph import MAX_CONTEXT_INSTANCES, build_design_conversation

from .factories import design_entity, furnished_document, studio_document
from .scripted_model import ScriptedDesigner, ScriptedStructuredModel


def _run(payload: dict[str, Any], *, designer: ScriptedDesigner) -> dict[str, Any]:
    model = ScriptedStructuredModel([Classification(action="design_question")])
    module = build_design_conversation(model=model, designer=designer).compile(
        checkpointer=InMemorySaver()
    )
    return module.invoke(payload, config={"configurable": {"thread_id": "t"}})


def test_design_question_returns_an_answer_with_evidence_and_no_batch() -> None:
    designer = ScriptedDesigner(
        answer=DesignAnswer(answer="The room is 4m by 3m.", evidence=["room dimensions"])
    )

    result = _run(
        {"message": "how big is the room?", "baseline": studio_document(), "baseline_revision": 0},
        designer=designer,
    )["result"]

    assert result["result"] == "answer"
    assert result["message"] == "The room is 4m by 3m."
    assert result["evidence"] == ["room dimensions"]
    expected_safe_design = StudioDesignDocument.model_validate(studio_document()).model_dump(
        mode="json"
    )
    assert result["safe_design"] == expected_safe_design
    assert "batch" not in result


def test_decision_response_is_cleared_at_the_terminal_boundary() -> None:
    designer = ScriptedDesigner(answer=DesignAnswer(answer="ok", evidence=[]))

    state = _run(
        {
            "message": "Keep seating capacity.",
            "baseline": studio_document(),
            "baseline_revision": 0,
            "decision_response": {
                "conflict_id": "conflict-budget-size",
                "choice_id": "keep-seating",
            },
        },
        designer=designer,
    )

    # The response is available during this invocation, then cleared so a
    # checkpointed later turn cannot silently reuse it as a current choice.
    assert state["decision_response"] is None


def test_designer_receives_a_bounded_projection_of_baseline_product_instances() -> None:
    designer = ScriptedDesigner(answer=DesignAnswer(answer="ok", evidence=[]))

    _run(
        {
            "message": "what's in the room?",
            "baseline": furnished_document(),
            "baseline_revision": 0,
        },
        designer=designer,
    )

    instances = designer.requests[0].instances
    assert len(instances) == 1
    fact = instances[0]
    assert fact.entity_id == "ent-1"
    assert fact.product == "Two-Seat Sofa"
    assert fact.category == "sofa"
    assert fact.price_amount == "499.00"
    # The Designer still gets a Room summary and never the whole Studio document.
    assert designer.requests[0].room_summary
    assert not hasattr(designer.requests[0], "baseline")


def test_instance_projection_is_count_bounded_but_room_summary_keeps_the_total() -> None:
    designer = ScriptedDesigner(answer=DesignAnswer(answer="ok", evidence=[]))
    total = MAX_CONTEXT_INSTANCES + 10
    entities = {f"e{i}": design_entity(position=(1.0, 1.0, 0.0)) for i in range(total)}

    _run(
        {
            "message": "what's here?",
            "baseline": studio_document(entities=entities),
            "baseline_revision": 0,
        },
        designer=designer,
    )

    request = designer.requests[0]
    assert len(request.instances) == MAX_CONTEXT_INSTANCES
    # The detail list is capped, but the true total is still conveyed to the model.
    assert f"{total} product instance(s)" in request.room_summary


def test_designer_receives_a_bounded_projection_of_earlier_messages() -> None:
    designer = ScriptedDesigner(answer=DesignAnswer(answer="ok", evidence=[]))
    prior = [f"message {i}" for i in range(20)]

    _run(
        {
            "message": "and now?",
            "baseline": studio_document(),
            "baseline_revision": 0,
            "messages": prior,
        },
        designer=designer,
    )

    seen = designer.requests[0].recent_messages
    assert len(seen) <= 10
    assert seen == prior[-10:]


def test_transcripts_do_not_leak_into_thread_state() -> None:
    designer = ScriptedDesigner(answer=DesignAnswer(answer="It is cosy.", evidence=["style"]))

    state = _run(
        {"message": "describe the vibe", "baseline": studio_document(), "baseline_revision": 0},
        designer=designer,
    )

    # Thread State holds only the user-visible message and answer, not a model/tool transcript.
    assert state["messages"] == ["describe the vibe", "It is cosy."]


def test_model_or_tool_limit_terminates_as_run_failed_without_answer() -> None:
    designer = ScriptedDesigner(raises=DesignerLimitError("model limit"))

    state = _run(
        {"message": "explain everything", "baseline": studio_document(), "baseline_revision": 0},
        designer=designer,
    )
    result = state["result"]

    assert result["result"] == "run_failed"
    assert result["code"] == "model_or_tool_limit"
    # No partial answer recorded to the thread.
    assert state.get("messages", []) == []


def test_non_limit_designer_failure_returns_run_failed_without_partial_turn() -> None:
    # A provider/invocation/structured-output failure surfaces as DesignerError; the
    # graph maps it to run_failed and appends no partial conversation turn.
    designer = ScriptedDesigner(raises=DesignerError("provider down"))

    state = _run(
        {"message": "what's the vibe?", "baseline": studio_document(), "baseline_revision": 0},
        designer=designer,
    )
    result = state["result"]

    assert result["result"] == "run_failed"
    assert result["code"] == "designer_failed"
    assert state.get("messages", []) == []

"""Issue 03: the Designer answers design questions with bounded context."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import InMemorySaver

from livinit_agent.classify import Classification
from livinit_agent.designer import DesignAnswer, DesignerLimitError
from livinit_agent.graph import build_design_conversation

from .factories import studio_document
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
    assert "batch" not in result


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

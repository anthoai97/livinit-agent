"""Issue 08: Conversation Thread continuity and baseline reconciliation.

Direct graph tests use an in-memory saver (per ``docs/DEVELOPMENT.md``) and make no
restart-durability claim; they prove the application-owned thread State model —
user-visible messages plus the last observed baseline revision and canonical digest —
accumulates, reconciles, and isolates correctly across turns on one checkpointer.
The actual Agent Server restart is exercised by the opt-in live test and the
documented ``langgraph dev`` procedure.
"""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver

from livinit_agent.classify import Classification
from livinit_agent.designer import DesignAnswer
from livinit_agent.graph import State, build_design_conversation

from .factories import rectangular_geometry, studio_document
from .scripted_model import ScriptedDesigner, ScriptedStructuredModel

_CONFIG: RunnableConfig = {"configurable": {"thread_id": "t"}}


def _questions_module(turns: int) -> Any:
    model = ScriptedStructuredModel([Classification(action="design_question")] * turns)
    designer = ScriptedDesigner(answer=DesignAnswer(answer="ok", evidence=[]))
    return build_design_conversation(model=model, designer=designer).compile(
        checkpointer=InMemorySaver()
    )


def test_thread_state_channels_are_minimal() -> None:
    # Only user-visible messages and the two baseline markers are application-owned
    # continuity State; no Design, Candidate, report, or batch channel is checkpointed.
    assert set(State.__annotations__) == {
        "message",
        "baseline",
        "baseline_revision",
        "max_budget_usd",
        "messages",
        "last_baseline_revision",
        "last_baseline_digest",
        "root_action",
        "result",
    }


def test_messages_and_markers_accumulate_across_turns() -> None:
    module = _questions_module(2)
    module.invoke(
        {"message": "q1", "baseline": studio_document(), "baseline_revision": 1}, config=_CONFIG
    )
    state = module.invoke(
        {"message": "q2", "baseline": studio_document(), "baseline_revision": 2}, config=_CONFIG
    )
    assert state["messages"] == ["q1", "ok", "q2", "ok"]
    assert state["last_baseline_revision"] == 2
    assert isinstance(state["last_baseline_digest"], str) and state["last_baseline_digest"]


def test_stale_revision_returns_invalid_input_and_preserves_prior_state() -> None:
    model = ScriptedStructuredModel([Classification(action="design_question")])  # only turn 1
    designer = ScriptedDesigner(answer=DesignAnswer(answer="ok", evidence=[]))
    module = build_design_conversation(model=model, designer=designer).compile(
        checkpointer=InMemorySaver()
    )
    module.invoke(
        {"message": "q1", "baseline": studio_document(), "baseline_revision": 5}, config=_CONFIG
    )
    state = module.invoke(
        {"message": "q2", "baseline": studio_document(), "baseline_revision": 3}, config=_CONFIG
    )
    assert state["result"]["result"] == "invalid_input"
    assert state["result"]["code"] == "stale_baseline"
    # Rejected input leaves prior thread State unchanged.
    assert state["messages"] == ["q1", "ok"]
    assert state["last_baseline_revision"] == 5
    assert model.request_count == 1  # no classification on the rejected turn


def test_same_revision_different_digest_is_a_conflict() -> None:
    module = _questions_module(1)
    module.invoke(
        {"message": "q1", "baseline": studio_document(), "baseline_revision": 5}, config=_CONFIG
    )
    other = studio_document(geometry=rectangular_geometry(width=5.0, depth=3.0))
    state = module.invoke(
        {"message": "q2", "baseline": other, "baseline_revision": 5}, config=_CONFIG
    )
    assert state["result"]["result"] == "invalid_input"
    assert state["result"]["code"] == "revision_conflict"
    assert state["messages"] == ["q1", "ok"]


def test_same_revision_same_digest_is_accepted() -> None:
    module = _questions_module(2)
    module.invoke(
        {"message": "q1", "baseline": studio_document(), "baseline_revision": 5}, config=_CONFIG
    )
    state = module.invoke(
        {"message": "q2", "baseline": studio_document(), "baseline_revision": 5}, config=_CONFIG
    )
    assert state["result"]["result"] == "answer"
    assert state["messages"] == ["q1", "ok", "q2", "ok"]


def test_distinct_threads_keep_state_isolated() -> None:
    module = _questions_module(2)
    state_a = module.invoke(
        {"message": "qA", "baseline": studio_document(), "baseline_revision": 1},
        config={"configurable": {"thread_id": "A"}},
    )
    state_b = module.invoke(
        {"message": "qB", "baseline": studio_document(), "baseline_revision": 1},
        config={"configurable": {"thread_id": "B"}},
    )
    assert state_a["messages"] == ["qA", "ok"]
    assert state_b["messages"] == ["qB", "ok"]  # thread B never sees thread A's turn


def test_a_stale_prior_result_does_not_short_circuit_the_next_turn() -> None:
    # Turn 1 ends unsupported; turn 2 must still classify and answer, not resume the
    # stale terminal result from turn 1.
    model = ScriptedStructuredModel(
        [Classification(action="unsupported_or_unclear"), Classification(action="design_question")]
    )
    designer = ScriptedDesigner(answer=DesignAnswer(answer="ok", evidence=[]))
    module = build_design_conversation(model=model, designer=designer).compile(
        checkpointer=InMemorySaver()
    )
    first = module.invoke(
        {"message": "paint it", "baseline": studio_document(), "baseline_revision": 1},
        config=_CONFIG,
    )
    assert first["result"]["result"] == "unsupported"
    second = module.invoke(
        {"message": "how big is it?", "baseline": studio_document(), "baseline_revision": 2},
        config=_CONFIG,
    )
    assert second["result"]["result"] == "answer"
    assert second["messages"] == ["paint it", first["result"]["message"], "how big is it?", "ok"]

"""The Design Conversation Module graph, registered in ``langgraph.json``.

Ticket 01 owns only the input gate: a malformed baseline document or an
unsupported room becomes a typed ``invalid_input`` result before any model could
run. Classification and the four Root Action branches arrive in ticket 02, so a
well-formed turn is, for now, provisionally ``unsupported``.

The exported ``graph`` is compiled without a checkpointer: Agent Server injects
persistence at runtime. Direct tests may compile ``build_design_conversation()``
with an ``InMemorySaver``.
"""

from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from livinit_agent.contracts.io import CallerInput, InvalidInput, Unsupported
from livinit_agent.domain.room import RoomRejection, normalize_room


class State(TypedDict, total=False):
    # Caller-supplied turn (baseline stays raw here so a malformed document
    # surfaces as a typed invalid_input rather than a framework validation error).
    message: str
    baseline: dict[str, Any]
    baseline_revision: int
    max_budget_usd: Any
    # Module output.
    result: dict[str, Any]


def prepare_turn(state: State) -> dict[str, Any]:
    try:
        turn = CallerInput.model_validate(
            {
                "message": state.get("message"),
                "baseline": state.get("baseline"),
                "baseline_revision": state.get("baseline_revision"),
                "max_budget_usd": state.get("max_budget_usd"),
            }
        )
    except ValidationError:
        return {
            "result": InvalidInput(
                code="malformed_input",
                message="The baseline design document or turn fields are malformed or incomplete.",
            ).model_dump(mode="json")
        }

    room = normalize_room(turn.baseline.room.geometry)
    if isinstance(room, RoomRejection):
        return {
            "result": InvalidInput(code=room.code, message=room.message).model_dump(mode="json")
        }

    return {
        "result": Unsupported(
            message="No supported action is wired yet (classification arrives in ticket 02).",
        ).model_dump(mode="json")
    }


def build_design_conversation() -> StateGraph[State, Any, Any, Any]:
    """Build the Module's graph. Compile without a checkpointer for Agent Server."""
    builder = StateGraph(State)
    builder.add_node("prepare_turn", prepare_turn)
    builder.add_edge(START, "prepare_turn")
    builder.add_edge("prepare_turn", END)
    return builder


graph = build_design_conversation().compile()

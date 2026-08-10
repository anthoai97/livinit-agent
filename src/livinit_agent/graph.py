"""The Design Conversation Module graph, registered in ``langgraph.json``.

Flow so far (new_design / move handlers arrive in tickets 04/06):

    START -> prepare_turn -> (invalid baseline) -----------------> END
                          \\-> classify -> new_design ------------> not_implemented -> END
                                        -> move_product_instances -> not_implemented -> END
                                        -> design_question --------> answer_question -> END
                                        -> unsupported_or_unclear --> unsupported -> END

``prepare_turn`` runs before any model, so a malformed document or unsupported room
returns ``invalid_input`` without a model request. Classification returns data only;
LangGraph — not the model — selects the next branch.

The exported ``graph`` is compiled without a checkpointer (Agent Server injects
persistence). Direct tests compile ``build_design_conversation()`` with an
``InMemorySaver`` and may inject a scripted model and Designer.
"""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from livinit_agent.classify import classify_request
from livinit_agent.context import room_summary
from livinit_agent.contracts.io import Answer, CallerInput, InvalidInput, RunFailed, Unsupported
from livinit_agent.contracts.studio import StudioDesignDocument
from livinit_agent.designer import (
    AnswerRequest,
    Designer,
    DesignerError,
    DesignerLimitError,
    build_designer,
)
from livinit_agent.domain.room import RoomRejection, normalize_room
from livinit_agent.model import StructuredModel, build_model

# Bound on the earlier user-visible messages projected into model-visible context.
MAX_HISTORY_MESSAGES = 10


def _append_messages(existing: list[str] | None, new: list[str]) -> list[str]:
    return (existing or []) + list(new)


class State(TypedDict, total=False):
    # Caller-supplied turn (baseline stays raw so a malformed document surfaces as a
    # typed invalid_input rather than a framework validation error).
    message: str
    baseline: dict[str, Any]
    baseline_revision: int
    max_budget_usd: Any
    # Application-owned thread State: user-visible messages (revision/digest markers
    # arrive in ticket 08). Deterministic reducer only; no model writes here.
    messages: Annotated[list[str], _append_messages]
    # Invocation-local routing + output.
    root_action: str
    result: dict[str, Any]


def build_design_conversation(
    model: StructuredModel | None = None,
    designer: Designer | None = None,
) -> StateGraph[State, Any, Any, Any]:
    """Build the Module's graph. Compile without a checkpointer for Agent Server."""
    resolved_model = model
    resolved_designer = designer

    def _model() -> StructuredModel:
        nonlocal resolved_model
        if resolved_model is None:
            resolved_model = build_model()
        return resolved_model

    def _designer() -> Designer:
        nonlocal resolved_designer
        if resolved_designer is None:
            resolved_designer = build_designer()
        return resolved_designer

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
                    message="The baseline design document or turn fields are malformed "
                    "or incomplete.",
                ).model_dump(mode="json")
            }

        room = normalize_room(turn.baseline.room.geometry)
        if isinstance(room, RoomRejection):
            return {
                "result": InvalidInput(code=room.code, message=room.message).model_dump(mode="json")
            }
        return {}

    def classify(state: State) -> dict[str, Any]:
        document = StudioDesignDocument.model_validate(state["baseline"])
        action = classify_request(_model(), state["message"], room_summary(document))
        return {"root_action": action}

    def answer_question(state: State) -> dict[str, Any]:
        document = StudioDesignDocument.model_validate(state["baseline"])
        earlier = state.get("messages", [])
        request = AnswerRequest(
            message=state["message"],
            room_summary=room_summary(document),
            recent_messages=earlier[-MAX_HISTORY_MESSAGES:],
        )
        try:
            answer = _designer().answer(request)
        except DesignerLimitError:
            return {
                "result": RunFailed(
                    code="model_or_tool_limit",
                    message="The designer exceeded its model- or tool-call budget.",
                ).model_dump(mode="json")
            }
        except DesignerError:
            return {
                "result": RunFailed(
                    code="designer_failed",
                    message="The designer could not produce an answer.",
                ).model_dump(mode="json")
            }
        return {
            "result": Answer(message=answer.answer, evidence=answer.evidence).model_dump(
                mode="json"
            ),
            "messages": [state["message"], answer.answer],
        }

    def unsupported(state: State) -> dict[str, Any]:
        return {
            "result": Unsupported(
                message="This request is outside the first slice or too unclear to act on safely.",
            ).model_dump(mode="json")
        }

    def not_implemented(state: State) -> dict[str, Any]:
        action = state.get("root_action", "unknown")
        return {
            "result": RunFailed(
                code="not_implemented",
                message=f"The '{action}' action is recognized but its handler is not "
                "implemented yet.",
            ).model_dump(mode="json")
        }

    def after_prepare(state: State) -> str:
        return "end" if state.get("result") else "classify"

    def route_action(state: State) -> str:
        return state["root_action"]

    builder: StateGraph[State, Any, Any, Any] = StateGraph(State)
    builder.add_node("prepare_turn", prepare_turn)
    builder.add_node("classify", classify)
    builder.add_node("answer_question", answer_question)
    builder.add_node("unsupported", unsupported)
    builder.add_node("not_implemented", not_implemented)

    builder.add_edge(START, "prepare_turn")
    builder.add_conditional_edges(
        "prepare_turn", after_prepare, {"end": END, "classify": "classify"}
    )
    builder.add_conditional_edges(
        "classify",
        route_action,
        {
            "new_design": "not_implemented",
            "move_product_instances": "not_implemented",
            "design_question": "answer_question",
            "unsupported_or_unclear": "unsupported",
        },
    )
    builder.add_edge("answer_question", END)
    builder.add_edge("unsupported", END)
    builder.add_edge("not_implemented", END)
    return builder


graph = build_design_conversation().compile()

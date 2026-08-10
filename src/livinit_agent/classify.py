"""The constrained Root Action classifier.

A single small model call that maps a user request to exactly one of the four
supported Root Actions. It performs no Product selection, placement, Validation, or
Studio Operation construction — its schema can only return an action.
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from livinit_agent.contracts.io import RootAction
from livinit_agent.model import StructuredModel

_SYSTEM_PROMPT = (
    "You route one interior-design request into exactly one action:\n"
    "- new_design: create a room design from scratch in an empty room.\n"
    "- move_product_instances: reposition furniture that already exists in the room.\n"
    "- design_question: answer a question about the current design without changing it.\n"
    "- unsupported_or_unclear: anything else, or a request too ambiguous to route safely "
    "(adding/removing/replacing products, changing materials or the room, budget changes, "
    "or unclear intent).\n"
    "Only choose the action. Do not design, select or place products, validate, or "
    "produce operations."
)


class Classification(BaseModel):
    """The single supported Root Action a user request maps to."""

    action: RootAction = Field(description="Exactly one supported Root Action for this request.")


def classify_request(model: StructuredModel, message: str, room_summary: str) -> RootAction:
    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=f"Current room: {room_summary}\n\nUser request: {message}"),
    ]
    return model.parse(messages, Classification).action

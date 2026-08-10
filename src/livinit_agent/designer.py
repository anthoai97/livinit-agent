"""The single Designer role.

The Designer is one LangChain ``create_agent`` with one configured model, bounded
context, Product tools (added in later tickets), task-specific structured output,
and model/tool-call limit middleware. It is the second seam with two real
implementations: a live agent at runtime, a scripted Designer in tests.

Ticket 03 wires only the ``answer`` task (design questions, no tools). A model- or
tool-call limit breach surfaces as ``DesignerLimitError``; the graph maps any
``DesignerError`` to a safe ``run_failed`` with no partial answer.
"""

from __future__ import annotations

from typing import Any, Protocol

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, ToolCallLimitMiddleware
from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain.agents.middleware.tool_call_limit import ToolCallLimitExceededError
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

MODEL_RUN_LIMIT = 3
TOOL_RUN_LIMIT = 6


class DesignerError(Exception):
    """The Designer could not produce a usable structured result."""


class DesignerLimitError(DesignerError):
    """The Designer exceeded its model- or tool-call budget."""


class DesignAnswer(BaseModel):
    """The Designer's answer to a design question and the evidence it relied on."""

    answer: str = Field(description="A grounded answer about the current Baseline Design.")
    evidence: list[str] = Field(
        default_factory=list,
        description="References to the specific baseline facts used in the answer.",
    )


class AnswerRequest(BaseModel):
    """Bounded, model-visible context for one design question."""

    message: str
    room_summary: str
    recent_messages: list[str] = Field(default_factory=list)


class Designer(Protocol):
    def answer(self, request: AnswerRequest) -> DesignAnswer: ...


_ANSWER_SYSTEM_PROMPT = (
    "You answer a question about the current room design using only the provided "
    "evidence. Populate `evidence` with the specific baseline facts you relied on. "
    "Do not propose changes, select or place products, or produce operations."
)


def _render_answer_prompt(request: AnswerRequest) -> str:
    parts = [f"Current room: {request.room_summary}"]
    if request.recent_messages:
        history = "\n".join(f"- {message}" for message in request.recent_messages)
        parts.append(f"Earlier user-visible messages:\n{history}")
    parts.append(f"Question: {request.message}")
    return "\n\n".join(parts)


class LangChainDesigner:
    """Runtime Designer backed by one LangChain ``create_agent`` per task."""

    def __init__(self, model: BaseChatModel) -> None:
        self._model = model

    def answer(self, request: AnswerRequest) -> DesignAnswer:
        # list[Any] accommodates LangChain's invariant middleware generics.
        middleware: list[Any] = [
            ModelCallLimitMiddleware(run_limit=MODEL_RUN_LIMIT, exit_behavior="error"),
            ToolCallLimitMiddleware(run_limit=TOOL_RUN_LIMIT, exit_behavior="error"),
        ]
        agent = create_agent(
            model=self._model,
            tools=[],
            system_prompt=_ANSWER_SYSTEM_PROMPT,
            response_format=DesignAnswer,
            middleware=middleware,
        )
        try:
            result = agent.invoke(
                {"messages": [HumanMessage(content=_render_answer_prompt(request))]}
            )
        except (ModelCallLimitExceededError, ToolCallLimitExceededError) as exc:
            raise DesignerLimitError(str(exc)) from exc

        structured = result.get("structured_response")
        if not isinstance(structured, DesignAnswer):
            raise DesignerError("The designer did not return a structured answer.")
        return structured


def build_designer() -> Designer:
    """Build the configured runtime Designer (imports the provider lazily)."""
    from livinit_agent.model import build_chat_model

    return LangChainDesigner(build_chat_model())

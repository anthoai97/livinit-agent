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

from typing import Any, Protocol, TypeVar

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, ToolCallLimitMiddleware
from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain.agents.middleware.tool_call_limit import ToolCallLimitExceededError
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from livinit_agent.contracts.studio import Vec3

MODEL_RUN_LIMIT = 3
TOOL_RUN_LIMIT = 6

_R = TypeVar("_R", bound=BaseModel)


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


class InstanceContext(BaseModel):
    """A compact baseline Product Instance + Product Snapshot fact for a question.

    The projection the Designer answers from — never the whole Studio document, raw
    Product rows, image/model references, or credentials.
    """

    entity_id: str
    product: str
    category: str | None = None
    width: float
    depth: float
    height: float
    price_amount: str | None = None
    currency: str | None = None
    position: Vec3


class AnswerRequest(BaseModel):
    """Bounded, model-visible context for one design question."""

    message: str
    room_summary: str
    instances: list[InstanceContext] = Field(default_factory=list)
    recent_messages: list[str] = Field(default_factory=list)


class MoveTarget(BaseModel):
    """A requested new transform for one existing Product Instance."""

    entity_id: str = Field(description="An existing Product Instance id to move.")
    position: Vec3 | None = None
    rotation: Vec3 | None = None
    scale: Vec3 | None = None


class MoveProposal(BaseModel):
    """Only existing target Product Instance ids and their replacement transforms."""

    targets: list[MoveTarget] = Field(default_factory=list)


class RepairContext(BaseModel):
    """The one repair invocation returns the prior proposal and all deterministic issues."""

    prior_targets: list[MoveTarget] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)


class InstanceFact(BaseModel):
    """A compact, model-visible fact about one existing Product Instance."""

    entity_id: str
    product: str
    position: Vec3
    rotation: Vec3
    scale: Vec3


class MoveRequest(BaseModel):
    """Bounded, model-visible context for a move (with optional repair context)."""

    message: str
    room_summary: str
    instances: list[InstanceFact]
    recent_messages: list[str] = Field(default_factory=list)
    repair: RepairContext | None = None


class Designer(Protocol):
    def answer(self, request: AnswerRequest) -> DesignAnswer: ...

    def propose_move(self, request: MoveRequest) -> MoveProposal: ...


_ANSWER_SYSTEM_PROMPT = (
    "You answer a question about the current room design using only the provided "
    "evidence. Populate `evidence` with the specific baseline facts you relied on. "
    "Do not propose changes, select or place products, or produce operations."
)

_MOVE_SYSTEM_PROMPT = (
    "You reposition furniture that already exists in the room. Return only targets "
    "whose entity_id is listed among the existing instances, each with its new "
    "transform. Do not add, remove, or replace products, change materials or the "
    "room, or produce operations."
)


def _render_instance(fact: InstanceContext) -> str:
    name = f"{fact.product} ({fact.category})" if fact.category else fact.product
    dimensions = f"{fact.width:g}m x {fact.depth:g}m x {fact.height:g}m"
    if fact.price_amount is None:
        price = "price unknown"
    else:
        price = f"{fact.price_amount} {fact.currency}" if fact.currency else fact.price_amount
    return f"- {fact.entity_id}: {name}, {dimensions}, {price}, position={fact.position}"


def _render_answer_prompt(request: AnswerRequest) -> str:
    parts = [f"Current room: {request.room_summary}"]
    if request.instances:
        instances = "\n".join(_render_instance(fact) for fact in request.instances)
        parts.append(f"Product instances:\n{instances}")
    if request.recent_messages:
        history = "\n".join(f"- {message}" for message in request.recent_messages)
        parts.append(f"Earlier user-visible messages:\n{history}")
    parts.append(f"Question: {request.message}")
    return "\n\n".join(parts)


def _render_move_prompt(request: MoveRequest) -> str:
    instances = "\n".join(
        f"- {fact.entity_id} ({fact.product}) position={fact.position} "
        f"rotation={fact.rotation} scale={fact.scale}"
        for fact in request.instances
    )
    parts = [
        f"Current room: {request.room_summary}",
        f"Existing product instances:\n{instances or '(none)'}",
    ]
    if request.recent_messages:
        history = "\n".join(f"- {message}" for message in request.recent_messages)
        parts.append(f"Earlier user-visible messages:\n{history}")
    if request.repair is not None:
        issues = "\n".join(f"- {issue}" for issue in request.repair.issues)
        parts.append(
            "Your previous proposal was rejected. Propose one complete replacement that "
            f"resolves every problem:\n{issues or '- (none provided)'}"
        )
    parts.append(f"Request: {request.message}")
    return "\n\n".join(parts)


class LangChainDesigner:
    """Runtime Designer backed by one LangChain ``create_agent`` per task."""

    def __init__(self, model: BaseChatModel) -> None:
        self._model = model

    def _run(self, system_prompt: str, response_format: type[_R], prompt_text: str) -> _R:
        # list[Any] accommodates LangChain's invariant middleware generics.
        middleware: list[Any] = [
            ModelCallLimitMiddleware(run_limit=MODEL_RUN_LIMIT, exit_behavior="error"),
            ToolCallLimitMiddleware(run_limit=TOOL_RUN_LIMIT, exit_behavior="error"),
        ]
        agent = create_agent(
            model=self._model,
            tools=[],
            system_prompt=system_prompt,
            response_format=response_format,
            middleware=middleware,
        )
        try:
            result = agent.invoke({"messages": [HumanMessage(content=prompt_text)]})
        except (ModelCallLimitExceededError, ToolCallLimitExceededError) as exc:
            raise DesignerLimitError(str(exc)) from exc
        except Exception as exc:  # provider, invocation, or structured-output failure
            raise DesignerError(f"The designer invocation failed: {exc}") from exc

        structured = result.get("structured_response")
        if not isinstance(structured, response_format):
            raise DesignerError("The designer did not return a structured result.")
        return structured

    def answer(self, request: AnswerRequest) -> DesignAnswer:
        return self._run(_ANSWER_SYSTEM_PROMPT, DesignAnswer, _render_answer_prompt(request))

    def propose_move(self, request: MoveRequest) -> MoveProposal:
        return self._run(_MOVE_SYSTEM_PROMPT, MoveProposal, _render_move_prompt(request))


def build_designer() -> Designer:
    """Build the configured runtime Designer (imports the provider lazily)."""
    from livinit_agent.model import build_chat_model

    return LangChainDesigner(build_chat_model())

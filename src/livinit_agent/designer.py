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

from decimal import Decimal
from typing import Any, Protocol, TypeVar

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, ToolCallLimitMiddleware
from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain.agents.middleware.tool_call_limit import ToolCallLimitExceededError
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from livinit_agent.catalog import ProductCatalog
from livinit_agent.contracts.studio import Vec3
from livinit_agent.runtime_limits import (
    RuntimeLimitExceeded,
    RuntimeLimits,
    ToolTimeoutMiddleware,
    call_catalog,
    call_with_timeout,
)
from livinit_agent.runtime_skills import (
    RuntimeSkillRegistry,
    RuntimeSkillTrace,
    SkillAdvertisementMiddleware,
    SpecialistRole,
    build_runtime_skill_registry,
)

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


class Placement(BaseModel):
    """One placement for one proposed Product Instance (identities are minted later)."""

    position: Vec3 = Field(description="Instance centre (x, y, z) in metres.")
    rotation: Vec3 | None = Field(default=None, description="Euler rotation; yaw is z, radians.")
    scale: Vec3 | None = Field(default=None, description="Per-axis scale; defaults to (1, 1, 1).")


class SelectedProduct(BaseModel):
    """A catalog Product the Designer selected, with quantity, purpose, and placements."""

    product_id: str = Field(description="A catalog Product id returned by your Product tools.")
    quantity: int = Field(ge=1, description="How many instances of this product to place.")
    purpose: str = Field(description="Why this product belongs in the design.")
    placements: list[Placement] = Field(
        default_factory=list,
        description="One placement per instance; the count must equal quantity.",
    )


class NewDesignProposal(BaseModel):
    """The Designer's new-Design proposal. It mints no Product Instance/operation ids."""

    design_direction: str = Field(description="The overall design direction for the room.")
    selections: list[SelectedProduct] = Field(default_factory=list)
    assumptions: list[str] = Field(
        default_factory=list,
        description="Assumptions made and Soft Preference trade-offs taken.",
    )


class RejectedInstance(BaseModel):
    """One rejected placement, mapped back from validator identity to Product facts."""

    entity_id: str
    product_id: str
    product_name: str
    width: float
    depth: float
    position: Vec3


class NewDesignRepairContext(BaseModel):
    """The one repair invocation returns the prior selections and all deterministic issues."""

    prior_selections: list[SelectedProduct] = Field(default_factory=list)
    rejected_instances: list[RejectedInstance] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)


class NewDesignRequest(BaseModel):
    """Bounded, model-visible context for a new Design (with optional repair context)."""

    message: str
    room_summary: str
    max_budget_usd: str | None = None
    recent_messages: list[str] = Field(default_factory=list)
    repair: NewDesignRepairContext | None = None


class Designer(Protocol):
    def answer(self, request: AnswerRequest) -> DesignAnswer: ...

    def propose_move(self, request: MoveRequest) -> MoveProposal: ...

    def propose_new_design(self, request: NewDesignRequest) -> NewDesignProposal: ...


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

_NEW_DESIGN_SYSTEM_PROMPT = (
    "You design a room from scratch in an empty space. Before proposing, use no more "
    "than three product-catalog searches total to inspect candidates. Plan "
    "complementary searches before calling tools; after their results return, select "
    "from those candidates and immediately produce the complete proposal instead of "
    "searching again. The complete proposal must include every explicitly requested "
    "Product type and quantity; never silently omit an item from the brief. Select "
    "only product ids your tools returned. For each selection give a quantity, a "
    "purpose, and exactly one placement per instance. A placement "
    "position is the centre of the Product footprint in metres, with the origin at "
    "the bottom-left floor corner. At the default yaw of 0, Product depth extends "
    "along X and Product width extends along Y, so a Product is in bounds only when "
    "depth/2 <= x <= room_width - depth/2 and width/2 <= y <= room_depth - width/2. "
    "Account for rotated extents when using another yaw. Keep every product inside the "
    "room, avoid overlaps between solid products, and keep doorways clear. Do not "
    "invent product ids, set or trust prices or dimensions, create ids of your own, "
    "or produce operations — deterministic code hydrates every product, mints ids, "
    "and builds the design."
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


def _render_new_design_prompt(request: NewDesignRequest) -> str:
    parts = [f"Empty room: {request.room_summary}"]
    if request.max_budget_usd is not None:
        parts.append(f"Maximum budget: {request.max_budget_usd} USD")
    if request.recent_messages:
        history = "\n".join(f"- {message}" for message in request.recent_messages)
        parts.append(f"Earlier user-visible messages:\n{history}")
    if request.repair is not None:
        prior = []
        for selection in request.repair.prior_selections:
            placements = ", ".join(
                f"centre={placement.position}, rotation={placement.rotation or (0.0, 0.0, 0.0)}"
                for placement in selection.placements
            )
            prior.append(
                f"- {selection.product_id}: quantity={selection.quantity}, "
                f"purpose={selection.purpose!r}, placements=[{placements or '(none)'}]"
            )
        rejected = "\n".join(
            f"- {instance.entity_id}: {instance.product_name} "
            f"(product_id={instance.product_id}, {instance.width:g}m x "
            f"{instance.depth:g}m), centre={instance.position}"
            for instance in request.repair.rejected_instances
        )
        prior_text = "\n".join(prior) or "- (none)"
        issues = "\n".join(f"- {issue}" for issue in request.repair.issues)
        parts.append(
            "Your previous proposal was rejected. Its selections and placements were:\n"
            f"{prior_text}"
        )
        if rejected:
            parts.append(
                f"Validator instance identities mapped back to rejected placements:\n{rejected}"
            )
        parts.append(f"Problems to resolve:\n{issues or '- (none provided)'}")
        parts.append(
            "Use get_product_details for every prior Product id you keep so you have "
            "fresh dimensions. Return one complete replacement proposal. Recompute all "
            "placement centres from scratch, leaving non-zero clearance between solid "
            "footprints and the room boundary; do not merely nudge the named instances."
        )
    parts.append(f"Brief: {request.message}")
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


def build_product_tools(catalog: ProductCatalog) -> list[Any]:
    """Build the Designer's Product tools over one catalog (compact facts only)."""

    @tool
    def search_products(
        query: str,
        max_price_usd: float | None = None,
        max_width: float | None = None,
        max_depth: float | None = None,
    ) -> list[dict[str, Any]]:
        """Search the product catalog for eligible products matching a description.

        Returns a bounded list of compact product facts (id, name, category,
        dimensions in metres, price). Optionally filter by maximum USD price and by
        maximum width and depth in metres.
        """
        price = Decimal(str(max_price_usd)) if max_price_usd is not None else None
        results = call_catalog(
            lambda: catalog.search(
                query, max_price_usd=price, max_width=max_width, max_depth=max_depth
            )
        )
        return [product.model_dump(mode="json") for product in results]

    @tool
    def get_product_details(product_id: str) -> dict[str, Any] | None:
        """Fetch compact facts for one product id returned by search_products."""
        product = call_catalog(lambda: catalog.get_details(product_id))
        return product.model_dump(mode="json") if product is not None else None

    return [search_products, get_product_details]


class LangChainDesigner:
    """Runtime Designer backed by one LangChain ``create_agent`` per task."""

    def __init__(
        self,
        model: BaseChatModel,
        catalog: ProductCatalog,
        skill_registry: RuntimeSkillRegistry | None = None,
    ) -> None:
        self._model = model
        self._product_tools = build_product_tools(catalog)
        self._skill_registry = skill_registry or build_runtime_skill_registry()
        self._latest_skill_trace: RuntimeSkillTrace | None = None

    @property
    def latest_skill_trace(self) -> RuntimeSkillTrace | None:
        """The loaded Skill evidence for the most recent specialist invocation.

        Future specialist orchestration copies this into Design Artifact provenance
        or runtime traces; this Designer does not persist it across invocations.
        """
        return self._latest_skill_trace

    def _run(
        self,
        role: SpecialistRole,
        system_prompt: str,
        response_format: type[_R],
        prompt_text: str,
        *,
        tools: list[Any] | None = None,
    ) -> _R:
        loader = self._skill_registry.loader_for(role)
        # list[Any] accommodates LangChain's invariant middleware generics.
        middleware: list[Any] = [
            SkillAdvertisementMiddleware(loader),
            ModelCallLimitMiddleware(run_limit=MODEL_RUN_LIMIT, exit_behavior="error"),
            ToolCallLimitMiddleware(run_limit=TOOL_RUN_LIMIT, exit_behavior="error"),
            ToolTimeoutMiddleware(),
        ]
        agent = create_agent(
            model=self._model,
            # The loader is an always-authorized, role-bound Tool. Loading guidance
            # changes only model context; it never adds catalog or spatial permissions.
            tools=[*(tools or []), loader.tool()],
            system_prompt=system_prompt,
            response_format=response_format,
            middleware=middleware,
        )
        try:
            result = call_with_timeout(
                lambda: agent.invoke({"messages": [HumanMessage(content=prompt_text)]}),
                stage="model",
                timeout_seconds=RuntimeLimits.from_environment().model_timeout_seconds,
            )
        except RuntimeLimitExceeded:
            raise
        except (ModelCallLimitExceededError, ToolCallLimitExceededError) as exc:
            raise DesignerLimitError(str(exc)) from exc
        except Exception as exc:  # provider, invocation, or structured-output failure
            raise DesignerError(f"The designer invocation failed: {exc}") from exc
        finally:
            self._latest_skill_trace = RuntimeSkillTrace(
                role=role,
                loaded_skills=loader.loaded_skills,
            )

        structured = result.get("structured_response")
        if not isinstance(structured, response_format):
            raise DesignerError("The designer did not return a structured result.")
        return structured

    def answer(self, request: AnswerRequest) -> DesignAnswer:
        return self._run(
            "architect",
            _ANSWER_SYSTEM_PROMPT,
            DesignAnswer,
            _render_answer_prompt(request),
        )

    def propose_move(self, request: MoveRequest) -> MoveProposal:
        return self._run(
            "spatial_planner",
            _MOVE_SYSTEM_PROMPT,
            MoveProposal,
            _render_move_prompt(request),
        )

    def propose_new_design(self, request: NewDesignRequest) -> NewDesignProposal:
        return self._run(
            "architect",
            _NEW_DESIGN_SYSTEM_PROMPT,
            NewDesignProposal,
            _render_new_design_prompt(request),
            tools=self._product_tools,
        )


def build_designer(catalog: ProductCatalog) -> Designer:
    """Build the configured runtime Designer (imports the provider lazily)."""
    from livinit_agent.model import build_chat_model

    return LangChainDesigner(build_chat_model(), catalog)

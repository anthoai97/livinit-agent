"""Narrow Architect and Asset Curator handoffs for a new Design.

The Orchestrator owns the invocation order, artifact boundary checks, canonical
Product hydration, and technical retry. The Architect owns the Design Plan and
final Product Selection; the Asset Curator owns only bounded catalog discovery.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Protocol, TypeVar

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, ToolCallLimitMiddleware
from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain.agents.middleware.tool_call_limit import ToolCallLimitExceededError
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field, model_validator

from livinit_agent.catalog import CatalogProduct, CatalogTransportError, ProductCatalog
from livinit_agent.contracts.design import (
    ArtifactProvenance,
    CurationCandidate,
    CurationPacket,
    DesignDirection,
    DesignPlan,
    DesignRequirement,
    ProductSelection,
    RepairDirective,
    RequestedProductRole,
)
from livinit_agent.contracts.studio import AssetSnapshot
from livinit_agent.designer import MODEL_RUN_LIMIT, TOOL_RUN_LIMIT
from livinit_agent.domain.hydration import hydrate_selected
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

MAX_CURATION_SEARCHES = 6


class HandoffError(ValueError):
    """A specialist handoff is incomplete or violates its typed contract."""

    def __init__(
        self,
        message: str,
        *,
        issues: list[Any] | None = None,
        plan: DesignPlan | None = None,
        packet: CurationPacket | None = None,
        selection: ProductSelection | None = None,
    ) -> None:
        super().__init__(message)
        self.issues = issues or []
        self.plan = plan
        self.packet = packet
        self.selection = selection


class SpecialistError(Exception):
    """A live specialist could not return a valid structured handoff."""


class SpecialistLimitError(SpecialistError):
    """A live specialist exceeded its configured model or Tool-call limit."""


class NewDesignHandoffRequest(BaseModel):
    """Bounded evidence an Architect needs before creating a Design Plan."""

    run_id: str = Field(min_length=1)
    message: str = Field(min_length=1)
    room_summary: str = Field(min_length=1)
    max_budget_usd: Decimal | None = Field(default=None, ge=0)
    repair: RepairDirective | None = None

    @model_validator(mode="after")
    def has_an_architect_repair_for_this_run(self) -> NewDesignHandoffRequest:
        if self.repair is not None:
            self.repair.validate_for_boundary(
                run_id=self.run_id,
                owner="architect",
                invalidated_artifact_type="design_plan",
            )
        return self


class CurationRequest(BaseModel):
    """Typed, bounded catalog-discovery work delegated to the Asset Curator."""

    run_id: str = Field(min_length=1)
    plan: DesignPlan
    max_budget_usd: Decimal | None = Field(default=None, ge=0)
    repair: RepairDirective | None = None

    @model_validator(mode="after")
    def has_a_bounded_plan_from_this_run(self) -> CurationRequest:
        if not self.plan.requested_product_roles:
            raise ValueError("The Design Plan must request at least one Product role.")
        if len(self.plan.requested_product_roles) > MAX_CURATION_SEARCHES:
            raise ValueError(
                f"A Curation Request permits at most {MAX_CURATION_SEARCHES} Product roles."
            )
        if self.run_id != self.plan.provenance.run_id:
            raise ValueError("A Curation Request run id must match the Design Plan.")
        if self.repair is not None:
            self.repair.validate_for_boundary(
                run_id=self.run_id,
                owner="asset_curator",
                invalidated_artifact_type="curation_packet",
            )
        return self

    @property
    def roles(self) -> list[RequestedProductRole]:
        """The Architect's requested roles, carried by the authoritative Plan."""
        return self.plan.requested_product_roles

    @classmethod
    def from_plan(
        cls,
        *,
        run_id: str,
        plan: DesignPlan,
        max_budget_usd: Decimal | None,
        repair: RepairDirective | None = None,
    ) -> CurationRequest:
        return cls(
            run_id=run_id,
            plan=plan,
            max_budget_usd=max_budget_usd,
            repair=repair,
        )


class ArchitectPlanDraft(BaseModel):
    """Model-authored Design Plan content before deterministic provenance attachment."""

    direction: DesignDirection
    requirements: list[DesignRequirement] = Field(default_factory=list)
    requested_product_roles: list[RequestedProductRole] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    allowed_preference_trade_offs: list[str] = Field(default_factory=list)


class ProductChoiceDraft(BaseModel):
    """Model-authored final selection content without artifact identity or provenance."""

    product_id: str = Field(min_length=1)
    quantity: int = Field(ge=1)
    purpose: str = Field(min_length=1)
    requirement_ids: list[str] = Field(min_length=1)
    curation_candidate_id: str = Field(min_length=1)


class ProductSelectionDraft(BaseModel):
    selections: list[ProductChoiceDraft] = Field(default_factory=list)


class CurationCandidateDraft(BaseModel):
    """Model-authored catalog discovery evidence without artifact identity."""

    requested_role: str = Field(min_length=1)
    product_id: str = Field(min_length=1)
    rank: int = Field(ge=1)
    rationale: str = Field(min_length=1)
    requirement_ids: list[str] = Field(default_factory=list)
    catalog_evidence: list[str] = Field(default_factory=list)


class CurationPacketDraft(BaseModel):
    candidates: list[CurationCandidateDraft] = Field(default_factory=list)


class Architect(Protocol):
    """Owns the Design Plan and the final Product Selection decision."""

    def make_plan(self, request: NewDesignHandoffRequest) -> DesignPlan: ...

    def select_products(self, plan: DesignPlan, packet: CurationPacket) -> ProductSelection: ...


class AssetCurator(Protocol):
    """Owns catalog discovery; it never chooses the final Product Selection."""

    def curate(self, request: CurationRequest) -> CurationPacket: ...


_R = TypeVar("_R", bound=BaseModel)


def run_live_specialist(
    *,
    model: BaseChatModel,
    skill_registry: RuntimeSkillRegistry,
    role: SpecialistRole,
    system_prompt: str,
    response_format: type[_R],
    prompt: str,
    tools: list[Any] | None = None,
) -> tuple[_R, RuntimeSkillTrace]:
    """Run one role with its static Tool set and progressive Skill metadata."""
    loader = skill_registry.loader_for(role)
    # list[Any] accommodates LangChain's invariant middleware generics.
    middleware: list[Any] = [
        SkillAdvertisementMiddleware(loader),
        ModelCallLimitMiddleware(run_limit=MODEL_RUN_LIMIT, exit_behavior="error"),
        ToolCallLimitMiddleware(run_limit=TOOL_RUN_LIMIT, exit_behavior="error"),
        ToolTimeoutMiddleware(),
    ]
    agent = create_agent(
        model=model,
        tools=[*(tools or []), loader.tool()],
        system_prompt=system_prompt,
        response_format=response_format,
        middleware=middleware,
    )
    try:
        result = call_with_timeout(
            lambda: agent.invoke({"messages": [HumanMessage(content=prompt)]}),
            stage="model",
            timeout_seconds=RuntimeLimits.from_environment().model_timeout_seconds,
        )
    except CatalogTransportError:
        # The Orchestrator owns the one technical retry for catalog infrastructure.
        raise
    except (ModelCallLimitExceededError, ToolCallLimitExceededError) as exc:
        raise SpecialistLimitError(str(exc)) from exc
    except RuntimeLimitExceeded:
        raise
    except Exception as exc:
        raise SpecialistError(f"The {role} invocation failed: {exc}") from exc
    finally:
        trace = RuntimeSkillTrace(role=role, loaded_skills=loader.loaded_skills)
    structured = result.get("structured_response")
    if not isinstance(structured, response_format):
        raise SpecialistError(f"The {role} did not return a structured result.")
    return structured, trace


class LangChainArchitect:
    """Live Architect: creates plans and decides selections without catalog Tools."""

    def __init__(
        self,
        model: BaseChatModel,
        skill_registry: RuntimeSkillRegistry | None = None,
    ) -> None:
        self._model = model
        self._skill_registry = skill_registry or build_runtime_skill_registry()
        self.latest_skill_trace: RuntimeSkillTrace | None = None

    def make_plan(self, request: NewDesignHandoffRequest) -> DesignPlan:
        draft, trace = run_live_specialist(
            model=self._model,
            skill_registry=self._skill_registry,
            role="architect",
            system_prompt=(
                "Create a Design Plan from the supplied room brief. Return Design Direction, "
                "stable Design Requirements, requested Product roles and quantities, "
                "assumptions, and allowed Soft Preference trade-offs. Do not select Products, "
                "use catalog Tools, "
                "or include placement coordinates."
            ),
            response_format=ArchitectPlanDraft,
            prompt=(
                f"Room: {request.room_summary}\n\nBrief: {request.message}\n"
                "Maximum budget: "
                f"{request.max_budget_usd if request.max_budget_usd is not None else 'none'}\n"
                "Repair Directive: "
                f"{request.repair.model_dump_json() if request.repair else 'none'}"
            ),
        )
        self.latest_skill_trace = trace
        return DesignPlan(
            artifact_id=_new_artifact_id(),
            provenance=ArtifactProvenance(
                run_id=request.run_id,
                producer="architect",
                attempt=1,
                loaded_skills=list(trace.loaded_skills),
            ),
            direction=draft.direction,
            requirements=draft.requirements,
            requested_product_roles=draft.requested_product_roles,
            assumptions=draft.assumptions,
            allowed_preference_trade_offs=draft.allowed_preference_trade_offs,
        )

    def select_products(self, plan: DesignPlan, packet: CurationPacket) -> ProductSelection:
        draft, trace = run_live_specialist(
            model=self._model,
            skill_registry=self._skill_registry,
            role="architect",
            system_prompt=(
                "Choose the final Product Selection from the supplied Curation Packet. Tie each "
                "choice to its purpose and covered requirement ids. Do not call catalog Tools, "
                "invent Product facts, or create artifact identities."
            ),
            response_format=ProductSelectionDraft,
            prompt=(
                "Design Plan:\n"
                f"{plan.model_dump_json()}\n\nCuration Packet:\n{packet.model_dump_json()}"
            ),
        )
        self.latest_skill_trace = trace
        return ProductSelection(
            artifact_id=_new_artifact_id(),
            provenance=ArtifactProvenance(
                run_id=plan.provenance.run_id,
                producer="architect",
                attempt=2,
                consumed_artifact_ids=[plan.artifact_id, packet.artifact_id],
                loaded_skills=list(trace.loaded_skills),
            ),
            selections=[
                {
                    "selection_id": _new_artifact_id(),
                    **choice.model_dump(mode="json"),
                }
                for choice in draft.selections
            ],
        )


class LangChainAssetCurator:
    """Live Asset Curator: bounded catalog discovery with no selection authority."""

    def __init__(
        self,
        model: BaseChatModel,
        catalog: ProductCatalog,
        skill_registry: RuntimeSkillRegistry | None = None,
    ) -> None:
        self._model = model
        self._catalog = catalog
        self._skill_registry = skill_registry or build_runtime_skill_registry()
        self.latest_skill_trace: RuntimeSkillTrace | None = None

    def curate(self, request: CurationRequest) -> CurationPacket:
        catalog_tools = _CurationCatalogTools(self._catalog, request)
        draft, trace = run_live_specialist(
            model=self._model,
            skill_registry=self._skill_registry,
            role="asset_curator",
            system_prompt=(
                "Prepare one ranked Curation Packet from catalog Tool evidence. Search each "
                "requested Product role at most once, no more than six total searches. "
                "Return only candidates, "
                "with requirement-linked evidence. Do not make the final Product Selection."
            ),
            response_format=CurationPacketDraft,
            prompt=(
                "Curation Request:\n"
                f"{request.model_dump_json()}\n"
                "Repair Directive: "
                f"{request.repair.model_dump_json() if request.repair else 'none'}"
            ),
            tools=catalog_tools.tools(),
        )
        catalog_tools.validate_candidates(draft)
        self.latest_skill_trace = trace
        return CurationPacket(
            artifact_id=_new_artifact_id(),
            provenance=ArtifactProvenance(
                run_id=request.run_id,
                producer="asset_curator",
                attempt=1,
                consumed_artifact_ids=[request.plan.artifact_id],
                loaded_skills=list(trace.loaded_skills),
            ),
            candidates=[
                {
                    "candidate_id": _new_artifact_id(),
                    **candidate.model_dump(mode="json"),
                }
                for candidate in draft.candidates
            ],
        )


@dataclass(frozen=True)
class NewDesignHandoffResult:
    """The valid handoff evidence that the Spatial Planner receives next."""

    plan: DesignPlan
    packet: CurationPacket
    selection: ProductSelection
    hydrated_snapshots: dict[str, AssetSnapshot]


def _new_artifact_id() -> str:
    return uuid.uuid4().hex


class CatalogAssetCurator:
    """A deterministic Asset Curator for scripted/local handoff execution.

    The live LangChain curator uses the same narrow request/result boundary in the
    next orchestration integration. This implementation makes the catalog-search
    bound and role deduplication independently testable now.
    """

    def __init__(self, catalog: ProductCatalog) -> None:
        self._catalog = catalog

    @classmethod
    def from_catalog(cls, catalog: ProductCatalog) -> CatalogAssetCurator:
        return cls(catalog)

    def curate(self, request: CurationRequest) -> CurationPacket:
        candidates: list[CurationCandidate] = []
        for role in request.roles:
            query = role.role.replace("_", " ")
            products = _search_catalog(
                self._catalog, query, max_budget_usd=request.max_budget_usd
            )
            candidates.extend(
                CurationCandidate(
                    candidate_id=f"{role.role}:{rank}:{product.product_id}",
                    requested_role=role.role,
                    product_id=product.product_id,
                    rank=rank,
                    rationale=f"Catalog search matched the requested {role.role} role.",
                    requirement_ids=role.requirement_ids,
                    catalog_evidence=[_compact_evidence(product)],
                )
                for rank, product in enumerate(products, start=1)
            )
        return CurationPacket(
            artifact_id=_new_artifact_id(),
            provenance=ArtifactProvenance(
                run_id=request.run_id,
                producer="asset_curator",
                attempt=1,
                consumed_artifact_ids=[request.plan.artifact_id],
            ),
            candidates=candidates,
        )


def _compact_evidence(product: CatalogProduct) -> str:
    category = f" category={product.category}" if product.category else ""
    return f"{product.name} ({product.product_id}){category}"


def _search_catalog(
    catalog: ProductCatalog,
    query: str,
    *,
    max_budget_usd: Decimal | None,
) -> list[CatalogProduct]:
    """Bound one deterministic curation search through the catalog seam."""
    return call_catalog(lambda: catalog.search(query, max_price_usd=max_budget_usd))


class _CurationCatalogTools:
    """The curator's request-scoped catalog authorization and discovery record.

    The static Tool names remain familiar to the model, but each invocation can
    search an exact requested role once. It therefore cannot spend catalog calls on
    unrelated roles or use a made-up identity in its Curation Packet.
    """

    def __init__(self, catalog: ProductCatalog, request: CurationRequest) -> None:
        self._catalog = catalog
        self._roles = {role.role: role for role in request.roles}
        self._max_budget_usd = request.max_budget_usd
        self._searched_roles: set[str] = set()
        self._product_ids_by_role: dict[str, set[str]] = {}

    def tools(self) -> list[BaseTool]:
        @tool
        def search_products(requested_role: str) -> list[dict[str, Any]]:
            """Search exactly one requested Product role by its exact role name.

            Each role in the Curation Request can be searched once. Use the role
            verbatim (for example, ``coffee_table``), never an arbitrary query.
            """
            if requested_role not in self._roles or requested_role in self._searched_roles:
                return []
            self._searched_roles.add(requested_role)
            products = call_catalog(
                lambda: self._catalog.search(
                    requested_role.replace("_", " "), max_price_usd=self._max_budget_usd
                )
            )
            self._product_ids_by_role[requested_role] = {
                product.product_id for product in products
            }
            return [product.model_dump(mode="json") for product in products]

        @tool
        def get_product_details(product_id: str) -> dict[str, Any] | None:
            """Fetch compact facts for an identity returned by this curation search."""
            if not any(product_id in ids for ids in self._product_ids_by_role.values()):
                return None
            product = call_catalog(lambda: self._catalog.get_details(product_id))
            return product.model_dump(mode="json") if product is not None else None

        return [search_products, get_product_details]

    def validate_candidates(self, draft: CurationPacketDraft) -> None:
        for candidate in draft.candidates:
            product_ids = self._product_ids_by_role.get(candidate.requested_role)
            if product_ids is None or candidate.product_id not in product_ids:
                raise SpecialistError(
                    "The Asset Curator selected a Product that was not returned by its "
                    "authorized requested-role search."
                )


class NewDesignHandoff:
    """Deterministically execute Architect → Curator → Architect → hydration."""

    def __init__(
        self,
        architect: Architect,
        curator: AssetCurator,
        catalog: ProductCatalog,
    ) -> None:
        self._architect = architect
        self._curator = curator
        self._catalog = catalog

    def run(self, request: NewDesignHandoffRequest) -> NewDesignHandoffResult:
        plan = self.make_plan(request)
        return self.run_from_plan(request, plan)

    def make_plan(self, request: NewDesignHandoffRequest) -> DesignPlan:
        """Invoke the Architect only, so an Orchestrator can check conflicts first."""
        # ``model_copy(update=...)`` intentionally skips Pydantic validation, so
        # repeat this boundary check before any Architect sees a repair directive.
        if request.repair is not None:
            request.repair.validate_for_boundary(
                run_id=request.run_id,
                owner="architect",
                invalidated_artifact_type="design_plan",
            )
        plan = self._with_one_technical_retry(
            lambda: self._architect.make_plan(request), stage="model"
        )
        self._validate_plan_lineage(request, plan)
        return plan

    def run_from_plan(
        self,
        request: NewDesignHandoffRequest,
        plan: DesignPlan,
        *,
        repair: RepairDirective | None = None,
    ) -> NewDesignHandoffResult:
        """Rebuild curation and selection while retaining an Architect Design Plan."""
        self._validate_plan_lineage(request, plan)
        curation_request = CurationRequest.from_plan(
            run_id=request.run_id,
            plan=plan,
            max_budget_usd=request.max_budget_usd,
            repair=repair,
        )
        packet = self._with_one_technical_retry(
            lambda: self._curator.curate(curation_request), stage="model"
        )
        self._validate_packet_lineage(plan, packet)
        if not packet.candidates:
            raise HandoffError(
                "The Asset Curator returned no candidates for the requested Product roles."
        )
        selection = self._with_one_technical_retry(
            lambda: self._architect.select_products(plan, packet), stage="model"
        )
        self._validate_selection_lineage(plan, packet, selection)
        self._validate_selection(plan, packet, selection)
        hydration = self._with_one_technical_retry(
            lambda: hydrate_selected(
                self._catalog, (choice.product_id for choice in selection.selections)
            ),
            stage="tool",
        )
        if hydration.issues:
            details = "; ".join(issue.explanation for issue in hydration.issues)
            raise HandoffError(
                f"Selected Products could not be hydrated: {details}",
                issues=hydration.issues,
                plan=plan,
                packet=packet,
                selection=selection,
            )
        return NewDesignHandoffResult(
            plan=plan,
            packet=packet,
            selection=selection,
            hydrated_snapshots=hydration.snapshots,
        )

    def hydrate_selection(
        self,
        *,
        plan: DesignPlan,
        packet: CurationPacket,
        selection: ProductSelection,
    ) -> NewDesignHandoffResult:
        """Retain Plan and Product Selection, refreshing canonical Product facts only."""
        self._validate_packet_lineage(plan, packet)
        self._validate_selection_lineage(plan, packet, selection)
        self._validate_selection(plan, packet, selection)
        hydration = self._with_one_technical_retry(
            lambda: hydrate_selected(
                self._catalog, (choice.product_id for choice in selection.selections)
            ),
            stage="tool",
        )
        if hydration.issues:
            details = "; ".join(issue.explanation for issue in hydration.issues)
            raise HandoffError(
                f"Selected Products could not be hydrated: {details}",
                issues=hydration.issues,
                plan=plan,
                packet=packet,
                selection=selection,
            )
        return NewDesignHandoffResult(
            plan=plan,
            packet=packet,
            selection=selection,
            hydrated_snapshots=hydration.snapshots,
        )

    @staticmethod
    def _validate_plan_lineage(request: NewDesignHandoffRequest, plan: DesignPlan) -> None:
        if plan.provenance.run_id != request.run_id:
            raise HandoffError("The Design Plan must belong to the current handoff run.")

    @staticmethod
    def _validate_packet_lineage(plan: DesignPlan, packet: CurationPacket) -> None:
        if packet.provenance.run_id != plan.provenance.run_id:
            raise HandoffError("The Curation Packet must belong to the Design Plan run.")
        if plan.artifact_id not in packet.provenance.consumed_artifact_ids:
            raise HandoffError("The Curation Packet must record the Design Plan it consumed.")
        known_roles = {role.role: role for role in plan.requested_product_roles}
        for candidate in packet.candidates:
            role = known_roles.get(candidate.requested_role)
            if role is None:
                raise HandoffError(
                    "The Curation Packet contains a Product role not requested by the Design Plan."
                )
            if not set(candidate.requirement_ids).issubset(role.requirement_ids):
                raise HandoffError(
                    "A Curation candidate must cite requirements for its requested Product role."
                )

    @staticmethod
    def _validate_selection_lineage(
        plan: DesignPlan,
        packet: CurationPacket,
        selection: ProductSelection,
    ) -> None:
        if selection.provenance.run_id != plan.provenance.run_id:
            raise HandoffError("The Product Selection must belong to the Design Plan run.")
        consumed = selection.provenance.consumed_artifact_ids
        missing = [
            artifact_id
            for artifact_id in (plan.artifact_id, packet.artifact_id)
            if artifact_id not in consumed
        ]
        if missing:
            raise HandoffError(
                "The Product Selection must record the Design Plan and Curation Packet it consumed."
            )

    @staticmethod
    def _with_one_technical_retry(call: Callable[[], _T], *, stage: str) -> _T:
        timeout_seconds = (
            RuntimeLimits.from_environment().model_timeout_seconds
            if stage == "model"
            else RuntimeLimits.from_environment().tool_timeout_seconds
        )

        def bounded_call() -> _T:
            return call_with_timeout(call, stage=stage, timeout_seconds=timeout_seconds)

        try:
            return bounded_call()
        except CatalogTransportError:
            return bounded_call()
        except RuntimeLimitExceeded as exc:
            if stage == "tool":
                return bounded_call()
            raise exc

    @staticmethod
    def _validate_selection(
        plan: DesignPlan,
        packet: CurationPacket,
        selection: ProductSelection,
    ) -> None:
        candidates = {candidate.candidate_id: candidate for candidate in packet.candidates}
        covered_requirements: set[str] = set()
        selected_quantities: dict[str, int] = {}
        for choice in selection.selections:
            candidate = candidates.get(choice.curation_candidate_id)
            if candidate is None:
                raise HandoffError(
                    "Product Selection references unknown Curation candidate "
                    f"{choice.curation_candidate_id!r}."
                )
            if candidate.product_id != choice.product_id:
                raise HandoffError(
                    "A Product Selection must preserve its curated Product identity."
                )
            if not set(choice.requirement_ids).issubset(candidate.requirement_ids):
                raise HandoffError(
                    "A Product Selection must cite requirements covered by its Curation candidate."
                )
            covered_requirements.update(choice.requirement_ids)
            selected_quantities[candidate.requested_role] = (
                selected_quantities.get(candidate.requested_role, 0) + choice.quantity
            )

        missing = {
            requirement_id
            for role in plan.requested_product_roles
            for requirement_id in role.requirement_ids
            if requirement_id not in covered_requirements
        }
        if missing:
            raise HandoffError(
                "The Product Selection omitted required Product-role coverage for "
                + ", ".join(sorted(missing))
                + "."
            )
        insufficient_roles = [
            role.role
            for role in plan.requested_product_roles
            if selected_quantities.get(role.role, 0) < role.quantity
        ]
        if insufficient_roles:
            raise HandoffError(
                "The Product Selection omitted required Product quantities for "
                + ", ".join(insufficient_roles)
                + "."
            )


_T = TypeVar("_T")

"""Focused Spatial Planner handoffs and deterministic Candidate construction.

The Spatial Planner proposes only transforms. The Orchestrator creates Product
Instances, builds Candidate Designs, and applies factual Validation afterward.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable
from decimal import Decimal
from typing import Any, Protocol

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field, model_validator

from livinit_agent.contracts.design import (
    ArtifactProvenance,
    DesignPlan,
    LayoutProposal,
    ProductSelection,
    RepairDirective,
)
from livinit_agent.contracts.studio import AssetSnapshot, StudioDesignDocument, Vec3
from livinit_agent.designer import (
    MoveProposal,
    MoveTarget,
    NewDesignProposal,
    Placement,
    SelectedProduct,
)
from livinit_agent.domain.geometry import door_clear_zone, footprint, intersection_area, within_room
from livinit_agent.domain.room import NormalizedRoom
from livinit_agent.runtime_skills import (
    RuntimeSkillRegistry,
    RuntimeSkillTrace,
    build_runtime_skill_registry,
)
from livinit_agent.specialists import SpecialistError, run_live_specialist

_ZERO_VEC: Vec3 = (0.0, 0.0, 0.0)
_UNIT_VEC: Vec3 = (1.0, 1.0, 1.0)


class SpatialPlanner(Protocol):
    """Owns placements and move transforms, never factual approval or identities."""

    def place_products(self, request: NewLayoutRequest) -> LayoutProposal: ...

    def move_products(self, request: MoveLayoutRequest) -> LayoutProposal: ...


class SelectedProductFact(BaseModel):
    """One hydrated Product Selection item projected for placement planning."""

    selection_id: str = Field(min_length=1)
    product_id: str = Field(min_length=1)
    quantity: int = Field(ge=1)
    purpose: str = Field(min_length=1)
    width: float
    depth: float
    height: float
    category: str | None = None


class ExistingProductInstanceFact(BaseModel):
    """The narrow fact set a move planner needs for one existing Product Instance."""

    entity_id: str = Field(min_length=1)
    product_id: str = Field(min_length=1)
    width: float
    depth: float
    height: float
    position: Vec3
    rotation: Vec3
    scale: Vec3


class CompactRoomModel(BaseModel):
    """Trusted geometry needed by spatial planning, with no full Studio document."""

    width: float = Field(gt=0)
    depth: float = Field(gt=0)
    doors: list[DoorFact] = Field(default_factory=list)


class DoorFact(BaseModel):
    id: str = Field(min_length=1)
    center: tuple[float, float]
    width: float = Field(gt=0)


class NewLayoutRequest(BaseModel):
    """The Plan, hydrated Selection, and room facts for one new Design layout."""

    run_id: str = Field(min_length=1)
    plan: DesignPlan
    selection: ProductSelection
    products: list[SelectedProductFact] = Field(default_factory=list)
    room: CompactRoomModel
    max_budget_usd: Decimal | None = Field(default=None, ge=0)
    repair: RepairDirective | None = None

    @model_validator(mode="after")
    def has_a_spatial_repair_for_this_run(self) -> NewLayoutRequest:
        if self.repair is not None:
            self.repair.validate_for_boundary(
                run_id=self.run_id,
                owner="spatial_planner",
                invalidated_artifact_type="layout_proposal",
            )
        return self


class MoveLayoutRequest(BaseModel):
    """Only target Product Instance facts and room geometry for a follow-up move."""

    run_id: str = Field(min_length=1)
    message: str = Field(min_length=1)
    room: CompactRoomModel
    instances: list[ExistingProductInstanceFact] = Field(min_length=1)
    repair: RepairDirective | None = None

    @model_validator(mode="after")
    def has_a_spatial_repair_for_this_run(self) -> MoveLayoutRequest:
        if self.repair is not None:
            self.repair.validate_for_boundary(
                run_id=self.run_id,
                owner="spatial_planner",
                invalidated_artifact_type="layout_proposal",
            )
        return self


class LayoutPlacementDraft(BaseModel):
    """Model output for a placement before deterministic artifact identity attachment."""

    selection_id: str | None = None
    existing_instance_id: str | None = None
    instance_index: int = Field(default=0, ge=0)
    position: Vec3
    rotation: Vec3 | None = None
    scale: Vec3 | None = None


class LayoutProposalDraft(BaseModel):
    placements: list[LayoutPlacementDraft] = Field(default_factory=list)


def _new_artifact_id() -> str:
    return uuid.uuid4().hex


def compact_room(room: NormalizedRoom, document: StudioDesignDocument) -> CompactRoomModel:
    """Project trusted normalized Room facts for a Spatial Planner invocation."""
    return CompactRoomModel(
        width=room.width,
        depth=room.depth,
        doors=[
            DoorFact(id=door.id, center=door.center, width=door.width)
            for door in document.room.geometry.room_doors
        ],
    )


def selected_product_facts(
    selection: ProductSelection, snapshots: dict[str, AssetSnapshot]
) -> list[SelectedProductFact]:
    """Attach deterministic hydrated dimensions to the Architect's identities."""
    facts: list[SelectedProductFact] = []
    for choice in selection.selections:
        snapshot = snapshots.get(choice.product_id)
        if snapshot is None:
            raise SpecialistError(f"Selected Product {choice.product_id!r} was not hydrated.")
        facts.append(
            SelectedProductFact(
                selection_id=choice.selection_id,
                product_id=choice.product_id,
                quantity=choice.quantity,
                purpose=choice.purpose,
                width=snapshot.width,
                depth=snapshot.depth,
                height=snapshot.height,
                category=snapshot.category,
            )
        )
    return facts


class LangChainSpatialPlanner:
    """Live LangChain planner with static, read-only spatial helper Tools."""

    def __init__(
        self,
        model: BaseChatModel,
        skill_registry: RuntimeSkillRegistry | None = None,
    ) -> None:
        self._model = model
        self._skill_registry = skill_registry or build_runtime_skill_registry()
        self.latest_skill_trace: RuntimeSkillTrace | None = None

    def place_products(self, request: NewLayoutRequest) -> LayoutProposal:
        draft, trace = run_live_specialist(
            model=self._model,
            skill_registry=self._skill_registry,
            role="spatial_planner",
            system_prompt=(
                "Return exactly one placement per selected Product Instance. Use only the "
                "provided selected Product ids and selection ids. Use spatial helper Tools "
                "for planning evidence but never claim factual approval, mint Product Instance "
                "ids, select Products, or create operations."
            ),
            response_format=LayoutProposalDraft,
            prompt=(
                f"New layout request:\n{request.model_dump_json()}\n"
                "Repair Directive: "
                f"{request.repair.model_dump_json() if request.repair else 'none'}"
            ),
            tools=_spatial_tools(request.room, request.products),
        )
        self.latest_skill_trace = trace
        return _new_layout_proposal(request, draft, trace)

    def move_products(self, request: MoveLayoutRequest) -> LayoutProposal:
        draft, trace = run_live_specialist(
            model=self._model,
            skill_registry=self._skill_registry,
            role="spatial_planner",
            system_prompt=(
                "Return replacement transforms only for the supplied existing Product Instance "
                "ids. Do not add or remove Products, select Products, validate the layout, "
                "mint identities, or create operations."
            ),
            response_format=LayoutProposalDraft,
            prompt=(
                f"Move request:\n{request.model_dump_json()}\n"
                "Repair Directive: "
                f"{request.repair.model_dump_json() if request.repair else 'none'}"
            ),
            tools=_spatial_tools(request.room, request.instances),
        )
        self.latest_skill_trace = trace
        return _move_layout_proposal(request, draft, trace)


class ScriptedSpatialPlanner:
    """Scripted test implementation of the narrow Spatial Planner interface."""

    def __init__(
        self,
        *,
        new_layouts: Iterable[LayoutProposal] = (),
        moves: Iterable[LayoutProposal] = (),
    ) -> None:
        self._new_layouts = list(new_layouts)
        self._moves = list(moves)
        self.new_layout_requests: list[NewLayoutRequest] = []
        self.move_layout_requests: list[MoveLayoutRequest] = []

    def place_products(self, request: NewLayoutRequest) -> LayoutProposal:
        self.new_layout_requests.append(request)
        if not self._new_layouts:
            raise AssertionError("ScriptedSpatialPlanner has no scripted new layout.")
        return self._new_layouts.pop(0)

    def move_products(self, request: MoveLayoutRequest) -> LayoutProposal:
        self.move_layout_requests.append(request)
        if not self._moves:
            raise AssertionError("ScriptedSpatialPlanner has no scripted move layout.")
        return self._moves.pop(0)


def _new_layout_proposal(
    request: NewLayoutRequest,
    draft: LayoutProposalDraft,
    trace: RuntimeSkillTrace,
) -> LayoutProposal:
    return LayoutProposal(
        artifact_id=_new_artifact_id(),
        provenance=ArtifactProvenance(
            run_id=request.run_id,
            producer="spatial_planner",
            attempt=1,
            consumed_artifact_ids=[request.plan.artifact_id, request.selection.artifact_id],
            loaded_skills=list(trace.loaded_skills),
        ),
        placements=[
            {
                "placement_id": _new_artifact_id(),
                **placement.model_dump(mode="json"),
            }
            for placement in draft.placements
        ],
    )


def _move_layout_proposal(
    request: MoveLayoutRequest,
    draft: LayoutProposalDraft,
    trace: RuntimeSkillTrace,
) -> LayoutProposal:
    return LayoutProposal(
        artifact_id=_new_artifact_id(),
        provenance=ArtifactProvenance(
            run_id=request.run_id,
            producer="spatial_planner",
            attempt=1,
            loaded_skills=list(trace.loaded_skills),
        ),
        placements=[
            {
                "placement_id": _new_artifact_id(),
                **placement.model_dump(mode="json"),
            }
            for placement in draft.placements
        ],
    )


def new_design_proposal_from_layout(
    plan: DesignPlan,
    selection: ProductSelection,
    layout: LayoutProposal,
) -> NewDesignProposal:
    """Join Architect Product choices to Planner transforms for existing validators."""
    choices = {choice.selection_id: choice for choice in selection.selections}
    placements_by_selection: dict[str, list[Placement]] = {
        choice.selection_id: [] for choice in selection.selections
    }
    for placement in layout.placements:
        if placement.selection_id is None:
            raise SpecialistError("A new Design layout must reference a Product Selection id.")
        choice = choices.get(placement.selection_id)
        if choice is None:
            raise SpecialistError("A Layout Proposal references an unknown Product Selection id.")
        placements_by_selection[choice.selection_id].append(
            Placement(
                position=placement.position,
                rotation=placement.rotation,
                scale=placement.scale,
            )
        )
    return NewDesignProposal(
        design_direction=plan.direction.summary,
        selections=[
            SelectedProduct(
                product_id=choice.product_id,
                quantity=choice.quantity,
                purpose=choice.purpose,
                placements=placements_by_selection[choice.selection_id],
            )
            for choice in selection.selections
        ],
        assumptions=plan.assumptions,
    )


def validate_new_layout_handoff(request: NewLayoutRequest, layout: LayoutProposal) -> None:
    """Check invocation-local lineage before consuming a Planner layout."""
    if layout.provenance.run_id != request.run_id:
        raise SpecialistError("The Layout Proposal must belong to the current handoff run.")
    consumed = layout.provenance.consumed_artifact_ids
    required = (request.plan.artifact_id, request.selection.artifact_id)
    if any(artifact_id not in consumed for artifact_id in required):
        raise SpecialistError(
            "The Layout Proposal must record the Design Plan and Product Selection it consumed."
        )
    selection_quantities = {
        choice.selection_id: choice.quantity for choice in request.selection.selections
    }
    seen_instance_indexes: set[tuple[str, int]] = set()
    for placement in layout.placements:
        selection_id = placement.selection_id
        if selection_id is None or selection_id not in selection_quantities:
            raise SpecialistError("The Layout Proposal references an unknown Product Selection id.")
        if placement.instance_index >= selection_quantities[selection_id]:
            raise SpecialistError(
                "A Layout Placement instance index exceeds its selected quantity."
            )
        key = (selection_id, placement.instance_index)
        if key in seen_instance_indexes:
            raise SpecialistError("A Layout Proposal cannot place one selected instance twice.")
        seen_instance_indexes.add(key)
    expected_instance_indexes = {
        (choice.selection_id, index)
        for choice in request.selection.selections
        for index in range(choice.quantity)
    }
    if seen_instance_indexes != expected_instance_indexes:
        raise SpecialistError(
            "A Layout Proposal must contain exactly one placement per selected Product Instance."
        )


def validate_move_layout_handoff(request: MoveLayoutRequest, layout: LayoutProposal) -> None:
    """Check that a move layout alters only the requested existing Product Instances."""
    if layout.provenance.run_id != request.run_id:
        raise SpecialistError("The move Layout Proposal must belong to the current handoff run.")
    allowed_ids = {instance.entity_id for instance in request.instances}
    seen_ids: set[str] = set()
    for placement in layout.placements:
        instance_id = placement.existing_instance_id
        if instance_id is None or instance_id not in allowed_ids:
            raise SpecialistError(
                "The move Layout Proposal references a Product Instance outside its request."
            )
        if instance_id in seen_ids:
            raise SpecialistError("A move Layout Proposal cannot transform an instance twice.")
        seen_ids.add(instance_id)


def move_proposal_from_layout(layout: LayoutProposal) -> MoveProposal:
    """Map planner transforms to the existing deterministic move-validator input."""
    return MoveProposal(
        targets=[
            MoveTarget(
                entity_id=placement.existing_instance_id or "",
                position=placement.position,
                rotation=placement.rotation,
                scale=placement.scale,
            )
            for placement in layout.placements
        ]
    )


def _spatial_tools(
    room: CompactRoomModel,
    products: list[SelectedProductFact] | list[ExistingProductInstanceFact],
) -> list[BaseTool]:
    dimensions = {product.product_id: (product.width, product.depth) for product in products}

    @tool
    def footprint_extents(
        product_id: str,
        position: Vec3,
        rotation: Vec3 = _ZERO_VEC,
        scale: Vec3 = _UNIT_VEC,
    ) -> dict[str, float] | None:
        """Return the footprint min/max extents for one provided Product identity."""
        dimensions_for_product = dimensions.get(product_id)
        if dimensions_for_product is None:
            return None
        width, depth = dimensions_for_product
        points = footprint(position, rotation, scale, width=width, depth=depth)
        xs, ys = zip(*points, strict=True)
        return {"min_x": min(xs), "max_x": max(xs), "min_y": min(ys), "max_y": max(ys)}

    @tool
    def valid_center_ranges(product_id: str) -> dict[str, float] | None:
        """Return valid centre ranges at zero rotation and unit scale for one Product."""
        dimensions_for_product = dimensions.get(product_id)
        if dimensions_for_product is None:
            return None
        width, depth = dimensions_for_product
        return {
            "min_x": depth / 2,
            "max_x": room.width - depth / 2,
            "min_y": width / 2,
            "max_y": room.depth - width / 2,
        }

    @tool
    def doorway_clear_zones() -> list[dict[str, Any]]:
        """Return the inward clear-zone polygons for the trusted room doorways."""
        return [
            {
                "door_id": door.id,
                "polygon": door_clear_zone(
                    door.center, room.width, room.depth, opening_width=door.width
                ),
            }
            for door in room.doors
        ]

    @tool
    def pairwise_overlap_evidence(
        first_product_id: str,
        first_position: Vec3,
        second_product_id: str,
        second_position: Vec3,
    ) -> dict[str, Any] | None:
        """Calculate current overlap area for two supplied product centres at default transforms."""
        first_dimensions = dimensions.get(first_product_id)
        second_dimensions = dimensions.get(second_product_id)
        if first_dimensions is None or second_dimensions is None:
            return None
        first = footprint(
            first_position,
            _ZERO_VEC,
            _UNIT_VEC,
            width=first_dimensions[0],
            depth=first_dimensions[1],
        )
        second = footprint(
            second_position,
            _ZERO_VEC,
            _UNIT_VEC,
            width=second_dimensions[0],
            depth=second_dimensions[1],
        )
        return {
            "overlap_area": intersection_area(first, second),
            "both_in_room": within_room(first, room.width, room.depth)
            and within_room(second, room.width, room.depth),
        }

    return [footprint_extents, valid_center_ranges, doorway_clear_zones, pairwise_overlap_evidence]

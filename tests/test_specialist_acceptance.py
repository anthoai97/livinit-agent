"""Essential end-to-end acceptance checks for the specialist Design workflow."""

from __future__ import annotations

from typing import Any, cast

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import TypeAdapter

from livinit_agent.catalog import CatalogRecord, InMemoryCatalog
from livinit_agent.classify import Classification
from livinit_agent.contracts.design import (
    ArtifactProvenance,
    CurationCandidate,
    CurationPacket,
    DesignDirection,
    DesignPlan,
    DesignRequirement,
    LayoutPlacement,
    LayoutProposal,
    ProductChoice,
    ProductSelection,
)
from livinit_agent.contracts.operations import StudioOperation
from livinit_agent.contracts.studio import StudioDesignDocument
from livinit_agent.domain.diff import apply_operations
from livinit_agent.domain.digest import baseline_digest
from livinit_agent.graph import build_design_conversation
from livinit_agent.spatial_planner import MoveLayoutRequest, NewLayoutRequest
from livinit_agent.specialists import CurationRequest, NewDesignHandoffRequest

from .factories import catalog_records, design_entity, studio_document
from .scripted_model import ScriptedDesigner, ScriptedStructuredModel


def _catalog() -> InMemoryCatalog:
    return InMemoryCatalog(
        [
            *catalog_records(),
            CatalogRecord(
                product_id="p-table",
                name="Small Coffee Table",
                model_ref="model://table",
                width=0.8,
                depth=0.5,
                height=0.4,
                category="coffee_table",
                price_amount="150.00",
                currency="USD",
                keywords=("small", "coffee", "table"),
            ),
        ]
    )


def _plan(run_id: str) -> DesignPlan:
    requirements = [
        DesignRequirement(
            id=f"req-{role}",
            statement=f"Provide one {role.replace('_', ' ')}.",
            source="user_request",
            strength="hard_constraint",
            category="functional",
            verification_method="catalog_hydration",
        )
        for role in ("sofa", "coffee_table", "rug")
    ]
    return DesignPlan(
        artifact_id="plan",
        provenance=ArtifactProvenance(run_id=run_id, producer="architect", attempt=1),
        direction=DesignDirection(summary="Warm living room."),
        requirements=requirements,
        requested_product_roles=[
            {"role": role, "quantity": 1, "requirement_ids": [f"req-{role}"]}
            for role in ("sofa", "coffee_table", "rug")
        ],
    )


def _packet(plan: DesignPlan) -> CurationPacket:
    product_ids = {"sofa": "p-sofa", "coffee_table": "p-table", "rug": "p-rug"}
    return CurationPacket(
        artifact_id="packet",
        provenance=ArtifactProvenance(
            run_id=plan.provenance.run_id,
            producer="asset_curator",
            attempt=1,
            consumed_artifact_ids=[plan.artifact_id],
        ),
        candidates=[
            CurationCandidate(
                candidate_id=f"candidate-{role}",
                requested_role=role,
                product_id=product_id,
                rank=1,
                rationale="Catalog evidence.",
                requirement_ids=[f"req-{role}"],
            )
            for role, product_id in product_ids.items()
        ],
    )


def _selection(plan: DesignPlan, packet: CurationPacket) -> ProductSelection:
    return ProductSelection(
        artifact_id="selection",
        provenance=ArtifactProvenance(
            run_id=plan.provenance.run_id,
            producer="architect",
            attempt=2,
            consumed_artifact_ids=[plan.artifact_id, packet.artifact_id],
        ),
        selections=[
            ProductChoice(
                selection_id=f"selection-{candidate.requested_role}",
                product_id=candidate.product_id,
                quantity=1,
                purpose=f"{candidate.requested_role.replace('_', ' ')} function.",
                requirement_ids=candidate.requirement_ids,
                curation_candidate_id=candidate.candidate_id,
            )
            for candidate in packet.candidates
        ],
    )


class _Architect:
    def __init__(self) -> None:
        self.plan_calls = 0
        self.selection_calls = 0

    def make_plan(self, request: NewDesignHandoffRequest) -> DesignPlan:
        self.plan_calls += 1
        return _plan(request.run_id)

    def select_products(self, plan: DesignPlan, packet: CurationPacket) -> ProductSelection:
        self.selection_calls += 1
        return _selection(plan, packet)


class _Curator:
    def __init__(self, *, first_product_id: str | None = None) -> None:
        self.first_product_id = first_product_id
        self.calls = 0

    def curate(self, request: CurationRequest) -> CurationPacket:
        self.calls += 1
        packet = _packet(request.plan)
        if self.first_product_id is not None and self.calls == 1:
            sofa = packet.candidates[0].model_copy(update={"product_id": self.first_product_id})
            packet = packet.model_copy(update={"candidates": [sofa, *packet.candidates[1:]]})
        return packet


class _Planner:
    def __init__(self, *, first_sofa_position: tuple[float, float, float] | None = None) -> None:
        self.first_sofa_position = first_sofa_position
        self.new_calls = 0
        self.move_calls = 0
        self.move_requests: list[MoveLayoutRequest] = []

    def place_products(self, request: NewLayoutRequest) -> LayoutProposal:
        self.new_calls += 1
        positions = {
            "selection-sofa": self.first_sofa_position
            if self.new_calls == 1 and self.first_sofa_position is not None
            else (2.0, 2.0, 0.0),
            "selection-coffee_table": (0.5, 1.0, 0.0),
            "selection-rug": (2.0, 0.8, 0.0),
        }
        return LayoutProposal(
            artifact_id=f"layout-{self.new_calls}",
            provenance=ArtifactProvenance(
                run_id=request.run_id,
                producer="spatial_planner",
                attempt=self.new_calls,
                consumed_artifact_ids=[request.plan.artifact_id, request.selection.artifact_id],
            ),
            placements=[
                LayoutPlacement(
                    placement_id=f"placement-{fact.selection_id}",
                    selection_id=fact.selection_id,
                    position=positions[fact.selection_id],
                )
                for fact in request.products
            ],
        )

    def move_products(self, request: MoveLayoutRequest) -> LayoutProposal:
        self.move_calls += 1
        self.move_requests.append(request)
        instance = request.instances[0]
        return LayoutProposal(
            artifact_id=f"move-layout-{self.move_calls}",
            provenance=ArtifactProvenance(
                run_id=request.run_id, producer="spatial_planner", attempt=1
            ),
            placements=[
                LayoutPlacement(
                    placement_id="move",
                    existing_instance_id=instance.entity_id,
                    position=(1.4, instance.position[1], instance.position[2]),
                )
            ],
        )


def _module(
    classifications: list[Classification],
    architect: _Architect,
    curator: _Curator,
    planner: _Planner,
) -> Any:
    return build_design_conversation(
        model=ScriptedStructuredModel(classifications),
        designer=ScriptedDesigner(),
        catalog=_catalog(),
        architect=architect,
        asset_curator=curator,
        spatial_planner=planner,
    ).compile(checkpointer=InMemorySaver())


def test_living_room_specialist_workflow_returns_full_replay_verified_fe_design() -> None:
    architect, curator, planner = _Architect(), _Curator(), _Planner()
    result = cast(
        dict[str, Any],
        _module([Classification(action="new_design")], architect, curator, planner).invoke(
            {
                "message": "Design a living room with a sofa, small coffee table, and rug.",
                "baseline": studio_document(),
                "baseline_revision": 4,
            },
            config=cast(RunnableConfig, {"configurable": {"thread_id": "acceptance-room"}}),
        )["result"],
    )

    assert result["result"] == "validated_candidate"
    entities = result["design"]["entities"].values()
    assert {entity["asset_snapshot"]["category"] for entity in entities} == {
        "sofa",
        "coffee_table",
        "rug",
    }
    assert all(entity["asset_snapshot"]["model_ref"] for entity in entities)
    # Reconstruct Snapshot facts from the complete FE Design by durable product id;
    # this is the same contract available to a caller replaying asset_add operations.
    snapshots = {
        entity["asset_id"]: entity["asset_snapshot"]
        for entity in result["design"]["entities"].values()
    }
    replayed = apply_operations(
        StudioDesignDocument.model_validate(studio_document()),
        [
            TypeAdapter(StudioOperation).validate_python(operation)
            for operation in result["batch"]["operations"]
        ],
        snapshots=snapshots,
    )
    expected_design = StudioDesignDocument.model_validate(result["design"])
    assert baseline_digest(replayed) == baseline_digest(expected_design)


def test_targeted_product_and_geometry_repairs_rebuild_only_the_responsible_stage() -> None:
    architect, curator, planner = _Architect(), _Curator(first_product_id="p-broken"), _Planner(
        first_sofa_position=(3.9, 1.5, 0.0)
    )
    result = cast(
        dict[str, Any],
        _module([Classification(action="new_design")], architect, curator, planner).invoke(
            {
                "message": "Design a living room with a sofa, small coffee table, and rug.",
                "baseline": studio_document(),
                "baseline_revision": 1,
            },
            config=cast(
                RunnableConfig, {"configurable": {"thread_id": "acceptance-repairs"}}
            ),
        )["result"],
    )

    assert result["result"] == "validated_candidate"
    assert architect.plan_calls == 1
    assert curator.calls == 2
    assert planner.new_calls == 2


def test_same_thread_move_starts_at_spatial_planner_and_changes_only_named_instance() -> None:
    architect, curator, planner = _Architect(), _Curator(), _Planner()
    module = _module(
        [Classification(action="move_product_instances")], architect, curator, planner
    )
    baseline = studio_document(
        entities={
            "sofa-1": design_entity(asset_id="p-sofa", position=(2.0, 2.0, 0.0)),
            "rug-1": design_entity(
                asset_id="p-rug",
                position=(2.0, 1.0, 0.0),
                snapshot={
                    "asset_id": "p-rug", "name": "Wool Rug", "model_ref": "model://rug",
                    "width": 1.6, "depth": 1.0, "height": 0.02, "category": "rug",
                },
            ),
        }
    )
    result = cast(
        dict[str, Any],
        module.invoke(
            {"message": "Move sofa-1 60 cm left.", "baseline": baseline, "baseline_revision": 2},
            config=cast(RunnableConfig, {"configurable": {"thread_id": "acceptance-move"}}),
        )["result"],
    )

    assert result["result"] == "validated_candidate"
    assert architect.plan_calls == curator.calls == planner.new_calls == 0
    assert planner.move_calls == 1
    transforms = [op for op in result["batch"]["operations"] if op["type"] == "asset_transform"]
    assert len(transforms) == 1 and transforms[0]["entity_id"] == "sofa-1"

"""Focused Spatial Planner interfaces and graph integration."""

from __future__ import annotations

from typing import Any, cast

import pytest
from langchain_core.language_models import BaseChatModel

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
from livinit_agent.graph import build_design_conversation
from livinit_agent.spatial_planner import (
    LangChainSpatialPlanner,
    MoveLayoutRequest,
    NewLayoutRequest,
    SpatialPlanner,
    compact_room,
)
from livinit_agent.specialists import CurationRequest, NewDesignHandoffRequest

from .factories import design_entity, furnished_document, in_memory_catalog, studio_document
from .scripted_model import ScriptedDesigner, ScriptedStructuredModel


def _plan(run_id: str) -> DesignPlan:
    return DesignPlan(
        artifact_id="plan-1",
        provenance=ArtifactProvenance(run_id=run_id, producer="architect", attempt=1),
        direction=DesignDirection(summary="Warm compact room."),
        requirements=[
            DesignRequirement(
                id="req-sofa",
                statement="Provide a sofa.",
                source="user_request",
                strength="hard_constraint",
                category="functional",
                verification_method="catalog_hydration",
            )
        ],
        requested_product_roles=[
            {"role": "sofa", "quantity": 1, "requirement_ids": ["req-sofa"]}
        ],
    )


def _packet(plan: DesignPlan) -> CurationPacket:
    return CurationPacket(
        artifact_id="packet-1",
        provenance=ArtifactProvenance(
            run_id=plan.provenance.run_id,
            producer="asset_curator",
            attempt=1,
            consumed_artifact_ids=[plan.artifact_id],
        ),
        candidates=[
            CurationCandidate(
                candidate_id="candidate-sofa",
                requested_role="sofa",
                product_id="p-sofa",
                rank=1,
                rationale="Sofa result.",
                requirement_ids=["req-sofa"],
            )
        ],
    )


def _selection(plan: DesignPlan, packet: CurationPacket) -> ProductSelection:
    return ProductSelection(
        artifact_id="selection-1",
        provenance=ArtifactProvenance(
            run_id=plan.provenance.run_id,
            producer="architect",
            attempt=2,
            consumed_artifact_ids=[plan.artifact_id, packet.artifact_id],
        ),
        selections=[
            ProductChoice(
                selection_id="selection-sofa",
                product_id="p-sofa",
                quantity=1,
                purpose="Primary seating.",
                requirement_ids=["req-sofa"],
                curation_candidate_id="candidate-sofa",
            )
        ],
    )


class _Architect:
    def __init__(self) -> None:
        self.plan_calls = 0
        self.selection_calls = 0
        self._packet: CurationPacket | None = None

    def make_plan(self, request: NewDesignHandoffRequest) -> DesignPlan:
        self.plan_calls += 1
        return _plan(request.run_id)

    def select_products(self, plan: DesignPlan, packet: CurationPacket) -> ProductSelection:
        self.selection_calls += 1
        self._packet = packet
        return _selection(plan, packet)


class _Curator:
    def __init__(self) -> None:
        self.calls = 0

    def curate(self, request: CurationRequest) -> CurationPacket:
        self.calls += 1
        return _packet(request.plan)


class _Planner:
    def __init__(self, *, new_position: tuple[float, float, float] = (2.0, 1.5, 0.0)) -> None:
        self.new_position = new_position
        self.new_requests: list[NewLayoutRequest] = []
        self.move_requests: list[MoveLayoutRequest] = []

    def place_products(self, request: NewLayoutRequest) -> LayoutProposal:
        self.new_requests.append(request)
        return LayoutProposal(
            artifact_id="layout-1",
            provenance=ArtifactProvenance(
                run_id=request.run_id,
                producer="spatial_planner",
                attempt=1,
                consumed_artifact_ids=[request.plan.artifact_id, request.selection.artifact_id],
            ),
            placements=[
                LayoutPlacement(
                    placement_id="placement-sofa",
                    selection_id="selection-sofa",
                    position=self.new_position,
                )
            ],
        )

    def move_products(self, request: MoveLayoutRequest) -> LayoutProposal:
        self.move_requests.append(request)
        instance = request.instances[0]
        return LayoutProposal(
            artifact_id="move-layout-1",
            provenance=ArtifactProvenance(
                run_id=request.run_id, producer="spatial_planner", attempt=1
            ),
            placements=[
                LayoutPlacement(
                    placement_id="move-sofa",
                    existing_instance_id=instance.entity_id,
                    position=(1.5, 1.5, 0.0),
                )
            ],
        )


def _run(
    *,
    action: str,
    planner: SpatialPlanner,
    baseline: dict[str, Any],
) -> dict[str, Any]:
    module = build_design_conversation(
        model=ScriptedStructuredModel([Classification(action=action)]),
        designer=ScriptedDesigner(),
        catalog=in_memory_catalog(),
        architect=_Architect(),
        asset_curator=_Curator(),
        spatial_planner=planner,
    ).compile()
    state = module.invoke(
        {
            "message": "design a room" if action == "new_design" else "move the sofa",
            "baseline": baseline,
            "baseline_revision": 1,
        }
    )
    return cast(dict[str, Any], state["result"])


def test_new_layout_builds_a_validated_candidate_from_typed_specialist_artifacts() -> None:
    planner = _Planner()

    result = _run(action="new_design", planner=planner, baseline=studio_document())

    assert result["result"] == "validated_candidate"
    assert result["design_plan"]["direction"]["summary"] == "Warm compact room."
    assert result["product_selection"]["selections"][0]["product_id"] == "p-sofa"
    assert len(planner.new_requests) == 1
    assert planner.new_requests[0].products[0].width == 2.0


def test_invalid_spatial_proposal_becomes_a_factual_candidate_failure() -> None:
    result = _run(
        action="new_design",
        planner=_Planner(new_position=(3.9, 1.5, 0.0)),
        baseline=studio_document(),
    )

    assert result["result"] == "candidate_failed"
    assert any(issue["rule"] == "room_bounds" for issue in result["issues"])


def test_move_uses_only_the_spatial_planner() -> None:
    planner = _Planner()

    result = _run(
        action="move_product_instances",
        planner=planner,
        baseline=furnished_document(),
    )

    assert result["result"] == "validated_candidate"
    assert result["batch"]["operations"][0]["type"] == "asset_transform"
    assert len(planner.move_requests) == 1
    assert len(planner.move_requests[0].instances) == 1


def test_specialist_layout_must_record_the_plan_and_selection_it_consumed() -> None:
    class _MissingLineagePlanner(_Planner):
        def place_products(self, request: NewLayoutRequest) -> LayoutProposal:
            return LayoutProposal(
                artifact_id="layout-1",
                provenance=ArtifactProvenance(
                    run_id=request.run_id, producer="spatial_planner", attempt=1
                ),
                placements=[
                    LayoutPlacement(
                        placement_id="placement-sofa",
                        selection_id="selection-sofa",
                        position=(2.0, 1.5, 0.0),
                    )
                ],
            )

    result = _run(
        action="new_design",
        planner=_MissingLineagePlanner(),
        baseline=studio_document(),
    )

    assert result["result"] == "run_failed"
    assert result["code"] == "specialist_failed"


def test_specialist_layout_must_place_every_selected_product_instance() -> None:
    class _IncompletePlanner(_Planner):
        def place_products(self, request: NewLayoutRequest) -> LayoutProposal:
            return LayoutProposal(
                artifact_id="layout-1",
                provenance=ArtifactProvenance(
                    run_id=request.run_id,
                    producer="spatial_planner",
                    attempt=1,
                    consumed_artifact_ids=[request.plan.artifact_id, request.selection.artifact_id],
                ),
            )

    result = _run(
        action="new_design",
        planner=_IncompletePlanner(),
        baseline=studio_document(),
    )

    assert result["result"] == "run_failed"
    assert result["code"] == "specialist_failed"


def test_move_resolves_the_requested_product_instead_of_the_first_instance() -> None:
    planner = _Planner()
    baseline = studio_document(
        entities={
            "first-rug": design_entity(
                asset_id="p-rug",
                snapshot={
                    "asset_id": "p-rug",
                    "name": "Wool Rug",
                    "model_ref": "model://rug",
                    "width": 1.6,
                    "depth": 1.0,
                    "height": 0.02,
                    "category": "rug",
                },
            ),
            "requested-sofa": design_entity(asset_id="p-sofa"),
        }
    )

    result = _run(action="move_product_instances", planner=planner, baseline=baseline)

    assert result["result"] == "validated_candidate"
    assert planner.move_requests[0].instances[0].entity_id == "requested-sofa"
    assert result["batch"]["operations"][0]["entity_id"] == "requested-sofa"


def test_live_spatial_planner_passes_only_spatial_helpers_to_the_shared_agent_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, Any]] = []

    def fake_run(**kwargs: Any) -> tuple[Any, Any]:
        captured.append(kwargs)
        response_format = kwargs["response_format"]
        from livinit_agent.runtime_skills import RuntimeSkillTrace

        return (
            response_format.model_validate({"placements": []}),
            RuntimeSkillTrace(role="spatial_planner", loaded_skills=()),
        )

    monkeypatch.setattr("livinit_agent.spatial_planner.run_live_specialist", fake_run)
    document = studio_document()
    from livinit_agent.contracts.studio import StudioDesignDocument
    from livinit_agent.domain.room import NormalizedRoom

    parsed = StudioDesignDocument.model_validate(document)
    room = NormalizedRoom(
        width=4.0,
        depth=3.0,
        wall_height=2.5,
        vertices=((0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0)),
    )
    plan = _plan("run-1")
    packet = _packet(plan)
    selection = _selection(plan, packet)
    LangChainSpatialPlanner(cast(BaseChatModel, object())).place_products(
        NewLayoutRequest(
            run_id="run-1",
            plan=plan,
            selection=selection,
            products=[],
            room=compact_room(room, parsed),
        )
    )

    assert [tool.name for tool in captured[0]["tools"]] == [
        "footprint_extents",
        "valid_center_ranges",
        "doorway_clear_zones",
        "pairwise_overlap_evidence",
    ]

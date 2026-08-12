"""Bounded targeted specialist repairs and Hard Constraint decisions."""

from __future__ import annotations

from typing import Any, cast

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver

from livinit_agent.catalog import InMemoryCatalog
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
    RepairDirective,
    ReviewDecision,
    ReviewFinding,
)
from livinit_agent.graph import build_design_conversation
from livinit_agent.spatial_planner import MoveLayoutRequest, NewLayoutRequest
from livinit_agent.specialists import CurationRequest, NewDesignHandoffRequest

from .factories import catalog_records, studio_document
from .scripted_model import ScriptedDesigner, ScriptedStructuredModel


def _plan(run_id: str, *, conflict: bool = False) -> DesignPlan:
    requirements = [
        DesignRequirement(
            id="req-sofa",
            statement="Provide one sofa.",
            source="user_request",
            strength="hard_constraint",
            category="functional",
            verification_method="catalog_hydration",
        )
    ]
    if conflict:
        requirements.append(
            DesignRequirement(
                id="req-no-sofa",
                statement="Do not provide a sofa.",
                source="user_request",
                strength="hard_constraint",
                category="functional",
                verification_method="caller_decision",
            )
        )
    return DesignPlan(
        artifact_id=f"plan-{run_id}",
        provenance=ArtifactProvenance(run_id=run_id, producer="architect", attempt=1),
        direction=DesignDirection(summary="Warm room."),
        requirements=requirements,
        requested_product_roles=[
            {"role": "sofa", "quantity": 1, "requirement_ids": ["req-sofa"]}
        ],
    )


def _packet(plan: DesignPlan, product_id: str = "p-sofa") -> CurationPacket:
    return CurationPacket(
        artifact_id=f"packet-{plan.artifact_id}-{product_id}",
        provenance=ArtifactProvenance(
            run_id=plan.provenance.run_id,
            producer="asset_curator",
            attempt=1,
            consumed_artifact_ids=[plan.artifact_id],
        ),
        candidates=[
            CurationCandidate(
                candidate_id=f"candidate-{product_id}",
                requested_role="sofa",
                product_id=product_id,
                rank=1,
                rationale="Catalog result.",
                requirement_ids=["req-sofa"],
            )
        ],
    )


def _selection(plan: DesignPlan, packet: CurationPacket) -> ProductSelection:
    candidate = packet.candidates[0]
    return ProductSelection(
        artifact_id=f"selection-{packet.artifact_id}",
        provenance=ArtifactProvenance(
            run_id=plan.provenance.run_id,
            producer="architect",
            attempt=2,
            consumed_artifact_ids=[plan.artifact_id, packet.artifact_id],
        ),
        selections=[
            ProductChoice(
                selection_id="selection-sofa",
                product_id=candidate.product_id,
                quantity=1,
                purpose="Primary seating.",
                requirement_ids=["req-sofa"],
                curation_candidate_id=candidate.candidate_id,
            )
        ],
    )


class _Architect:
    def __init__(self, *, conflict: bool = False) -> None:
        self.conflict = conflict
        self.plan_calls = 0
        self.selection_calls = 0
        self.repairs: list[object] = []

    def make_plan(self, request: NewDesignHandoffRequest) -> DesignPlan:
        self.plan_calls += 1
        self.repairs.append(request.repair)
        return _plan(request.run_id, conflict=self.conflict)

    def select_products(self, plan: DesignPlan, packet: CurationPacket) -> ProductSelection:
        self.selection_calls += 1
        return _selection(plan, packet)


class _Curator:
    def __init__(self, product_ids: list[str]) -> None:
        self.product_ids = product_ids
        self.calls = 0
        self.repairs: list[object] = []

    def curate(self, request: CurationRequest) -> CurationPacket:
        self.calls += 1
        self.repairs.append(request.repair)
        return _packet(request.plan, self.product_ids.pop(0))


class _Planner:
    def __init__(self, positions: list[tuple[float, float, float]]) -> None:
        self.positions = positions
        self.calls = 0
        self.repairs: list[object] = []

    def place_products(self, request: NewLayoutRequest) -> LayoutProposal:
        self.calls += 1
        self.repairs.append(request.repair)
        return LayoutProposal(
            artifact_id=f"layout-{self.calls}",
            provenance=ArtifactProvenance(
                run_id=request.run_id,
                producer="spatial_planner",
                attempt=self.calls,
                consumed_artifact_ids=[request.plan.artifact_id, request.selection.artifact_id],
            ),
            placements=[
                LayoutPlacement(
                    placement_id=f"placement-{self.calls}",
                    selection_id="selection-sofa",
                    position=self.positions.pop(0),
                )
            ],
        )

    def move_products(self, request: MoveLayoutRequest) -> LayoutProposal:
        raise AssertionError("This test only runs new-design work.")


class _Reviewer:
    def __init__(self, decisions: list[ReviewDecision]) -> None:
        self.decisions = decisions
        self.calls = 0

    def review(self, request: Any) -> ReviewDecision:
        self.calls += 1
        decision = self.decisions.pop(0)
        return decision.model_copy(
            update={
                "provenance": decision.provenance.model_copy(
                    update={
                        "run_id": request.run_id,
                        "consumed_artifact_ids": [
                            request.plan.artifact_id,
                            request.selection.artifact_id,
                            request.layout.artifact_id,
                        ],
                    }
                )
            }
        )


def _review(outcome: str, *, owner: str | None = None) -> ReviewDecision:
    findings: list[ReviewFinding] = []
    if owner is not None:
        findings = [
            ReviewFinding(
                finding_id=f"review-{owner}",
                severity="blocking",
                basis="product_purpose_mismatch",
                requirement_id="req-sofa",
                evidence=[{"source": "selection", "detail": "Purpose mismatch."}],
                repair_owner=cast(Any, owner),
                message="Repair the selected Product evidence.",
            )
        ]
    return ReviewDecision(
        artifact_id=f"decision-{outcome}-{owner or 'none'}",
        provenance=ArtifactProvenance(
            run_id="placeholder", producer="design_reviewer", attempt=1
        ),
        outcome=cast(Any, outcome),
        findings=findings,
    )


def _run(
    *,
    architect: _Architect,
    curator: _Curator,
    planner: _Planner,
    reviewer: _Reviewer | None = None,
    decision_response: dict[str, str] | None = None,
    catalog: InMemoryCatalog | None = None,
) -> dict[str, Any]:
    module = build_design_conversation(
        model=ScriptedStructuredModel([Classification(action="new_design")]),
        designer=ScriptedDesigner(),
        catalog=catalog or InMemoryCatalog(catalog_records()),
        architect=architect,
        asset_curator=curator,
        spatial_planner=planner,
        design_reviewer=reviewer,
    ).compile()
    payload: dict[str, Any] = {
        "message": "design a sofa room",
        "baseline": studio_document(),
        "baseline_revision": 3,
    }
    if decision_response is not None:
        payload["decision_response"] = decision_response
    return cast(dict[str, Any], module.invoke(payload)["result"])


def test_catalog_eligibility_retries_curator_without_rerunning_architect() -> None:
    architect = _Architect()
    curator = _Curator(["p-broken", "p-sofa"])
    planner = _Planner([(2.0, 1.5, 0.0)])

    result = _run(architect=architect, curator=curator, planner=planner)

    assert result["result"] == "validated_candidate"
    assert architect.plan_calls == 1
    assert curator.calls == 2
    assert curator.repairs[1] is not None
    assert planner.calls == 1
    assert planner.repairs == [None]


def test_geometry_failure_retries_only_spatial_planner() -> None:
    architect = _Architect()
    curator = _Curator(["p-sofa"])
    planner = _Planner([(3.9, 1.5, 0.0), (2.0, 1.5, 0.0)])

    result = _run(architect=architect, curator=curator, planner=planner)

    assert result["result"] == "validated_candidate"
    assert architect.plan_calls == 1
    assert curator.calls == 1
    assert planner.calls == 2
    assert curator.repairs == [None]
    assert planner.repairs[1] is not None


def test_review_route_rebuilds_from_its_owner_and_is_bounded() -> None:
    architect = _Architect()
    curator = _Curator(["p-sofa", "p-sofa"])
    planner = _Planner([(2.0, 1.5, 0.0), (2.0, 1.5, 0.0)])
    reviewer = _Reviewer([_review("repair_required", owner="asset_curator"), _review("approved")])

    result = _run(architect=architect, curator=curator, planner=planner, reviewer=reviewer)

    assert result["result"] == "validated_candidate"
    assert architect.plan_calls == 1
    assert curator.calls == 2
    assert planner.calls == 2
    assert reviewer.calls == 2
    assert curator.repairs[1] is not None
    assert planner.repairs == [None, None]


def test_repeat_owner_repair_exhausts_without_an_unbounded_loop() -> None:
    architect = _Architect()
    curator = _Curator(["p-sofa"])
    planner = _Planner([(3.9, 1.5, 0.0), (3.9, 1.5, 0.0)])

    result = _run(architect=architect, curator=curator, planner=planner)

    assert result["result"] == "candidate_failed"
    assert planner.calls == 2
    assert architect.plan_calls == 1
    assert curator.calls == 1


def test_conflicting_hard_constraints_return_stable_decision_required_without_operations() -> None:
    architect = _Architect(conflict=True)
    result = _run(
        architect=architect,
        curator=_Curator(["p-sofa"]),
        planner=_Planner([(2.0, 1.5, 0.0)]),
    )

    assert result["result"] == "decision_required"
    assert result["conflicts"][0]["requirement_ids"] == ["req-no-sofa", "req-sofa"]
    assert "batch" not in result


def test_explicit_decision_response_resumes_a_new_turn_without_pause_state() -> None:
    first = _run(
        architect=_Architect(conflict=True),
        curator=_Curator(["p-sofa"]),
        planner=_Planner([(2.0, 1.5, 0.0)]),
    )
    conflict = first["conflicts"][0]
    second = _run(
        architect=_Architect(conflict=True),
        curator=_Curator(["p-sofa"]),
        planner=_Planner([(2.0, 1.5, 0.0)]),
        decision_response={
            "conflict_id": conflict["conflict_id"],
            "choice_id": "keep:req-sofa",
        },
    )

    assert second["result"] == "validated_candidate"


def test_same_thread_does_not_reuse_a_prior_decision_response() -> None:
    """A checkpointed thread must not treat a previous choice as this turn's input."""
    module = build_design_conversation(
        model=ScriptedStructuredModel([Classification(action="new_design")] * 3),
        designer=ScriptedDesigner(),
        catalog=InMemoryCatalog(catalog_records()),
        architect=_Architect(conflict=True),
        asset_curator=_Curator(["p-sofa"]),
        spatial_planner=_Planner([(2.0, 1.5, 0.0)]),
    ).compile(checkpointer=InMemorySaver())
    config: RunnableConfig = {"configurable": {"thread_id": "repair-decision"}}
    payload: dict[str, Any] = {
        "message": "design a sofa room",
        "baseline": studio_document(),
        "baseline_revision": 3,
    }

    first = cast(dict[str, Any], module.invoke(payload, config=config)["result"])
    conflict = first["conflicts"][0]
    second = cast(
        dict[str, Any],
        module.invoke(
            {
                **payload,
                "decision_response": {
                    "conflict_id": conflict["conflict_id"],
                    "choice_id": "keep:req-sofa",
                },
            },
            config=config,
        )["result"],
    )
    third = cast(dict[str, Any], module.invoke(payload, config=config)["result"])

    assert second["result"] == "validated_candidate"
    assert third["result"] == "decision_required"
    assert third["conflicts"] == first["conflicts"]


def test_repair_directives_are_rejected_outside_their_owner_boundary() -> None:
    plan = _plan("run-1")
    curator_directive = RepairDirective(
        artifact_id="repair-curator",
        provenance=ArtifactProvenance(run_id="run-1", producer="orchestrator", attempt=1),
        owner="asset_curator",
        reason="Catalog Eligibility must be repaired.",
        evidence=[{"source": "validation_issue", "source_id": "issue-1", "summary": "broken"}],
        invalidated_artifact_types=["curation_packet", "product_selection"],
    )

    with pytest.raises(ValueError, match="responsible owner"):
        NewDesignHandoffRequest(
            run_id="run-1",
            message="design a sofa room",
            room_summary="a room",
            repair=curator_directive,
        )

    with pytest.raises(ValueError, match="responsible owner"):
        NewLayoutRequest(
            run_id="run-1",
            plan=plan,
            selection=_selection(plan, _packet(plan)),
            room={"width": 4.0, "depth": 3.0},
            repair=curator_directive,
        )

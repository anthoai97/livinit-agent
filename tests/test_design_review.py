"""Evidence-bound Design Review authority and graph integration."""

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
    ReviewDecision,
)
from livinit_agent.design_reviewer import (
    DesignReviewRequest,
    LangChainDesignReviewer,
    ReviewDecisionDraft,
    decision_from_draft,
)
from livinit_agent.graph import build_design_conversation
from livinit_agent.spatial_planner import MoveLayoutRequest, NewLayoutRequest
from livinit_agent.specialists import CurationRequest, NewDesignHandoffRequest

from .factories import furnished_document, in_memory_catalog, studio_document
from .scripted_model import ScriptedDesigner, ScriptedStructuredModel


def _plan(run_id: str) -> DesignPlan:
    return DesignPlan(
        artifact_id="plan-1",
        provenance=ArtifactProvenance(run_id=run_id, producer="architect", attempt=1),
        direction=DesignDirection(summary="Warm compact room."),
        requirements=[
            DesignRequirement(
                id="req-sofa",
                statement="Provide sofa seating.",
                source="user_request",
                strength="hard_constraint",
                category="functional",
                verification_method="design_review",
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
                rationale="Matches seating.",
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
    def make_plan(self, request: NewDesignHandoffRequest) -> DesignPlan:
        return _plan(request.run_id)

    def select_products(self, plan: DesignPlan, packet: CurationPacket) -> ProductSelection:
        return _selection(plan, packet)


class _Curator:
    def curate(self, request: CurationRequest) -> CurationPacket:
        return _packet(request.plan)


class _Planner:
    def __init__(self) -> None:
        self.move_calls = 0

    def place_products(self, request: NewLayoutRequest) -> LayoutProposal:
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
                    placement_id="place-sofa",
                    selection_id="selection-sofa",
                    position=(2.0, 1.5, 0.0),
                )
            ],
        )

    def move_products(self, request: MoveLayoutRequest) -> LayoutProposal:
        self.move_calls += 1
        return LayoutProposal(
            artifact_id="move-layout",
            provenance=ArtifactProvenance(
                run_id=request.run_id, producer="spatial_planner", attempt=1
            ),
            placements=[
                LayoutPlacement(
                    placement_id="move-sofa",
                    existing_instance_id=request.instances[0].entity_id,
                    position=(1.5, 1.5, 0.0),
                )
            ],
        )


class _Reviewer:
    def __init__(self, decision: ReviewDecision) -> None:
        self._decision = decision
        self.requests: list[DesignReviewRequest] = []

    def review(self, request: DesignReviewRequest) -> ReviewDecision:
        self.requests.append(request)
        return self._decision.model_copy(
            update={
                "provenance": self._decision.provenance.model_copy(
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


def _decision(
    outcome: str,
    findings: list[dict[str, Any]] | None = None,
) -> ReviewDecision:
    return ReviewDecision(
        artifact_id="review-1",
        provenance=ArtifactProvenance(run_id="placeholder", producer="design_reviewer", attempt=1),
        outcome=cast(Any, outcome),
        findings=findings or [],
    )


def _run(
    *,
    action: str,
    reviewer: _Reviewer,
) -> tuple[dict[str, Any], _Planner]:
    planner = _Planner()
    module = build_design_conversation(
        model=ScriptedStructuredModel([Classification(action=action)]),
        designer=ScriptedDesigner(),
        catalog=in_memory_catalog(),
        architect=_Architect(),
        asset_curator=_Curator(),
        spatial_planner=planner,
        design_reviewer=reviewer,
    ).compile()
    state = module.invoke(
        {
            "message": "design a sofa room" if action == "new_design" else "move the sofa",
            "baseline": studio_document() if action == "new_design" else furnished_document(),
            "baseline_revision": 1,
        }
    )
    return cast(dict[str, Any], state["result"]), planner


def test_reviewer_three_outcomes_are_preserved_after_validation() -> None:
    approved, _ = _run(action="new_design", reviewer=_Reviewer(_decision("approved")))
    advice, _ = _run(
        action="new_design",
        reviewer=_Reviewer(
            _decision(
                "approved_with_advice",
                [
                    {
                        "finding_id": "advice-1",
                        "severity": "advisory",
                        "basis": "aesthetic_observation",
                        "message": "Consider a warmer accent.",
                    }
                ],
            )
        ),
    )
    repair, _ = _run(
        action="new_design",
        reviewer=_Reviewer(
            _decision(
                "repair_required",
                [
                    {
                        "finding_id": "purpose-1",
                        "severity": "blocking",
                        "basis": "product_purpose_mismatch",
                        "requirement_id": "req-sofa",
                        "evidence": [{"source": "selection", "detail": "Purpose is unsuitable."}],
                        "repair_owner": "asset_curator",
                        "message": "The selected Product does not serve seating.",
                    }
                ],
            )
        ),
    )

    assert approved["result"] == "validated_candidate"
    assert approved["review"]["outcome"] == "approved"
    assert advice["result"] == "validated_candidate"
    assert advice["review"]["outcome"] == "approved_with_advice"
    assert repair["result"] == "candidate_failed"
    assert repair["review"]["outcome"] == "repair_required"


def test_factually_invalid_candidate_never_reaches_the_reviewer() -> None:
    reviewer = _Reviewer(_decision("approved"))
    planner = _Planner()

    class _InvalidPlanner(_Planner):
        def place_products(self, request: NewLayoutRequest) -> LayoutProposal:
            layout = super().place_products(request)
            return layout.model_copy(
                update={
                    "placements": [
                        layout.placements[0].model_copy(update={"position": (3.9, 1.5, 0.0)})
                    ]
                }
            )

    module = build_design_conversation(
        model=ScriptedStructuredModel([Classification(action="new_design")]),
        designer=ScriptedDesigner(),
        catalog=in_memory_catalog(),
        architect=_Architect(),
        asset_curator=_Curator(),
        spatial_planner=_InvalidPlanner(),
        design_reviewer=reviewer,
    ).compile()
    result = module.invoke(
        {"message": "design sofa", "baseline": studio_document(), "baseline_revision": 1}
    )["result"]

    assert result["result"] == "candidate_failed"
    assert reviewer.requests == []
    assert planner.move_calls == 0


def test_ordinary_move_bypasses_design_review() -> None:
    reviewer = _Reviewer(_decision("approved"))

    result, planner = _run(action="move_product_instances", reviewer=reviewer)

    assert result["result"] == "validated_candidate"
    assert planner.move_calls == 1
    assert reviewer.requests == []


def test_unsupported_aesthetic_blocking_request_is_downgraded_to_advice() -> None:
    request = DesignReviewRequest(
        run_id="run-1",
        plan=_plan("run-1"),
        selection=_selection(_plan("run-1"), _packet(_plan("run-1"))),
        layout=LayoutProposal(
            artifact_id="layout-1",
            provenance=ArtifactProvenance(run_id="run-1", producer="spatial_planner", attempt=1),
        ),
    )
    decision = decision_from_draft(
        request,
        ReviewDecisionDraft(
            outcome="repair_required",
            findings=[
                {
                    "severity": "blocking",
                    "basis": "aesthetic_observation",
                    "message": "The room does not feel elegant.",
                }
            ],
        ),
    )

    assert decision.outcome == "approved_with_advice"
    assert decision.findings[0].severity == "advisory"


def test_review_decision_must_record_the_artifacts_it_reviewed() -> None:
    class _MissingLineageReviewer(_Reviewer):
        def review(self, request: DesignReviewRequest) -> ReviewDecision:
            decision = super().review(request)
            return decision.model_copy(
                update={
                    "provenance": decision.provenance.model_copy(
                        update={"consumed_artifact_ids": []}
                    )
                }
            )

    result, _ = _run(
        action="new_design",
        reviewer=_MissingLineageReviewer(_decision("approved")),
    )

    assert result["result"] == "run_failed"
    assert result["code"] == "design_reviewer_failed"


def test_reviewer_cannot_relabel_a_soft_requirement_as_a_hard_constraint() -> None:
    class _SoftRequirementArchitect(_Architect):
        def make_plan(self, request: NewDesignHandoffRequest) -> DesignPlan:
            plan = super().make_plan(request)
            return plan.model_copy(
                update={
                    "requirements": [
                        plan.requirements[0].model_copy(update={"strength": "soft_preference"})
                    ]
                }
            )

    reviewer = _Reviewer(
        _decision(
            "repair_required",
            [
                {
                    "finding_id": "mislabelled-hard-constraint",
                    "severity": "blocking",
                    "basis": "hard_constraint",
                    "requirement_id": "req-sofa",
                    "evidence": [{"source": "brief", "detail": "Aesthetic preference."}],
                    "repair_owner": "architect",
                    "message": "Treat this preference as mandatory.",
                }
            ],
        )
    )
    planner = _Planner()
    module = build_design_conversation(
        model=ScriptedStructuredModel([Classification(action="new_design")]),
        designer=ScriptedDesigner(),
        catalog=in_memory_catalog(),
        architect=_SoftRequirementArchitect(),
        asset_curator=_Curator(),
        spatial_planner=planner,
        design_reviewer=reviewer,
    ).compile()

    result = module.invoke(
        {"message": "design sofa", "baseline": studio_document(), "baseline_revision": 1}
    )["result"]

    assert result["result"] == "run_failed"
    assert result["code"] == "design_reviewer_failed"


def test_live_reviewer_receives_no_tools_except_its_role_skill_loader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, Any]] = []

    def fake_run(**kwargs: Any) -> tuple[Any, Any]:
        captured.append(kwargs)
        from livinit_agent.runtime_skills import RuntimeSkillTrace

        return (
            ReviewDecisionDraft(outcome="approved"),
            RuntimeSkillTrace(role="design_reviewer", loaded_skills=()),
        )

    monkeypatch.setattr("livinit_agent.design_reviewer.run_live_specialist", fake_run)
    request = DesignReviewRequest(
        run_id="run-1",
        plan=_plan("run-1"),
        selection=_selection(_plan("run-1"), _packet(_plan("run-1"))),
        layout=LayoutProposal(
            artifact_id="layout-1",
            provenance=ArtifactProvenance(run_id="run-1", producer="spatial_planner", attempt=1),
        ),
    )

    LangChainDesignReviewer(cast(BaseChatModel, object())).review(request)

    assert "tools" not in captured[0]

"""Specialist handoff and `design-run-result.v1` contract invariants."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from pydantic import TypeAdapter, ValidationError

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
from livinit_agent.contracts.io import (
    CallerInput,
    CandidateSummary,
    DecisionRequired,
    KnownCost,
    ProposedOperationBatch,
    TerminalResult,
    ValidatedCandidate,
    ValidationReport,
    canonical_terminal_result,
)
from livinit_agent.contracts.operations import AssetTransformOperation

from .factories import furnished_document, studio_document

_RESULTS: TypeAdapter[Any] = TypeAdapter(TerminalResult)
_RESULT_SCHEMA_PATH = (
    Path(__file__).resolve().parents[1] / "docs/contracts/design-run-result.v1.schema.json"
)


def test_generated_fe_result_schema_matches_the_executable_contract() -> None:
    assert json.loads(_RESULT_SCHEMA_PATH.read_text()) == _RESULTS.json_schema()


def test_canonical_terminal_result_has_one_stable_fe_serialization() -> None:
    payload = _validated_candidate().model_dump(mode="json")

    normalized, serialized = canonical_terminal_result(payload)

    assert json.loads(serialized) == normalized == payload
    assert serialized == canonical_terminal_result(payload)[1]


def _provenance() -> ArtifactProvenance:
    return ArtifactProvenance(run_id="run-1", producer="architect", attempt=1)


def _requirement() -> DesignRequirement:
    return DesignRequirement(
        id="req-seating",
        statement="Provide comfortable seating for two people.",
        source="user_request",
        strength="hard_constraint",
        category="functional",
        verification_method="design_review",
    )


def _plan() -> DesignPlan:
    return DesignPlan(
        artifact_id="plan-1",
        provenance=_provenance(),
        direction=DesignDirection(summary="Warm, compact living room."),
        requirements=[_requirement()],
    )


def _selection() -> ProductSelection:
    return ProductSelection(
        artifact_id="selection-1",
        provenance=_provenance(),
        selections=[
            ProductChoice(
                selection_id="selection-sofa",
                product_id="p-sofa",
                quantity=1,
                purpose="Primary seating for two.",
                requirement_ids=["req-seating"],
                curation_candidate_id="candidate-sofa",
            )
        ],
    )


def _review() -> ReviewDecision:
    return ReviewDecision(
        artifact_id="review-1",
        provenance=ArtifactProvenance(run_id="run-1", producer="design_reviewer", attempt=1),
        outcome="approved",
    )


def _validated_candidate() -> ValidatedCandidate:
    return ValidatedCandidate(
        root_action="new_design",
        base_revision=4,
        design=furnished_document(),
        batch=ProposedOperationBatch(
            id="batch-1",
            base_revision=4,
            operations=[
                AssetTransformOperation(
                    id="op-1", entity_id="ent-1", position=(1.5, 1.5, 0.0)
                )
            ],
        ),
        replay_verified=True,
        design_plan=_plan(),
        product_selection=_selection(),
        report=ValidationReport(status="pass", checks=["bounds"]),
        review=_review(),
        summary=CandidateSummary(text="A compact living room."),
        known_cost=KnownCost(amount=Decimal("499.00")),
        preview={"status": "ok", "image_ref": "data:image/svg+xml;base64,abc"},
        message="Design ready.",
    )


@pytest.mark.parametrize(
    "artifact",
    [
        _plan(),
        CurationPacket(
            artifact_id="packet-1",
            provenance=ArtifactProvenance(run_id="run-1", producer="asset_curator", attempt=1),
            candidates=[
                CurationCandidate(
                    candidate_id="candidate-sofa",
                    requested_role="sofa",
                    product_id="p-sofa",
                    rank=1,
                    rationale="Meets the compact seating requirement.",
                    requirement_ids=["req-seating"],
                )
            ],
        ),
        _selection(),
        LayoutProposal(
            artifact_id="layout-1",
            provenance=ArtifactProvenance(run_id="run-1", producer="spatial_planner", attempt=1),
            placements=[
                LayoutPlacement(
                    placement_id="placement-sofa",
                    selection_id="selection-sofa",
                    instance_index=0,
                    position=(1.5, 1.5, 0.0),
                )
            ],
        ),
        _review(),
        RepairDirective(
            artifact_id="repair-1",
            provenance=ArtifactProvenance(run_id="run-1", producer="orchestrator", attempt=1),
            owner="architect",
            reason="A hard requirement is not covered.",
            evidence=[
                {"source": "validation_issue", "source_id": "issue-1", "summary": "Missing sofa."}
            ],
        ),
    ],
)
def test_every_specialist_handoff_rejects_unknown_fields(artifact: Any) -> None:
    payload = artifact.model_dump(mode="json")
    payload["unrecognized"] = True

    with pytest.raises(ValidationError):
        type(artifact).model_validate(payload)


def test_design_plan_cannot_carry_catalog_product_ids_or_coordinates() -> None:
    payload = _plan().model_dump(mode="json")
    payload["product_id"] = "p-sofa"
    payload["position"] = [1.0, 1.0, 0.0]

    with pytest.raises(ValidationError):
        DesignPlan.model_validate(payload)


def test_handoff_role_and_hydration_authority_are_explicit() -> None:
    plan_payload = _plan().model_dump(mode="json")
    plan_payload["provenance"]["producer"] = "asset_curator"
    with pytest.raises(ValidationError):
        DesignPlan.model_validate(plan_payload)

    snapshot_payload = _selection().model_dump(mode="json")
    snapshot_payload["hydrated_snapshots"] = {
        "p-sofa": {
            "asset_id": "p-sofa",
            "name": "Two-Seat Sofa",
            "model_ref": "model://sofa",
            "width": 2.0,
            "depth": 0.9,
            "height": 0.8,
        }
    }
    with pytest.raises(ValidationError):
        ProductSelection.model_validate(snapshot_payload)


@pytest.mark.parametrize(
    "changes",
    [
        {"requirement_id": None},
        {"evidence": []},
        {"repair_owner": None},
    ],
)
def test_blocking_review_finding_requires_requirement_evidence_and_owner(
    changes: dict[str, object],
) -> None:
    payload: dict[str, object] = {
        "finding_id": "finding-1",
        "severity": "blocking",
        "basis": "design_requirement",
        "requirement_id": "req-seating",
        "evidence": [{"source": "candidate", "detail": "No selected sofa covers req-seating."}],
        "repair_owner": "architect",
        "message": "The seating requirement is not covered.",
    }
    payload.update(changes)

    with pytest.raises(ValidationError):
        ReviewFinding.model_validate(payload)


def test_decision_required_is_a_batch_free_terminal_result_with_explicit_choices() -> None:
    result = DecisionRequired(
        root_action="new_design",
        base_revision=4,
        safe_design=studio_document(),
        conflicts=[
            {
                "conflict_id": "conflict-budget-size",
                "requirement_ids": ["req-small", "req-seating"],
                "message": "The room cannot accommodate both hard constraints.",
                "choices": [
                    {
                        "choice_id": "keep-size",
                        "label": "Keep the size limit",
                        "trade_off": "Relax the seating capacity requirement.",
                    },
                    {
                        "choice_id": "keep-seating",
                        "label": "Keep seating capacity",
                        "trade_off": "Relax the size limit.",
                    },
                ],
            }
        ],
        message="Choose which hard constraint to relax.",
    )
    payload = _RESULTS.dump_python(result, mode="json")
    reparsed = _RESULTS.validate_python(payload)

    assert isinstance(reparsed, DecisionRequired)
    assert "batch" not in payload
    assert reparsed.conflicts[0].requirement_ids == ["req-small", "req-seating"]

    payload["batch"] = {"id": "forbidden", "base_revision": 4, "operations": []}
    with pytest.raises(ValidationError):
        _RESULTS.validate_python(payload)

    duplicate_requirement_payload = result.model_dump(mode="json")
    duplicate_requirement_payload["conflicts"][0]["requirement_ids"] = [
        "req-small",
        "req-small",
    ]
    with pytest.raises(ValidationError):
        DecisionRequired.model_validate(duplicate_requirement_payload)


def test_caller_accepts_a_structured_decision_response() -> None:
    turn = CallerInput.model_validate(
        {
            "message": "Keep the seating capacity.",
            "baseline": studio_document(),
            "baseline_revision": 4,
            "decision_response": {
                "conflict_id": "conflict-budget-size",
                "choice_id": "keep-seating",
            },
        }
    )

    assert turn.decision_response is not None
    assert turn.decision_response.choice_id == "keep-seating"


def test_validated_candidate_requires_verified_design_batch_validation_and_review() -> None:
    result = _validated_candidate()
    assert result.schema_version == "design-run-result.v1"
    assert result.design.schema_version == "studio-design.v2"

    payload = result.model_dump(mode="json")
    for required_field in ("design", "batch", "replay_verified", "report", "review"):
        invalid = dict(payload)
        invalid.pop(required_field)
        with pytest.raises(ValidationError):
            ValidatedCandidate.model_validate(invalid)


def test_validated_candidate_rejects_failing_validation_or_unverified_replay() -> None:
    payload = _validated_candidate().model_dump(mode="json")
    payload["report"]["status"] = "fail"
    with pytest.raises(ValidationError):
        ValidatedCandidate.model_validate(payload)

    payload = _validated_candidate().model_dump(mode="json")
    payload["replay_verified"] = False
    with pytest.raises(ValidationError):
        ValidatedCandidate.model_validate(payload)

"""Issue 04: factual Validation of a move Candidate."""

from __future__ import annotations

from typing import Any

from livinit_agent.contracts.studio import RoomGeometry, StudioDesignDocument
from livinit_agent.designer import MoveProposal, MoveTarget
from livinit_agent.domain.candidate import build_move_candidate
from livinit_agent.domain.room import NormalizedRoom, normalize_room
from livinit_agent.domain.validation import known_cost, validate_move

from .factories import asset_snapshot, design_entity, door, rectangular_geometry, studio_document


def _rug_snapshot() -> dict[str, Any]:
    return {**asset_snapshot(asset_id="rug-1"), "category": "rug", "width": 1.5, "depth": 1.0}


def _doc(entities: dict[str, Any], geometry: dict[str, Any] | None = None) -> StudioDesignDocument:
    return StudioDesignDocument.model_validate(
        studio_document(entities=entities, geometry=geometry)
    )


def _room(document: StudioDesignDocument) -> NormalizedRoom:
    room = normalize_room(document.room.geometry)
    assert isinstance(room, NormalizedRoom)
    return room


def _validate(baseline: StudioDesignDocument, proposal: MoveProposal) -> Any:
    candidate = build_move_candidate(baseline, proposal)
    return validate_move(baseline, candidate, proposal, _room(baseline))


def test_valid_move_passes() -> None:
    baseline = _doc({"ent-1": design_entity(position=(2.0, 1.5, 0.0))})
    report = _validate(
        baseline, MoveProposal(targets=[MoveTarget(entity_id="ent-1", position=(1.5, 1.5, 0.0))])
    )
    assert report.status == "pass"


def test_out_of_bounds_move_fails_room_bounds() -> None:
    baseline = _doc({"ent-1": design_entity(position=(2.0, 1.5, 0.0))})
    report = _validate(
        baseline, MoveProposal(targets=[MoveTarget(entity_id="ent-1", position=(3.9, 1.5, 0.0))])
    )
    assert report.status == "fail"
    assert any(issue.rule == "room_bounds" for issue in report.issues)


def test_unknown_target_fails() -> None:
    baseline = _doc({"ent-1": design_entity()})
    report = _validate(
        baseline, MoveProposal(targets=[MoveTarget(entity_id="ghost", position=(1.0, 1.0, 0.0))])
    )
    assert report.status == "fail"
    assert any(issue.rule == "unknown_target" for issue in report.issues)


def test_two_solids_colliding_fails_product_collision() -> None:
    baseline = _doc(
        {
            "a": design_entity(position=(1.0, 1.5, 0.0)),
            "b": design_entity(position=(3.0, 1.5, 0.0)),
        }
    )
    # Move b on top of a.
    report = _validate(
        baseline, MoveProposal(targets=[MoveTarget(entity_id="b", position=(1.0, 1.5, 0.0))])
    )
    assert report.status == "fail"
    assert any(issue.rule == "product_collision" for issue in report.issues)


def test_surface_covering_may_overlap_a_solid() -> None:
    baseline = _doc(
        {
            "sofa": design_entity(position=(2.0, 1.5, 0.0)),
            "rug": design_entity(position=(3.0, 1.5, 0.0), snapshot=_rug_snapshot()),
        }
    )
    # Slide the rug under the sofa: overlap allowed for surface coverings.
    report = _validate(
        baseline, MoveProposal(targets=[MoveTarget(entity_id="rug", position=(2.0, 1.5, 0.0))])
    )
    assert report.status == "pass"


def test_solid_blocking_a_door_fails_door_clearance() -> None:
    geometry = rectangular_geometry(doors=[door(center=(2.0, 0.0), width=0.9)])
    baseline = _doc({"ent-1": design_entity(position=(2.0, 2.5, 0.0))}, geometry=geometry)
    # Move the sofa into the doorway clear zone (y in [0, 0.6]).
    report = _validate(
        baseline, MoveProposal(targets=[MoveTarget(entity_id="ent-1", position=(2.0, 0.3, 0.0))])
    )
    assert report.status == "fail"
    assert any(issue.rule == "door_clearance" for issue in report.issues)


def test_non_positive_scale_fails_numeric_transform() -> None:
    baseline = _doc({"ent-1": design_entity(position=(2.0, 1.5, 0.0))})
    report = _validate(
        baseline, MoveProposal(targets=[MoveTarget(entity_id="ent-1", scale=(0.0, 1.0, 1.0))])
    )
    assert report.status == "fail"
    assert any(issue.rule == "numeric_transform" for issue in report.issues)


def test_non_finite_position_fails_numeric_transform() -> None:
    baseline = _doc({"ent-1": design_entity(position=(2.0, 1.5, 0.0))})
    report = _validate(
        baseline,
        MoveProposal(targets=[MoveTarget(entity_id="ent-1", position=(float("nan"), 1.5, 0.0))]),
    )
    assert report.status == "fail"
    assert any(issue.rule == "numeric_transform" for issue in report.issues)


def test_numeric_transform_issue_short_circuits_geometry() -> None:
    # A non-positive scale is checked before footprint geometry, so an otherwise
    # out-of-bounds placement never reaches the room-bounds check.
    baseline = _doc({"ent-1": design_entity(position=(2.0, 1.5, 0.0))})
    report = _validate(
        baseline,
        MoveProposal(
            targets=[
                MoveTarget(entity_id="ent-1", position=(99.0, 1.5, 0.0), scale=(0.0, 1.0, 1.0))
            ]
        ),
    )
    assert report.status == "fail"
    rules = {issue.rule for issue in report.issues}
    assert "numeric_transform" in rules
    assert "room_bounds" not in rules


def test_known_cost_sums_prices() -> None:
    baseline = _doc({"ent-1": design_entity()})  # price 499.00
    cost = known_cost(baseline)
    assert str(cost.amount) == "499.00"
    assert cost.incomplete is False


def test_geometry_helper_room_is_typed() -> None:
    # Sanity: RoomGeometry construction stays valid for the fixtures used above.
    assert isinstance(RoomGeometry.model_validate(rectangular_geometry()), RoomGeometry)

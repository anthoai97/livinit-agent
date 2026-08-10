"""Issue 06: deterministic new-Design construction, validation, diff, and replay."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from livinit_agent.contracts.operations import AssetAddOperation, StudioStatePatchOperation
from livinit_agent.contracts.studio import AssetSnapshot, StudioDesignDocument
from livinit_agent.designer import NewDesignProposal, Placement, SelectedProduct
from livinit_agent.domain.candidate import build_new_design_candidate
from livinit_agent.domain.diff import apply_operations, diff_new_design_operations
from livinit_agent.domain.digest import baseline_digest
from livinit_agent.domain.hydration import hydrate_selected
from livinit_agent.domain.room import NormalizedRoom, normalize_room
from livinit_agent.domain.validation import known_cost, validate_new_design

from .factories import door, in_memory_catalog, rectangular_geometry, studio_document


def _baseline(geometry: dict[str, Any] | None = None) -> StudioDesignDocument:
    return StudioDesignDocument.model_validate(studio_document(geometry=geometry))


def _room(document: StudioDesignDocument) -> NormalizedRoom:
    room = normalize_room(document.room.geometry)
    assert isinstance(room, NormalizedRoom)
    return room


def _snapshots(product_ids: list[str]) -> dict[str, AssetSnapshot]:
    return hydrate_selected(in_memory_catalog(), product_ids).snapshots


def _sofa_proposal(position: tuple[float, float, float] = (2.0, 1.5, 0.0)) -> NewDesignProposal:
    return NewDesignProposal(
        design_direction="cosy reading corner",
        selections=[
            SelectedProduct(
                product_id="p-sofa",
                quantity=1,
                purpose="seating",
                placements=[Placement(position=position)],
            )
        ],
    )


# --- Candidate construction -------------------------------------------------------


def test_construction_mints_one_instance_per_placement_with_hydrated_snapshot() -> None:
    baseline = _baseline()
    proposal = NewDesignProposal(
        design_direction="dining",
        selections=[
            SelectedProduct(
                product_id="p-sofa",
                quantity=2,
                purpose="seating",
                placements=[
                    Placement(position=(1.0, 1.0, 0.0)),
                    Placement(position=(3.0, 2.0, 0.0)),
                ],
            )
        ],
    )
    candidate = build_new_design_candidate(
        baseline, proposal, _snapshots(["p-sofa"]), brief="make it cosy"
    )
    assert len(candidate.entities) == 2
    ids = list(candidate.entities)
    assert ids[0] != ids[1]  # authoritative, distinct instance ids
    for entity in candidate.entities.values():
        assert entity.asset_id == "p-sofa"
        assert entity.asset_snapshot.model_ref == "model://sofa"
    assert candidate.studio_state.prompt == "make it cosy"


# --- Validation -------------------------------------------------------------------


def test_valid_new_design_passes() -> None:
    baseline = _baseline()
    proposal = _sofa_proposal()
    candidate = build_new_design_candidate(baseline, proposal, _snapshots(["p-sofa"]), brief="hi")
    report = validate_new_design(baseline, candidate, proposal, _room(baseline))
    assert report.status == "pass"


def test_empty_selection_fails_completeness() -> None:
    baseline = _baseline()
    proposal = NewDesignProposal(design_direction="empty")
    candidate = build_new_design_candidate(baseline, proposal, {}, brief="hi")
    report = validate_new_design(baseline, candidate, proposal, _room(baseline))
    assert report.status == "fail"
    assert any(issue.rule == "completeness" for issue in report.issues)


def test_quantity_placement_mismatch_fails_completeness() -> None:
    baseline = _baseline()
    proposal = NewDesignProposal(
        design_direction="x",
        selections=[
            SelectedProduct(
                product_id="p-sofa",
                quantity=2,
                purpose="seating",
                placements=[Placement(position=(2.0, 1.5, 0.0))],  # only one placement
            )
        ],
    )
    candidate = build_new_design_candidate(baseline, proposal, _snapshots(["p-sofa"]), brief="hi")
    report = validate_new_design(baseline, candidate, proposal, _room(baseline))
    assert report.status == "fail"
    assert any(issue.rule == "completeness" for issue in report.issues)


def test_colliding_placements_fail_product_collision() -> None:
    baseline = _baseline()
    proposal = NewDesignProposal(
        design_direction="x",
        selections=[
            SelectedProduct(
                product_id="p-sofa",
                quantity=2,
                purpose="seating",
                placements=[
                    Placement(position=(2.0, 1.5, 0.0)),
                    Placement(position=(2.0, 1.5, 0.0)),  # stacked on the first
                ],
            )
        ],
    )
    candidate = build_new_design_candidate(baseline, proposal, _snapshots(["p-sofa"]), brief="hi")
    report = validate_new_design(baseline, candidate, proposal, _room(baseline))
    assert report.status == "fail"
    assert any(issue.rule == "product_collision" for issue in report.issues)


def test_out_of_bounds_placement_fails_room_bounds() -> None:
    baseline = _baseline()
    proposal = _sofa_proposal(position=(3.9, 1.5, 0.0))  # sofa is 2m wide -> extends past 4m
    candidate = build_new_design_candidate(baseline, proposal, _snapshots(["p-sofa"]), brief="hi")
    report = validate_new_design(baseline, candidate, proposal, _room(baseline))
    assert report.status == "fail"
    assert any(issue.rule == "room_bounds" for issue in report.issues)


def test_over_budget_fails_budget() -> None:
    baseline = _baseline()
    proposal = _sofa_proposal()  # sofa is 499 USD
    candidate = build_new_design_candidate(baseline, proposal, _snapshots(["p-sofa"]), brief="hi")
    report = validate_new_design(
        baseline, candidate, proposal, _room(baseline), max_budget_usd=Decimal("300")
    )
    assert report.status == "fail"
    assert any(issue.rule == "budget" for issue in report.issues)


def test_within_budget_passes() -> None:
    baseline = _baseline()
    proposal = _sofa_proposal()
    candidate = build_new_design_candidate(baseline, proposal, _snapshots(["p-sofa"]), brief="hi")
    report = validate_new_design(
        baseline, candidate, proposal, _room(baseline), max_budget_usd=Decimal("600")
    )
    assert report.status == "pass"


def test_unknown_price_without_maximum_is_non_blocking() -> None:
    baseline = _baseline()
    proposal = _sofa_proposal()
    snapshots = _snapshots(["p-sofa"])
    snapshots["p-sofa"] = snapshots["p-sofa"].model_copy(update={"price_amount": None})
    candidate = build_new_design_candidate(baseline, proposal, snapshots, brief="hi")
    report = validate_new_design(baseline, candidate, proposal, _room(baseline))
    assert report.status == "pass"  # no maximum -> incomplete cost is non-blocking
    assert known_cost(candidate).incomplete is True


def test_missing_price_with_maximum_fails_budget() -> None:
    baseline = _baseline()
    proposal = _sofa_proposal()
    snapshots = _snapshots(["p-sofa"])
    snapshots["p-sofa"] = snapshots["p-sofa"].model_copy(update={"price_amount": None})
    candidate = build_new_design_candidate(baseline, proposal, snapshots, brief="hi")
    report = validate_new_design(
        baseline, candidate, proposal, _room(baseline), max_budget_usd=Decimal("600")
    )
    assert report.status == "fail"
    assert any(issue.rule == "budget" for issue in report.issues)


# --- Diff + replay ----------------------------------------------------------------


def test_diff_emits_asset_add_per_instance_plus_studio_state_patch() -> None:
    baseline = _baseline()
    proposal = _sofa_proposal()
    snapshots = _snapshots(["p-sofa"])
    candidate = build_new_design_candidate(baseline, proposal, snapshots, brief="a cosy room")
    operations = diff_new_design_operations(baseline, candidate)
    adds = [op for op in operations if isinstance(op, AssetAddOperation)]
    patches = [op for op in operations if isinstance(op, StudioStatePatchOperation)]
    assert len(adds) == 1
    assert adds[0].asset_id == "p-sofa"
    assert len(patches) == 1
    assert patches[0].patch.prompt == "a cosy room"


def test_replay_reproduces_the_candidate() -> None:
    baseline = _baseline()
    proposal = _sofa_proposal()
    snapshots = _snapshots(["p-sofa"])
    candidate = build_new_design_candidate(baseline, proposal, snapshots, brief="a cosy room")
    operations = diff_new_design_operations(baseline, candidate)
    replayed = apply_operations(baseline, operations, snapshots=snapshots)
    assert baseline_digest(replayed) == baseline_digest(candidate)


def test_asset_add_replay_requires_snapshots() -> None:
    baseline = _baseline()
    proposal = _sofa_proposal()
    snapshots = _snapshots(["p-sofa"])
    candidate = build_new_design_candidate(baseline, proposal, snapshots, brief="hi")
    operations = diff_new_design_operations(baseline, candidate)
    from livinit_agent.domain.diff import UnsupportedOperationError

    try:
        apply_operations(baseline, operations)  # no snapshots
    except UnsupportedOperationError:
        return
    raise AssertionError("expected UnsupportedOperationError without snapshots")


def test_door_clearance_blocked_fails() -> None:
    geometry = rectangular_geometry(doors=[door(center=(2.0, 0.0), width=0.9)])
    baseline = _baseline(geometry=geometry)
    proposal = _sofa_proposal(position=(2.0, 0.3, 0.0))  # in the doorway clear zone
    candidate = build_new_design_candidate(baseline, proposal, _snapshots(["p-sofa"]), brief="hi")
    report = validate_new_design(baseline, candidate, proposal, _room(baseline))
    assert report.status == "fail"
    assert any(issue.rule == "door_clearance" for issue in report.issues)

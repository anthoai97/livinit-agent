"""Issue 04: deterministic diff + replay for the move (asset_transform) path."""

from __future__ import annotations

import pytest

from livinit_agent.contracts.operations import AssetRemoveOperation, AssetTransformOperation
from livinit_agent.contracts.studio import StudioDesignDocument
from livinit_agent.designer import MoveProposal, MoveTarget
from livinit_agent.domain.candidate import build_move_candidate
from livinit_agent.domain.diff import (
    UnsupportedOperationError,
    apply_operations,
    diff_move_operations,
)
from livinit_agent.domain.digest import baseline_digest

from .factories import design_entity, studio_document


def _baseline() -> StudioDesignDocument:
    return StudioDesignDocument.model_validate(studio_document(entities={"ent-1": design_entity()}))


def test_diff_emits_one_transform_for_a_moved_instance() -> None:
    baseline = _baseline()
    candidate = build_move_candidate(
        baseline, MoveProposal(targets=[MoveTarget(entity_id="ent-1", position=(1.0, 1.5, 0.0))])
    )

    ops = diff_move_operations(baseline, candidate)

    assert len(ops) == 1
    assert isinstance(ops[0], AssetTransformOperation)
    assert ops[0].entity_id == "ent-1"
    assert ops[0].position == (1.0, 1.5, 0.0)


def test_unchanged_move_produces_no_operations() -> None:
    baseline = _baseline()
    candidate = build_move_candidate(
        baseline, MoveProposal(targets=[MoveTarget(entity_id="ent-1")])
    )

    assert diff_move_operations(baseline, candidate) == []


def test_replaying_the_diff_reproduces_the_candidate() -> None:
    baseline = _baseline()
    candidate = build_move_candidate(
        baseline, MoveProposal(targets=[MoveTarget(entity_id="ent-1", position=(1.0, 1.0, 0.0))])
    )

    replayed = apply_operations(baseline, diff_move_operations(baseline, candidate))

    assert baseline_digest(replayed) == baseline_digest(candidate)


def test_replaying_an_unsupported_operation_raises() -> None:
    baseline = _baseline()

    with pytest.raises(UnsupportedOperationError):
        apply_operations(baseline, [AssetRemoveOperation(id="op", entity_id="ent-1")])

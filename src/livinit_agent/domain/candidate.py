"""Deterministic Candidate construction.

For a move, deterministic code copies the authoritative Baseline Design and changes
only the transforms of the requested existing Product Instances. Product Snapshots,
identities, quantities, prices, materials, and the Room are preserved exactly;
model-provided preservation claims carry no authority.

For a new Design, deterministic code builds the Candidate on the empty baseline: it
mints one authoritative Product Instance id per selected quantity, attaches the
freshly hydrated Product Snapshot, and applies one placement per instance. The
model never mints ids or supplies Product facts.
"""

from __future__ import annotations

import uuid

from livinit_agent.contracts.studio import (
    AssetSnapshot,
    AssetTransform,
    DesignEntity,
    StudioDesignDocument,
    Vec3,
)
from livinit_agent.designer import MoveProposal, NewDesignProposal

_ZERO_VEC: Vec3 = (0.0, 0.0, 0.0)
_UNIT_VEC: Vec3 = (1.0, 1.0, 1.0)


def _new_instance_id() -> str:
    return uuid.uuid4().hex


def apply_transform(
    transform: AssetTransform,
    *,
    position: Vec3 | None,
    rotation: Vec3 | None,
    scale: Vec3 | None,
) -> None:
    """Overwrite only the provided transform components in place."""
    if position is not None:
        transform.position = position
    if rotation is not None:
        transform.rotation = rotation
    if scale is not None:
        transform.scale = scale


def build_new_design_candidate(
    baseline: StudioDesignDocument,
    proposal: NewDesignProposal,
    snapshots: dict[str, AssetSnapshot],
    *,
    brief: str,
) -> StudioDesignDocument:
    """Build a new-Design Candidate on the empty baseline.

    Mints one Product Instance id per placement, attaches the freshly hydrated
    Snapshot for the selected identity, and records the brief in the Studio prompt.
    Selections without an eligible hydrated Snapshot are skipped (they are already
    deterministic issues); the model never mints ids.
    """
    candidate = baseline.model_copy(deep=True)
    entities: dict[str, DesignEntity] = {}
    for selection in proposal.selections:
        snapshot = snapshots.get(selection.product_id)
        if snapshot is None:
            continue
        for placement in selection.placements:
            entities[_new_instance_id()] = DesignEntity(
                asset_id=selection.product_id,
                asset_snapshot=snapshot,
                transform=AssetTransform(
                    position=placement.position,
                    rotation=placement.rotation or _ZERO_VEC,
                    scale=placement.scale or _UNIT_VEC,
                ),
            )
    candidate.entities = entities
    candidate.studio_state.prompt = brief
    return candidate


def build_move_candidate(
    baseline: StudioDesignDocument, proposal: MoveProposal
) -> StudioDesignDocument:
    candidate = baseline.model_copy(deep=True)
    for target in proposal.targets:
        entity = candidate.entities.get(target.entity_id)
        if entity is None:
            # Unknown target: left unchanged here; flagged by factual Validation.
            continue
        apply_transform(
            entity.transform,
            position=target.position,
            rotation=target.rotation,
            scale=target.scale,
        )
    return candidate

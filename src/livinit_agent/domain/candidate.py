"""Deterministic Candidate construction.

For a move, deterministic code copies the authoritative Baseline Design and changes
only the transforms of the requested existing Product Instances. Product Snapshots,
identities, quantities, prices, materials, and the Room are preserved exactly;
model-provided preservation claims carry no authority.
"""

from __future__ import annotations

from livinit_agent.contracts.studio import AssetTransform, StudioDesignDocument, Vec3
from livinit_agent.designer import MoveProposal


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

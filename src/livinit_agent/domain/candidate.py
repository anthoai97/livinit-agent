"""Deterministic Candidate construction.

For a move, deterministic code copies the authoritative Baseline Design and changes
only the transforms of the requested existing Product Instances. Product Snapshots,
identities, quantities, prices, materials, and the Room are preserved exactly;
model-provided preservation claims carry no authority.
"""

from __future__ import annotations

from livinit_agent.contracts.studio import StudioDesignDocument
from livinit_agent.designer import MoveProposal


def build_move_candidate(
    baseline: StudioDesignDocument, proposal: MoveProposal
) -> StudioDesignDocument:
    candidate = baseline.model_copy(deep=True)
    for target in proposal.targets:
        entity = candidate.entities.get(target.entity_id)
        if entity is None:
            # Unknown target: left unchanged here; flagged by factual Validation.
            continue
        if target.position is not None:
            entity.transform.position = target.position
        if target.rotation is not None:
            entity.transform.rotation = target.rotation
        if target.scale is not None:
            entity.transform.scale = target.scale
    return candidate

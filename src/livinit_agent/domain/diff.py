"""Deterministic Studio Operation diff and replay for the enabled first-slice ops.

The diff runs exactly once for a factually valid Candidate; its operation objects are
reused unchanged for replay verification and as the returned batch. Reapplying the
exact diff result to the baseline must reproduce the Candidate. Deterministic code —
not the model — owns every batch and operation identity.

Ticket 04 emits/handles only ``asset_transform`` (move); ``asset_add`` and
``studio_state_patch`` are added for new_design in ticket 06.
"""

from __future__ import annotations

import uuid

from livinit_agent.contracts.operations import AssetTransformOperation, StudioOperation
from livinit_agent.contracts.studio import StudioDesignDocument


class UnsupportedOperationError(Exception):
    """A diff produced, or replay met, an operation type the first slice cannot apply."""


def _new_id() -> str:
    return uuid.uuid4().hex


def diff_move_operations(
    baseline: StudioDesignDocument, candidate: StudioDesignDocument
) -> list[StudioOperation]:
    """One ``asset_transform`` per Product Instance whose transform changed."""
    operations: list[StudioOperation] = []
    for entity_id, candidate_entity in candidate.entities.items():
        baseline_entity = baseline.entities.get(entity_id)
        if baseline_entity is None:
            continue
        if candidate_entity.transform != baseline_entity.transform:
            operations.append(
                AssetTransformOperation(
                    id=_new_id(),
                    entity_id=entity_id,
                    position=candidate_entity.transform.position,
                    rotation=candidate_entity.transform.rotation,
                    scale=candidate_entity.transform.scale,
                )
            )
    return operations


def apply_operations(
    baseline: StudioDesignDocument, operations: list[StudioOperation]
) -> StudioDesignDocument:
    """Replay ``operations`` onto a copy of the baseline (enabled op types only)."""
    document = baseline.model_copy(deep=True)
    for operation in operations:
        if isinstance(operation, AssetTransformOperation):
            entity = document.entities.get(operation.entity_id)
            if entity is None:
                raise UnsupportedOperationError(
                    f"asset_transform targets unknown entity {operation.entity_id}"
                )
            if operation.position is not None:
                entity.transform.position = operation.position
            if operation.rotation is not None:
                entity.transform.rotation = operation.rotation
            if operation.scale is not None:
                entity.transform.scale = operation.scale
        else:
            raise UnsupportedOperationError(operation.type)
    return document

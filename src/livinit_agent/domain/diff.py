"""Deterministic Studio Operation diff and replay for the enabled first-slice ops.

The diff runs exactly once for a factually valid Candidate; its operation objects are
reused unchanged for replay verification and as the returned batch. Reapplying the
exact diff result to the baseline must reproduce the Candidate. Deterministic code —
not the model — owns every batch and operation identity.

Move emits/handles ``asset_transform``; new_design emits/handles one ``asset_add``
per Product Instance plus an optional ``studio_state_patch``.
"""

from __future__ import annotations

import uuid

from livinit_agent.contracts.operations import (
    AssetAddOperation,
    AssetTransformOperation,
    StudioOperation,
    StudioStatePatch,
    StudioStatePatchOperation,
)
from livinit_agent.contracts.studio import (
    AssetMaterial,
    AssetSnapshot,
    AssetTransform,
    DesignEntity,
    StudioDesignDocument,
    Vec3,
)
from livinit_agent.domain.candidate import apply_transform

# StudioState fields a studio_state_patch may carry — derived from the patch model so
# a new patch field can never silently stop diffing (StudioStatePatch already omits
# schema_version).
_STUDIO_PATCH_FIELDS = tuple(StudioStatePatch.model_fields)
_ZERO_VEC: Vec3 = (0.0, 0.0, 0.0)
_UNIT_VEC: Vec3 = (1.0, 1.0, 1.0)


class UnsupportedOperationError(Exception):
    """A diff produced, or replay met, an operation type the first slice cannot apply."""


def _new_id() -> str:
    return uuid.uuid4().hex


def _studio_state_patch_operation(
    baseline: StudioDesignDocument, candidate: StudioDesignDocument
) -> StudioStatePatchOperation | None:
    """A single ``studio_state_patch`` for the Studio-state fields that changed, if any."""
    changed: dict[str, object] = {}
    for name in _STUDIO_PATCH_FIELDS:
        value = getattr(candidate.studio_state, name)
        if value != getattr(baseline.studio_state, name):
            changed[name] = value
    if not changed:
        return None
    return StudioStatePatchOperation(id=_new_id(), patch=StudioStatePatch(**changed))


def diff_new_design_operations(
    baseline: StudioDesignDocument, candidate: StudioDesignDocument
) -> list[StudioOperation]:
    """One ``asset_add`` per new Product Instance, plus an optional ``studio_state_patch``."""
    operations: list[StudioOperation] = []
    for entity_id, entity in candidate.entities.items():
        if entity_id in baseline.entities:
            continue  # new_design builds on an empty baseline; only additions
        operations.append(
            AssetAddOperation(
                id=_new_id(),
                entity_id=entity_id,
                asset_id=entity.asset_id,
                position=entity.transform.position,
                rotation=entity.transform.rotation,
                scale=entity.transform.scale,
                material=entity.material,
            )
        )
    patch = _studio_state_patch_operation(baseline, candidate)
    if patch is not None:
        operations.append(patch)
    return operations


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
    baseline: StudioDesignDocument,
    operations: list[StudioOperation],
    snapshots: dict[str, AssetSnapshot] | None = None,
) -> StudioDesignDocument:
    """Replay ``operations`` onto a copy of the baseline (enabled op types only).

    ``snapshots`` (durable identity -> Product Snapshot) is required to replay
    ``asset_add``, because the public operation carries only ``asset_id`` — the
    Module attaches the authoritative Snapshot it hydrated.
    """
    document = baseline.model_copy(deep=True)
    for operation in operations:
        if isinstance(operation, AssetTransformOperation):
            entity = document.entities.get(operation.entity_id)
            if entity is None:
                raise UnsupportedOperationError(
                    f"asset_transform targets unknown entity {operation.entity_id}"
                )
            apply_transform(
                entity.transform,
                position=operation.position,
                rotation=operation.rotation,
                scale=operation.scale,
            )
        elif isinstance(operation, AssetAddOperation):
            if snapshots is None or operation.asset_id not in snapshots:
                raise UnsupportedOperationError(
                    f"asset_add for {operation.asset_id} has no hydrated snapshot to replay"
                )
            document.entities[operation.entity_id] = DesignEntity(
                asset_id=operation.asset_id,
                asset_snapshot=snapshots[operation.asset_id],
                transform=AssetTransform(
                    position=operation.position,
                    rotation=operation.rotation or _ZERO_VEC,
                    scale=operation.scale or _UNIT_VEC,
                ),
                material=operation.material or AssetMaterial(),
            )
        elif isinstance(operation, StudioStatePatchOperation):
            for name in _STUDIO_PATCH_FIELDS:
                value = getattr(operation.patch, name)
                if value is not None:
                    setattr(document.studio_state, name, value)
        else:
            raise UnsupportedOperationError(operation.type)
    return document

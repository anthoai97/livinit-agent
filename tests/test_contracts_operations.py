"""Seam 2: all eight public Studio Operation shapes parse, discriminate, round-trip."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import TypeAdapter, ValidationError

from livinit_agent.contracts.operations import (
    AssetAddOperation,
    AssetMaterialPatchOperation,
    AssetRemoveOperation,
    AssetReplaceOperation,
    AssetTransformOperation,
    RoomGeometryPatchOperation,
    StudioOperation,
    StudioStatePatchOperation,
    SurfaceFinishSetOperation,
)

_ADAPTER: TypeAdapter[Any] = TypeAdapter(StudioOperation)

# One representative payload per public operation type, keyed by expected model class.
OPERATION_PAYLOADS: list[tuple[type, dict[str, Any]]] = [
    (
        AssetAddOperation,
        {
            "id": "op-1",
            "type": "asset_add",
            "entity_id": "e1",
            "asset_id": "a1",
            "position": [1.0, 1.0, 0.0],
        },
    ),
    (AssetRemoveOperation, {"id": "op-2", "type": "asset_remove", "entity_id": "e1"}),
    (
        AssetTransformOperation,
        {"id": "op-3", "type": "asset_transform", "entity_id": "e1", "position": [2.0, 1.0, 0.0]},
    ),
    (
        AssetReplaceOperation,
        {"id": "op-4", "type": "asset_replace", "entity_id": "e1", "asset_id": "a2"},
    ),
    (
        AssetMaterialPatchOperation,
        {
            "id": "op-5",
            "type": "asset_material_patch",
            "entity_id": "e1",
            "patch": {"color": "blue"},
        },
    ),
    (
        SurfaceFinishSetOperation,
        {
            "id": "op-6",
            "type": "surface_finish_set",
            "surface_key": "floor",
            "finish": {"type": "paint", "color": "#fff"},
        },
    ),
    (
        RoomGeometryPatchOperation,
        {"id": "op-7", "type": "room_geometry_patch", "patch": {"wall_height": 2.7}},
    ),
    (
        StudioStatePatchOperation,
        {"id": "op-8", "type": "studio_state_patch", "patch": {"style_name": "coastal"}},
    ),
]


@pytest.mark.parametrize(("expected_cls", "payload"), OPERATION_PAYLOADS)
def test_operation_discriminates_and_round_trips(
    expected_cls: type, payload: dict[str, Any]
) -> None:
    op = _ADAPTER.validate_python(payload)

    assert isinstance(op, expected_cls)
    # Dump-then-reparse is a fixpoint (schema compatible with the public wire contract).
    assert _ADAPTER.validate_python(_ADAPTER.dump_python(op, mode="json")) == op


def test_all_eight_types_are_covered() -> None:
    assert {payload["type"] for _, payload in OPERATION_PAYLOADS} == {
        "asset_add",
        "asset_remove",
        "asset_transform",
        "asset_replace",
        "asset_material_patch",
        "surface_finish_set",
        "room_geometry_patch",
        "studio_state_patch",
    }


def test_surface_finish_catalog_variant_parses() -> None:
    op = _ADAPTER.validate_python(
        {
            "id": "op-9",
            "type": "surface_finish_set",
            "surface_key": "back",
            "finish": {"type": "catalog", "finish_id": "fin-7"},
        }
    )
    assert isinstance(op, SurfaceFinishSetOperation)


def test_unknown_operation_type_is_rejected() -> None:
    with pytest.raises(ValidationError):
        _ADAPTER.validate_python({"id": "x", "type": "teleport", "entity_id": "e1"})

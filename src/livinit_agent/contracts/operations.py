"""The eight public Studio Operation shapes and their discriminated union.

Modelled for compatibility (see `web-pipeline/types/design-v2.ts`) even though the
first-slice diff only ever emits ``asset_add`` + optional ``studio_state_patch``
(new Design) and ``asset_transform`` (move). Operation and identity ownership is
deterministic Python's; the model never constructs these objects.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from livinit_agent.contracts.studio import (
    AssetMaterial,
    CurtainConfig,
    DoorOpening,
    ShapeType,
    SurfaceKey,
    Vec2,
    Vec3,
    WindowOpening,
)

ActionSource = Literal["normal", "undo", "redo"]


class OperationModel(BaseModel):
    model_config = ConfigDict(extra="ignore")


class _UserOperation(OperationModel):
    id: str
    action_source: ActionSource | None = None
    related_operation_id: str | None = None


class AssetAddOperation(_UserOperation):
    type: Literal["asset_add"] = "asset_add"
    entity_id: str
    asset_id: str
    position: Vec3
    rotation: Vec3 | None = None
    scale: Vec3 | None = None
    material: AssetMaterial | None = None


class AssetRemoveOperation(_UserOperation):
    type: Literal["asset_remove"] = "asset_remove"
    entity_id: str


class AssetTransformOperation(_UserOperation):
    type: Literal["asset_transform"] = "asset_transform"
    entity_id: str
    position: Vec3 | None = None
    rotation: Vec3 | None = None
    scale: Vec3 | None = None


class AssetReplaceOperation(_UserOperation):
    type: Literal["asset_replace"] = "asset_replace"
    entity_id: str
    asset_id: str
    position: Vec3 | None = None
    rotation: Vec3 | None = None
    scale: Vec3 | None = None
    material: AssetMaterial | None = None


class AssetMaterialPatchOperation(_UserOperation):
    type: Literal["asset_material_patch"] = "asset_material_patch"
    entity_id: str
    # Partial<AssetMaterial>: every AssetMaterial field is already optional.
    patch: AssetMaterial


class PaintFinish(OperationModel):
    type: Literal["paint"] = "paint"
    color: str


class CatalogFinish(OperationModel):
    type: Literal["catalog"] = "catalog"
    finish_id: str


SurfaceFinishChoice = Annotated[PaintFinish | CatalogFinish, Field(discriminator="type")]


class SurfaceFinishSetOperation(_UserOperation):
    type: Literal["surface_finish_set"] = "surface_finish_set"
    surface_key: SurfaceKey
    finish: SurfaceFinishChoice


class RoomGeometryPatch(OperationModel):
    """Partial<RoomGeometry>."""

    room_area: Vec2 | None = None
    room_vertices: list[Vec2] | None = None
    wall_height: float | None = None
    room_doors: list[DoorOpening] | None = None
    room_windows: list[WindowOpening] | None = None


class RoomGeometryPatchOperation(_UserOperation):
    type: Literal["room_geometry_patch"] = "room_geometry_patch"
    patch: RoomGeometryPatch


class StudioStatePatch(OperationModel):
    """Omit<Partial<StudioState>, 'schema_version'>."""

    room_type: str | None = None
    shape_type: ShapeType | None = None
    prompt: str | None = None
    style_name: str | None = None
    budget_label: str | None = None
    custom_budget_value: str | None = None
    curtain_config: CurtainConfig | None = None
    fabric_palette_id: str | None = None


class StudioStatePatchOperation(_UserOperation):
    type: Literal["studio_state_patch"] = "studio_state_patch"
    patch: StudioStatePatch


StudioOperation = Annotated[
    AssetAddOperation
    | AssetRemoveOperation
    | AssetTransformOperation
    | AssetReplaceOperation
    | AssetMaterialPatchOperation
    | SurfaceFinishSetOperation
    | RoomGeometryPatchOperation
    | StudioStatePatchOperation,
    Field(discriminator="type"),
]
"""Discriminated union over the ``type`` field of the eight public operations."""

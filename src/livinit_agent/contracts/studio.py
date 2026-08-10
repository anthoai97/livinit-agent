"""The `studio-design.v2` document contract.

Field names mirror the public Studio wire contract exactly (see
`web-pipeline/types/design-v2.ts`), including the legacy ``asset``/``entity``
vocabulary that the public operations retain for compatibility. Domain language
elsewhere in this repository uses Product and Product Instance.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Vec2 = tuple[float, float]
Vec3 = tuple[float, float, float]

SurfaceKey = Literal["back", "front", "left", "right", "floor", "ceiling"]
WallKey = Literal["back", "front", "left", "right"]
DoorStyle = Literal[
    "single-panel",
    "glass",
    "french-double",
    "double-panel",
    "bifold-double",
    "glass-double",
]
WindowStyle = Literal["single-hung", "casement", "picture", "bay"]
CurtainShape = Literal[
    "sheer",
    "drape",
    "blinds",
    "none",
    "pleated",
    "eyelet",
    "valance",
    "roman",
    "cafe",
]
CurtainFabric = Literal["linen", "velvet", "cotton", "silk", "voile"]
ShapeType = Literal["rectangle", "l-shape", "u-shape", "t-shape"]


class StudioModel(BaseModel):
    """Base for Studio wire models: tolerate unknown (future) fields on input."""

    model_config = ConfigDict(extra="ignore")


class CurtainConfig(StudioModel):
    shape: CurtainShape
    fabric: CurtainFabric
    color: str


class DoorOpening(StudioModel):
    id: str
    surface_key: WallKey
    center: Vec2
    width: float
    depth: float
    height: float
    style_id: DoorStyle | None = None


class WindowOpening(StudioModel):
    id: str
    surface_key: WallKey
    center: Vec2
    width: float
    depth: float
    height: float
    sill_height: float | None = None
    style_id: WindowStyle | None = None
    curtain: CurtainConfig | None = None


class RoomGeometry(StudioModel):
    room_area: Vec2
    room_vertices: list[Vec2]
    wall_height: float
    room_doors: list[DoorOpening] = Field(default_factory=list)
    room_windows: list[WindowOpening] = Field(default_factory=list)


class AssetSnapshot(StudioModel):
    """Public Product facts as they appear inside a caller-owned document."""

    asset_id: str
    name: str
    model_ref: str
    width: float
    depth: float
    height: float
    materials: list[str] = Field(default_factory=list)
    available_colors: list[str] = Field(default_factory=list)
    category: str | None = None
    image_ref: str | None = None
    topdown_ref: str | None = None
    product_url: str | None = None
    price_amount: str | None = None
    currency: str | None = None
    description: str | None = None
    company_name: str | None = None
    style: str | None = None
    center: Vec3 | None = None
    front_view: float | None = None


class AssetTransform(StudioModel):
    position: Vec3
    rotation: Vec3
    scale: Vec3


class AssetMaterial(StudioModel):
    material: str | None = None
    materials: list[str] = Field(default_factory=list)
    color: str | None = None
    finish: str | None = None


class DesignEntity(StudioModel):
    asset_id: str
    asset_snapshot: AssetSnapshot
    transform: AssetTransform
    material: AssetMaterial = Field(default_factory=AssetMaterial)


class SurfaceFinish(StudioModel):
    kind: Literal["paint", "wallpaper", "panel", "flooring"]
    label: str
    finish_id: str | None = None
    color: str | None = None
    texture_ref: str | None = None
    normal_ref: str | None = None
    roughness_ref: str | None = None
    tiling: Vec2 | None = None


class StudioState(StudioModel):
    schema_version: Literal[1]
    room_type: str | None = None
    shape_type: ShapeType | None = None
    prompt: str | None = None
    style_name: str | None = None
    budget_label: str | None = None
    custom_budget_value: str | None = None
    curtain_config: CurtainConfig | None = None
    fabric_palette_id: str | None = None


class RoomContainer(StudioModel):
    room_id: str
    geometry: RoomGeometry


class StudioDesignDocument(StudioModel):
    schema_version: Literal["studio-design.v2"]
    room: RoomContainer
    entities: dict[str, DesignEntity] = Field(default_factory=dict)
    surface_finishes: dict[SurfaceKey, SurfaceFinish] = Field(default_factory=dict)
    studio_state: StudioState

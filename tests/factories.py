"""Builders for `studio-design.v2` document fixtures used across the test suite.

These return plain ``dict`` payloads shaped like the public wire contract so that
tests exercise real parsing/validation rather than pre-built model instances.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any


def rectangular_geometry(
    width: float = 4.0,
    depth: float = 3.0,
    wall_height: float = 2.5,
    *,
    doors: list[dict[str, Any]] | None = None,
    windows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """A canonical axis-aligned rectangle with the origin at the bottom-left."""
    return {
        "room_area": [width, depth],
        "room_vertices": [[0.0, 0.0], [width, 0.0], [width, depth], [0.0, depth]],
        "wall_height": wall_height,
        "room_doors": doors if doors is not None else [],
        "room_windows": windows if windows is not None else [],
    }


def door(
    door_id: str = "door-1",
    surface_key: str = "front",
    center: tuple[float, float] = (2.0, 0.0),
    width: float = 0.9,
    depth: float = 0.1,
    height: float = 2.1,
) -> dict[str, Any]:
    return {
        "id": door_id,
        "surface_key": surface_key,
        "center": [center[0], center[1]],
        "width": width,
        "depth": depth,
        "height": height,
    }


def asset_snapshot(
    asset_id: str = "asset-sofa",
    name: str = "Two-Seat Sofa",
    model_ref: str = "model://sofa",
    width: float = 2.0,
    depth: float = 0.9,
    height: float = 0.8,
) -> dict[str, Any]:
    return {
        "asset_id": asset_id,
        "name": name,
        "model_ref": model_ref,
        "width": width,
        "depth": depth,
        "height": height,
        "materials": ["fabric"],
        "available_colors": ["grey"],
        "category": "sofa",
        "price_amount": "499.00",
        "currency": "USD",
    }


def design_entity(
    asset_id: str = "asset-sofa",
    position: tuple[float, float, float] = (2.0, 1.5, 0.0),
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "asset_id": asset_id,
        "asset_snapshot": snapshot if snapshot is not None else asset_snapshot(asset_id=asset_id),
        "transform": {
            "position": list(position),
            "rotation": list(rotation),
            "scale": list(scale),
        },
        "material": {},
    }


def studio_document(
    *,
    room_id: str = "room-1",
    geometry: dict[str, Any] | None = None,
    entities: dict[str, dict[str, Any]] | None = None,
    surface_finishes: dict[str, Any] | None = None,
    studio_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": "studio-design.v2",
        "room": {
            "room_id": room_id,
            "geometry": geometry if geometry is not None else rectangular_geometry(),
        },
        "entities": deepcopy(entities) if entities is not None else {},
        "surface_finishes": surface_finishes if surface_finishes is not None else {},
        "studio_state": studio_state if studio_state is not None else {"schema_version": 1},
    }


def furnished_document(entity_id: str = "ent-1", **kwargs: Any) -> dict[str, Any]:
    return studio_document(entities={entity_id: design_entity()}, **kwargs)

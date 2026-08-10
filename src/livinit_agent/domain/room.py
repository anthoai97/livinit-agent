"""Deterministic Room normalization.

The first slice accepts exactly one axis-aligned rectangle with its origin at the
bottom-left finished-floor corner (see ``docs/VALIDATION.md``). Equivalent cyclic
and reversed vertex orderings normalize to the same canonical Room; any other
polygon is *unsupported* rather than silently converted.

Every door or window must have positive finite dimensions, lie on a wall within
1 mm, and fit within that wall's interval (``docs/VALIDATION.md``); invalid trusted
geometry fails here, before the Designer runs. The wall an opening lies on is
inferred from its centre (the convention proven in ``livinit_pipeline`` per
``docs/REFERENCE.md``); ``surface_key`` is carried on the wire contract but not yet
treated as authoritative pending a documented key-to-edge mapping.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from livinit_agent.contracts.studio import DoorOpening, RoomGeometry, Vec2, WindowOpening

_EPS = 1e-6
_WALL_TOLERANCE = 0.001  # 1 mm: an opening must lie on a wall within this.


@dataclass(frozen=True)
class NormalizedRoom:
    width: float
    depth: float
    wall_height: float
    vertices: tuple[Vec2, Vec2, Vec2, Vec2]


@dataclass(frozen=True)
class RoomRejection:
    code: str
    message: str


RoomNormalization = NormalizedRoom | RoomRejection


def _finite_positive(value: float) -> bool:
    return math.isfinite(value) and value > 0.0


def _same_point(a: Vec2, b: Vec2) -> bool:
    return abs(a[0] - b[0]) <= _EPS and abs(a[1] - b[1]) <= _EPS


def _is_canonical_rectangle(vertices: list[Vec2], corners: tuple[Vec2, Vec2, Vec2, Vec2]) -> bool:
    """True when ``vertices`` trace the rectangle ``corners`` in some cyclic/reversed order."""
    if len(vertices) != 4:
        return False

    # Every vertex must coincide with a distinct canonical corner.
    matched: list[Vec2] = []
    for vertex in vertices:
        match = next((c for c in corners if _same_point(vertex, c)), None)
        if match is None:
            return False
        matched.append(match)
    if set(matched) != set(corners):
        return False

    # Consecutive corners must share exactly one axis (axis-aligned edges); this
    # rejects self-intersecting orderings that reuse the same corner set.
    for index in range(4):
        current = matched[index]
        following = matched[(index + 1) % 4]
        shares_x = abs(current[0] - following[0]) <= _EPS
        shares_y = abs(current[1] - following[1]) <= _EPS
        if shares_x == shares_y:
            return False
    return True


def _opening_placed_on_wall(
    center: Vec2, opening_width: float, room_width: float, room_depth: float
) -> bool:
    """True when the opening lies on a wall (within 1 mm) and fits its interval."""
    cx, cy = center
    distances = {"left": cx, "right": room_width - cx, "bottom": cy, "top": room_depth - cy}
    wall = min(distances, key=lambda name: distances[name])
    if distances[wall] > _WALL_TOLERANCE:
        return False  # not on any wall
    half = opening_width / 2
    if wall in ("bottom", "top"):
        low, high = cx - half, cx + half
        return low >= -_WALL_TOLERANCE and high <= room_width + _WALL_TOLERANCE
    low, high = cy - half, cy + half
    return low >= -_WALL_TOLERANCE and high <= room_depth + _WALL_TOLERANCE


def normalize_room(geometry: RoomGeometry) -> RoomNormalization:
    """Normalize trusted room geometry, or reject it with a stable code."""
    width, depth = geometry.room_area
    if not (
        _finite_positive(width)
        and _finite_positive(depth)
        and _finite_positive(geometry.wall_height)
    ):
        return RoomRejection(
            "invalid_room_dimensions",
            "Room width, depth, and wall height must be positive and finite.",
        )

    corners: tuple[Vec2, Vec2, Vec2, Vec2] = (
        (0.0, 0.0),
        (width, 0.0),
        (width, depth),
        (0.0, depth),
    )
    if not _is_canonical_rectangle(geometry.room_vertices, corners):
        return RoomRejection(
            "unsupported_room_shape",
            "The first slice supports a single axis-aligned rectangular room.",
        )

    openings: list[DoorOpening | WindowOpening] = [
        *geometry.room_doors,
        *geometry.room_windows,
    ]
    for opening in openings:
        if not (
            _finite_positive(opening.width)
            and _finite_positive(opening.depth)
            and _finite_positive(opening.height)
        ):
            return RoomRejection(
                "invalid_opening",
                f"Opening {opening.id} must have positive, finite dimensions.",
            )
        if not _opening_placed_on_wall(opening.center, opening.width, width, depth):
            return RoomRejection(
                "invalid_opening",
                f"Opening {opening.id} must lie on a wall and fit within it.",
            )

    return NormalizedRoom(
        width=width,
        depth=depth,
        wall_height=geometry.wall_height,
        vertices=corners,
    )

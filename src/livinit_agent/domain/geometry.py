"""Deterministic 2-D geometry: oriented footprints, room bounds, intersection area.

Metres; origin at the bottom-left finished-floor corner; +X right, +Y up. Product
position is its centre; ``rotation[2]`` is yaw (0=+X). Product depth follows the
front direction and width is perpendicular, so the footprint's local frame is
rotated by ``yaw + pi/2`` (matching the proven convention in ``livinit_pipeline``).
Convex-polygon intersection is computed directly (Sutherland-Hodgman + shoelace) so
this module carries no heavy geometry dependency.
"""

from __future__ import annotations

import math

from livinit_agent.contracts.studio import DesignEntity, Vec3

Point = tuple[float, float]
Polygon = list[Point]

ROOM_TOLERANCE = 0.001
AREA_EPSILON = 1e-6
DOOR_CLEARANCE = 0.6


def footprint(
    position: Vec3,
    rotation: Vec3,
    scale: Vec3,
    *,
    width: float,
    depth: float,
) -> Polygon:
    """The oriented floor rectangle for a Product Instance (positive scale applied)."""
    object_rotation = rotation[2] + math.pi / 2
    cos_a = math.cos(object_rotation)
    sin_a = math.sin(object_rotation)
    half_w = (width * scale[0]) / 2
    half_d = (depth * scale[1]) / 2
    local = [(-half_w, -half_d), (half_w, -half_d), (half_w, half_d), (-half_w, half_d)]
    return [
        (position[0] + dx * cos_a - dy * sin_a, position[1] + dx * sin_a + dy * cos_a)
        for dx, dy in local
    ]


def entity_footprint(entity: DesignEntity) -> Polygon:
    """The oriented floor rectangle for one placed Product Instance.

    The single place that knows how a ``DesignEntity`` maps to a footprint (Product
    dimensions + Instance transform), shared by Validation and the Preview.
    """
    return footprint(
        entity.transform.position,
        entity.transform.rotation,
        entity.transform.scale,
        width=entity.asset_snapshot.width,
        depth=entity.asset_snapshot.depth,
    )


def axis_bounds(polygon: Polygon) -> tuple[float, float, float, float]:
    xs = [x for x, _ in polygon]
    ys = [y for _, y in polygon]
    return min(xs), min(ys), max(xs), max(ys)


def within_room(
    polygon: Polygon, room_width: float, room_depth: float, tolerance: float = ROOM_TOLERANCE
) -> bool:
    """True when every corner lies inside the axis-aligned room within tolerance."""
    for x, y in polygon:
        if x < -tolerance or y < -tolerance:
            return False
        if x > room_width + tolerance or y > room_depth + tolerance:
            return False
    return True


def _polygon_area(polygon: Polygon) -> float:
    area = 0.0
    count = len(polygon)
    for index in range(count):
        x1, y1 = polygon[index]
        x2, y2 = polygon[(index + 1) % count]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2


def _clip(subject: Polygon, clip: Polygon) -> Polygon:
    """Sutherland-Hodgman clip of a convex ``subject`` by a convex ``clip`` polygon."""
    output = list(subject)
    count = len(clip)
    for i in range(count):
        cx1, cy1 = clip[i]
        cx2, cy2 = clip[(i + 1) % count]
        edge_dx, edge_dy = cx2 - cx1, cy2 - cy1

        def inside(
            point: Point,
            _x1: float = cx1,
            _y1: float = cy1,
            _dx: float = edge_dx,
            _dy: float = edge_dy,
        ) -> float:
            # Positive on the left of the directed edge (assumes CCW clip polygon).
            return _dx * (point[1] - _y1) - _dy * (point[0] - _x1)

        current = output
        output = []
        if not current:
            break
        previous = current[-1]
        prev_in = inside(previous)
        for point in current:
            point_in = inside(point)
            if point_in >= 0:
                if prev_in < 0:
                    output.append(_intersect(previous, point, (cx1, cy1), (cx2, cy2)))
                output.append(point)
            elif prev_in >= 0:
                output.append(_intersect(previous, point, (cx1, cy1), (cx2, cy2)))
            previous = point
            prev_in = point_in
    return output


def _intersect(p1: Point, p2: Point, a: Point, b: Point) -> Point:
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = a
    x4, y4 = b
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if denom == 0:
        return p2
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))


def _ensure_ccw(polygon: Polygon) -> Polygon:
    signed = 0.0
    count = len(polygon)
    for index in range(count):
        x1, y1 = polygon[index]
        x2, y2 = polygon[(index + 1) % count]
        signed += x1 * y2 - x2 * y1
    return polygon if signed >= 0 else list(reversed(polygon))


def intersection_area(a: Polygon, b: Polygon) -> float:
    """Overlap area of two convex polygons (0.0 when disjoint or edge-touching)."""
    clipped = _clip(_ensure_ccw(a), _ensure_ccw(b))
    if len(clipped) < 3:
        return 0.0
    return _polygon_area(clipped)


def _nearest_wall_normal(center: Point, room_width: float, room_depth: float) -> Point:
    x, y = center
    distances = {
        (1.0, 0.0): abs(x - 0.0),  # left wall, inward +X
        (-1.0, 0.0): abs(room_width - x),  # right wall, inward -X
        (0.0, 1.0): abs(y - 0.0),  # bottom wall, inward +Y
        (0.0, -1.0): abs(room_depth - y),  # top wall, inward -Y
    }
    return min(distances, key=lambda normal: distances[normal])


def door_clear_zone(
    center: Point,
    room_width: float,
    room_depth: float,
    *,
    opening_width: float,
    clearance: float = DOOR_CLEARANCE,
) -> Polygon:
    """Inward-only doorway clearance rectangle (``opening_width`` by ``clearance``)."""
    nx, ny = _nearest_wall_normal(center, room_width, room_depth)
    cx, cy = center
    half = opening_width / 2
    if nx != 0.0:  # left/right wall: opening runs along Y, clearance along X
        wall_x = 0.0 if nx > 0 else room_width
        x0, x1 = sorted((wall_x, wall_x + nx * clearance))
        return [(x0, cy - half), (x1, cy - half), (x1, cy + half), (x0, cy + half)]
    wall_y = 0.0 if ny > 0 else room_depth
    y0, y1 = sorted((wall_y, wall_y + ny * clearance))
    return [(cx - half, y0), (cx + half, y0), (cx + half, y1), (cx - half, y1)]

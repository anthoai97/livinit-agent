"""Issue 04: deterministic 2-D geometry primitives (metres, oriented rectangles)."""

from __future__ import annotations

import math

from livinit_agent.domain.geometry import (
    axis_bounds,
    door_clear_zone,
    footprint,
    intersection_area,
    within_room,
)


def test_footprint_at_yaw_zero_puts_depth_along_x() -> None:
    # width 2.0, depth 0.9 at (2, 1.5); yaw 0 => front (depth) points +X.
    corners = footprint((2.0, 1.5, 0.0), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), width=2.0, depth=0.9)
    min_x, min_y, max_x, max_y = axis_bounds(corners)

    assert math.isclose(max_x - min_x, 0.9, abs_tol=1e-9)  # depth along X
    assert math.isclose(max_y - min_y, 2.0, abs_tol=1e-9)  # width along Y


def test_footprint_applies_positive_scale() -> None:
    corners = footprint((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (2.0, 1.0, 1.0), width=1.0, depth=1.0)
    min_x, min_y, max_x, max_y = axis_bounds(corners)
    assert math.isclose(max_y - min_y, 2.0, abs_tol=1e-9)  # width scaled x2 (along Y at yaw 0)


def test_within_room_accepts_inside_and_rejects_outside() -> None:
    inside = footprint((2.0, 1.5, 0.0), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), width=1.0, depth=1.0)
    outside = footprint((3.9, 1.5, 0.0), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), width=1.0, depth=1.0)

    assert within_room(inside, 4.0, 3.0)
    assert not within_room(outside, 4.0, 3.0)


def test_intersection_area_overlap_disjoint_and_touching() -> None:
    a = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    overlap = [(0.5, 0.5), (1.5, 0.5), (1.5, 1.5), (0.5, 1.5)]
    disjoint = [(2.0, 2.0), (3.0, 2.0), (3.0, 3.0), (2.0, 3.0)]
    touching = [(1.0, 0.0), (2.0, 0.0), (2.0, 1.0), (1.0, 1.0)]

    assert math.isclose(intersection_area(a, overlap), 0.25, abs_tol=1e-9)
    assert intersection_area(a, disjoint) == 0.0
    assert intersection_area(a, touching) < 1e-9  # shared edge, zero area


def test_door_clear_zone_extends_inward_from_nearest_wall() -> None:
    # Door centred on the bottom wall (y=0) of a 4x3 room, opening width 0.9.
    zone = door_clear_zone((2.0, 0.0), 4.0, 3.0, opening_width=0.9)
    min_x, min_y, max_x, max_y = axis_bounds(zone)

    assert math.isclose(min_x, 2.0 - 0.45, abs_tol=1e-9)
    assert math.isclose(max_x, 2.0 + 0.45, abs_tol=1e-9)
    assert math.isclose(min_y, 0.0, abs_tol=1e-9)
    assert math.isclose(max_y, 0.6, abs_tol=1e-9)  # 0.60 m inward

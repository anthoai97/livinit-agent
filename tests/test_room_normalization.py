"""Seam 3: deterministic room normalization and rectangle rejection."""

from __future__ import annotations

from typing import Any

from livinit_agent.contracts.studio import RoomGeometry
from livinit_agent.domain.room import NormalizedRoom, RoomRejection, normalize_room

from .factories import door, rectangular_geometry


def _geometry(**overrides: Any) -> RoomGeometry:
    payload = rectangular_geometry()
    payload.update(overrides)
    return RoomGeometry.model_validate(payload)


def test_canonical_rectangle_normalizes() -> None:
    result = normalize_room(_geometry())

    assert isinstance(result, NormalizedRoom)
    assert (result.width, result.depth, result.wall_height) == (4.0, 3.0, 2.5)
    assert result.vertices == ((0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0))


def test_cyclic_and_reversed_orderings_normalize_to_the_same_room() -> None:
    canonical = normalize_room(_geometry())
    cyclic = normalize_room(
        _geometry(room_vertices=[[4.0, 0.0], [4.0, 3.0], [0.0, 3.0], [0.0, 0.0]])
    )
    reversed_ = normalize_room(
        _geometry(room_vertices=[[0.0, 0.0], [0.0, 3.0], [4.0, 3.0], [4.0, 0.0]])
    )

    assert cyclic == canonical
    assert reversed_ == canonical


def test_non_rectangular_polygon_is_rejected() -> None:
    l_shape = normalize_room(
        _geometry(
            room_vertices=[[0, 0], [4, 0], [4, 3], [2, 3], [2, 5], [0, 5]],
        )
    )
    assert isinstance(l_shape, RoomRejection)
    assert l_shape.code == "unsupported_room_shape"


def test_self_intersecting_ordering_is_rejected() -> None:
    bowtie = normalize_room(
        _geometry(room_vertices=[[0.0, 0.0], [4.0, 3.0], [4.0, 0.0], [0.0, 3.0]])
    )
    assert isinstance(bowtie, RoomRejection)
    assert bowtie.code == "unsupported_room_shape"


def test_vertices_not_matching_room_area_are_rejected() -> None:
    mismatched = normalize_room(
        _geometry(room_vertices=[[0.0, 0.0], [4.0, 0.0], [4.0, 3.0], [0.5, 3.0]])
    )
    assert isinstance(mismatched, RoomRejection)
    assert mismatched.code == "unsupported_room_shape"


def test_non_positive_dimensions_are_rejected() -> None:
    result = normalize_room(
        _geometry(room_area=[0.0, 3.0], room_vertices=[[0, 0], [0, 0], [0, 3], [0, 3]])
    )
    assert isinstance(result, RoomRejection)
    assert result.code == "invalid_room_dimensions"


def test_non_finite_wall_height_is_rejected() -> None:
    result = normalize_room(_geometry(wall_height=float("inf")))
    assert isinstance(result, RoomRejection)
    assert result.code == "invalid_room_dimensions"


def test_opening_with_non_positive_dimension_is_rejected() -> None:
    result = normalize_room(_geometry(room_doors=[door(width=0.0)]))
    assert isinstance(result, RoomRejection)
    assert result.code == "invalid_opening"


def test_door_on_the_wall_is_accepted() -> None:
    result = normalize_room(_geometry(room_doors=[door(center=(2.0, 0.0), width=0.9)]))
    assert isinstance(result, NormalizedRoom)


def test_door_off_any_wall_is_rejected() -> None:
    result = normalize_room(_geometry(room_doors=[door(center=(2.0, 0.5), width=0.9)]))
    assert isinstance(result, RoomRejection)
    assert result.code == "invalid_opening"


def test_door_overflowing_the_wall_interval_is_rejected() -> None:
    # Centred at x=0.3 with width 0.9 -> spans x in [-0.15, 0.75], past the corner.
    result = normalize_room(_geometry(room_doors=[door(center=(0.3, 0.0), width=0.9)]))
    assert isinstance(result, RoomRejection)
    assert result.code == "invalid_opening"

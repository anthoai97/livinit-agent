"""Seam 4: the canonical Baseline Design digest is deterministic and content-sensitive."""

from __future__ import annotations

from typing import Any

from livinit_agent.contracts.studio import StudioDesignDocument
from livinit_agent.domain.digest import baseline_digest

from .factories import furnished_document, studio_document


def _digest(payload: dict[str, Any]) -> str:
    return baseline_digest(StudioDesignDocument.model_validate(payload))


def test_digest_is_a_sha256_hex_string() -> None:
    digest = _digest(studio_document())
    assert len(digest) == 64
    assert all(c in "0123456789abcdef" for c in digest)


def test_digest_is_deterministic() -> None:
    assert _digest(studio_document()) == _digest(studio_document())


def test_digest_ignores_input_key_ordering() -> None:
    payload = studio_document()
    reordered = {key: payload[key] for key in reversed(list(payload))}
    assert _digest(payload) == _digest(reordered)


def test_digest_changes_when_a_field_changes() -> None:
    a = studio_document(
        geometry={
            "room_area": [4.0, 3.0],
            "room_vertices": [[0, 0], [4, 0], [4, 3], [0, 3]],
            "wall_height": 2.5,
            "room_doors": [],
            "room_windows": [],
        }
    )
    b = studio_document(
        geometry={
            "room_area": [4.0, 3.0],
            "room_vertices": [[0, 0], [4, 0], [4, 3], [0, 3]],
            "wall_height": 2.7,  # only difference
            "room_doors": [],
            "room_windows": [],
        }
    )
    assert _digest(a) != _digest(b)


def test_digest_preserves_array_order() -> None:
    forward = studio_document(
        geometry={
            "room_area": [4.0, 3.0],
            "room_vertices": [[0, 0], [4, 0], [4, 3], [0, 3]],
            "wall_height": 2.5,
            "room_doors": [],
            "room_windows": [],
        }
    )
    rotated = studio_document(
        geometry={
            "room_area": [4.0, 3.0],
            "room_vertices": [[4, 0], [4, 3], [0, 3], [0, 0]],  # same rectangle, rotated order
            "wall_height": 2.5,
            "room_doors": [],
            "room_windows": [],
        }
    )
    assert _digest(forward) != _digest(rotated)


def test_digest_distinguishes_empty_and_furnished_rooms() -> None:
    assert _digest(studio_document()) != _digest(furnished_document())

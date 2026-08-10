"""Seam 2: the `studio-design.v2` document contract parses and round-trips."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from livinit_agent.contracts.studio import StudioDesignDocument

from .factories import furnished_document, studio_document


def test_valid_empty_room_document_parses_and_round_trips() -> None:
    payload = studio_document()

    doc = StudioDesignDocument.model_validate(payload)

    # Re-serialising the validated model and re-validating must be a fixpoint.
    assert StudioDesignDocument.model_validate(doc.model_dump(mode="json")) == doc


def test_valid_furnished_document_preserves_entities() -> None:
    payload = furnished_document(entity_id="ent-1")

    doc = StudioDesignDocument.model_validate(payload)

    assert set(doc.entities) == {"ent-1"}
    assert doc.entities["ent-1"].asset_snapshot.width == 2.0


def test_missing_room_is_rejected() -> None:
    payload = studio_document()
    del payload["room"]

    with pytest.raises(ValidationError):
        StudioDesignDocument.model_validate(payload)


def test_wrong_schema_version_is_rejected() -> None:
    payload = studio_document()
    payload["schema_version"] = "studio-design.v1"

    with pytest.raises(ValidationError):
        StudioDesignDocument.model_validate(payload)


def test_room_area_must_be_a_pair() -> None:
    payload = studio_document()
    payload["room"]["geometry"]["room_area"] = [4.0, 3.0, 1.0]

    with pytest.raises(ValidationError):
        StudioDesignDocument.model_validate(payload)

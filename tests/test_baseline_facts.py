"""Issue 01: unusable baseline Product facts are rejected before classification.

A baseline Product Instance must carry a usable Product Snapshot (positive, finite
width/depth/height) and a usable transform (finite position and rotation, positive
finite scale) so the later spatial checks are meaningful (``docs/VALIDATION.md``).
"""

from __future__ import annotations

from typing import Any

from livinit_agent.contracts.studio import StudioDesignDocument
from livinit_agent.domain.baseline import BaselineRejection, check_baseline_products

from .factories import asset_snapshot, design_entity, furnished_document, studio_document

_INF = float("inf")
_NAN = float("nan")


def _doc(entity: dict[str, Any]) -> StudioDesignDocument:
    return StudioDesignDocument.model_validate(studio_document(entities={"ent-1": entity}))


def test_usable_baseline_products_are_accepted() -> None:
    document = StudioDesignDocument.model_validate(furnished_document())
    assert check_baseline_products(document) is None


def test_empty_baseline_is_accepted() -> None:
    document = StudioDesignDocument.model_validate(studio_document())
    assert check_baseline_products(document) is None


def test_zero_width_snapshot_is_rejected() -> None:
    document = _doc(design_entity(snapshot=asset_snapshot(width=0.0)))
    rejection = check_baseline_products(document)
    assert isinstance(rejection, BaselineRejection)
    assert rejection.code == "invalid_product_facts"


def test_negative_depth_snapshot_is_rejected() -> None:
    document = _doc(design_entity(snapshot=asset_snapshot(depth=-1.0)))
    rejection = check_baseline_products(document)
    assert isinstance(rejection, BaselineRejection)
    assert rejection.code == "invalid_product_facts"


def test_non_finite_height_snapshot_is_rejected() -> None:
    document = _doc(design_entity(snapshot=asset_snapshot(height=_INF)))
    rejection = check_baseline_products(document)
    assert isinstance(rejection, BaselineRejection)
    assert rejection.code == "invalid_product_facts"


def test_non_finite_position_is_rejected() -> None:
    document = _doc(design_entity(position=(_NAN, 1.5, 0.0)))
    rejection = check_baseline_products(document)
    assert isinstance(rejection, BaselineRejection)
    assert rejection.code == "invalid_product_facts"


def test_non_finite_rotation_is_rejected() -> None:
    document = _doc(design_entity(rotation=(0.0, 0.0, _INF)))
    rejection = check_baseline_products(document)
    assert isinstance(rejection, BaselineRejection)
    assert rejection.code == "invalid_product_facts"


def test_zero_scale_is_rejected() -> None:
    document = _doc(design_entity(scale=(0.0, 1.0, 1.0)))
    rejection = check_baseline_products(document)
    assert isinstance(rejection, BaselineRejection)
    assert rejection.code == "invalid_product_facts"


def test_negative_scale_is_rejected() -> None:
    document = _doc(design_entity(scale=(1.0, -1.0, 1.0)))
    rejection = check_baseline_products(document)
    assert isinstance(rejection, BaselineRejection)
    assert rejection.code == "invalid_product_facts"


def test_non_finite_scale_is_rejected() -> None:
    document = _doc(design_entity(scale=(1.0, 1.0, _INF)))
    rejection = check_baseline_products(document)
    assert isinstance(rejection, BaselineRejection)
    assert rejection.code == "invalid_product_facts"

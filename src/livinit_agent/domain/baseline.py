"""Deterministic baseline Product-fact checks (input trust boundary).

The caller-owned baseline is authoritative, but its Product facts must still be
*usable* for the spatial checks that run later: every baseline Product Instance
needs a Product Snapshot with positive finite width, depth, and height, and a
transform with finite position and rotation components and a positive finite
scale. Unusable baseline Product facts are ``invalid_input`` before classification,
exactly like an unsupported Room (see ``docs/VALIDATION.md``). Missing numbers are
never interpreted as zero; a non-finite value is unusable, not large.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from livinit_agent.contracts.studio import StudioDesignDocument, Vec3


@dataclass(frozen=True)
class BaselineRejection:
    code: str
    message: str


def _finite(value: float) -> bool:
    return math.isfinite(value)


def _finite_positive(value: float) -> bool:
    return math.isfinite(value) and value > 0.0


def _finite_vec(vec: Vec3) -> bool:
    return all(_finite(component) for component in vec)


def _positive_vec(vec: Vec3) -> bool:
    return all(_finite_positive(component) for component in vec)


def check_baseline_products(document: StudioDesignDocument) -> BaselineRejection | None:
    """Return a rejection for the first unusable baseline Product fact, else ``None``."""
    for entity_id, entity in document.entities.items():
        snapshot = entity.asset_snapshot
        if not (
            _finite_positive(snapshot.width)
            and _finite_positive(snapshot.depth)
            and _finite_positive(snapshot.height)
        ):
            return BaselineRejection(
                "invalid_product_facts",
                f"Product Instance {entity_id} has a Product Snapshot without positive, "
                "finite width, depth, and height.",
            )

        transform = entity.transform
        if not (
            _finite_vec(transform.position)
            and _finite_vec(transform.rotation)
            and _positive_vec(transform.scale)
        ):
            return BaselineRejection(
                "invalid_product_facts",
                f"Product Instance {entity_id} has a transform with a non-finite "
                "position or rotation, or a non-positive scale.",
            )
    return None

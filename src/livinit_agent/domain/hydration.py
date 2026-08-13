"""Deterministic Product hydration and Catalog Eligibility (post-proposal).

After the Designer returns a ``new_design`` proposal, deterministic code — not the
model — freshly hydrates every model-selected identity and owns Catalog Eligibility
(``docs/ARCHITECTURE.md``, ``docs/VALIDATION.md``). Model-provided dimensions,
price, eligibility, and durable references are ignored: the authoritative Product
Snapshot is built from the hydrated facts.

An invented (not-in-catalog) or ineligible identity is a repairable Validation
Issue. A catalog transport failure raises :class:`CatalogTransportError` from the
seam and is *not* caught here — the graph maps it to ``run_failed`` without
consuming Candidate repair.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field

from livinit_agent.catalog import HydratedProduct, ProductCatalog
from livinit_agent.contracts.io import ValidationIssue
from livinit_agent.contracts.studio import AssetSnapshot
from livinit_agent.runtime_limits import call_catalog


def _finite_positive(value: float) -> bool:
    return math.isfinite(value) and value > 0.0


def is_eligible(hydrated: HydratedProduct) -> bool:
    """Catalog Eligibility over fresh durable facts (never a stock claim)."""
    return (
        not hydrated.deleted
        and bool(hydrated.product_id)
        and bool(hydrated.model_ref)
        and _finite_positive(hydrated.width)
        and _finite_positive(hydrated.depth)
        and _finite_positive(hydrated.height)
    )


def to_snapshot(hydrated: HydratedProduct) -> AssetSnapshot:
    """Build the authoritative Product Snapshot from hydrated facts only."""
    return AssetSnapshot(
        asset_id=hydrated.product_id,
        name=hydrated.name,
        model_ref=hydrated.model_ref,
        width=hydrated.width,
        depth=hydrated.depth,
        height=hydrated.height,
        category=hydrated.category,
        price_amount=hydrated.price_amount,
        currency=hydrated.currency,
        description=hydrated.description,
        style=hydrated.style,
    )


@dataclass
class HydrationResult:
    """Eligible Product Snapshots keyed by durable identity, plus repairable issues."""

    snapshots: dict[str, AssetSnapshot] = field(default_factory=dict)
    issues: list[ValidationIssue] = field(default_factory=list)


def hydrate_selected(catalog: ProductCatalog, product_ids: Iterable[str]) -> HydrationResult:
    """Freshly hydrate each unique selected identity; collect eligible snapshots.

    Raises :class:`CatalogTransportError` (from the seam) on a transport failure.
    """
    result = HydrationResult()
    for product_id in dict.fromkeys(product_ids):  # unique, order-preserving
        hydrated = _hydrate_one(catalog, product_id)
        if hydrated is None:
            result.issues.append(
                ValidationIssue(
                    rule="unknown_product",
                    identities=[product_id],
                    evidence="not present in the catalog",
                    explanation=f"Selected Product {product_id} is not in the catalog "
                    "(invented or removed).",
                )
            )
            continue
        if not is_eligible(hydrated):
            result.issues.append(
                ValidationIssue(
                    rule="catalog_eligibility",
                    identities=[product_id],
                    evidence="ineligible after fresh hydration",
                    explanation=f"Selected Product {product_id} is not Catalog Eligible "
                    "(deleted, model-missing, dead-linked, or unusable dimensions).",
                )
            )
            continue
        result.snapshots[product_id] = to_snapshot(hydrated)
    return result


def _hydrate_one(catalog: ProductCatalog, product_id: str) -> HydratedProduct | None:
    """Bound one durable-fact lookup while retaining its exact selected identity."""
    return call_catalog(lambda: catalog.hydrate(product_id))

"""The Product catalog seam.

The second seam with two real implementations (see ``docs/ARCHITECTURE.md``): the
supplied RAG/catalog source at runtime, and an in-memory catalog in tests. The seam
exposes two model-facing operations behind the Designer's Product tools —
``search`` and ``get_details`` (compact facts only) — plus deterministic ``hydrate``
of durable identities used *after* the Designer returns.

Compact tool results never expose credentials, raw rows, embeddings, retrieval
scores, eligibility flags, or stock claims (``docs/SPEC.md`` acceptance 16). A
transport failure raises :class:`CatalogTransportError`, which the graph maps to
``run_failed`` without consuming Candidate repair — distinct from a missing or
ineligible identity, which is a deterministic (repairable) proposal issue.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Protocol

from pydantic import BaseModel


class CatalogTransportError(Exception):
    """The catalog could not be reached or read (an infrastructure failure)."""


@dataclass(frozen=True)
class CatalogRecord:
    """A full catalog row. Private to the catalog; never returned to the model as-is.

    ``deleted`` and an empty ``model_ref`` (dead-linked / model-missing) are the
    eligibility signals the deterministic hydration path reads; the model never sees
    them.
    """

    product_id: str
    name: str
    model_ref: str
    width: float
    depth: float
    height: float
    category: str | None = None
    price_amount: str | None = None
    currency: str | None = None
    description: str | None = None
    style: str | None = None
    keywords: tuple[str, ...] = ()
    deleted: bool = False


class CatalogProduct(BaseModel):
    """Compact, model-visible Product facts returned by the Product tools."""

    product_id: str
    name: str
    category: str | None = None
    width: float
    depth: float
    height: float
    price_amount: str | None = None
    currency: str | None = None
    description: str | None = None
    style: str | None = None


@dataclass(frozen=True)
class HydratedProduct:
    """Authoritative durable Product facts for deterministic Candidate construction.

    Carries the eligibility evidence (``deleted``, ``model_ref``) so deterministic
    code — not the model — decides Catalog Eligibility.
    """

    product_id: str
    name: str
    model_ref: str
    width: float
    depth: float
    height: float
    category: str | None = None
    price_amount: str | None = None
    currency: str | None = None
    description: str | None = None
    style: str | None = None
    deleted: bool = False


class ProductCatalog(Protocol):
    def search(
        self,
        query: str,
        *,
        max_price_usd: Decimal | None = None,
        max_width: float | None = None,
        max_depth: float | None = None,
    ) -> list[CatalogProduct]:
        """Return a bounded pool of eligible, filtered, compact Product facts."""
        ...

    def get_details(self, product_id: str) -> CatalogProduct | None:
        """Return compact facts for one eligible durable identity, or ``None``."""
        ...

    def hydrate(self, product_id: str) -> HydratedProduct | None:
        """Return authoritative durable facts for a present identity, or ``None``.

        Independent of retrieval score. Present-but-ineligible records still
        hydrate so the deterministic eligibility check can name the specific issue;
        a truly unknown identity returns ``None``.
        """
        ...


def _to_decimal(amount: str | None) -> Decimal | None:
    if amount is None:
        return None
    try:
        return Decimal(amount)
    except InvalidOperation:
        return None


def _finite_positive(value: float) -> bool:
    return math.isfinite(value) and value > 0.0


def _is_eligible(record: CatalogRecord) -> bool:
    """Catalog Eligibility: durable id, usable model ref, positive finite dims, live.

    Uses the same finite-and-positive dimension test as the deterministic
    post-proposal check in ``domain.hydration`` so a record can never pass search
    only to fail hydration.
    """
    return (
        not record.deleted
        and bool(record.product_id)
        and bool(record.model_ref)
        and _finite_positive(record.width)
        and _finite_positive(record.depth)
        and _finite_positive(record.height)
    )


def _compact(record: CatalogRecord) -> CatalogProduct:
    return CatalogProduct(
        product_id=record.product_id,
        name=record.name,
        category=record.category,
        width=record.width,
        depth=record.depth,
        height=record.height,
        price_amount=record.price_amount,
        currency=record.currency,
        description=record.description,
        style=record.style,
    )


def _haystack(record: CatalogRecord) -> str:
    parts = [record.name, record.category or "", record.description or "", *record.keywords]
    return " ".join(parts).lower()


class InMemoryCatalog:
    """A deterministic in-memory :class:`ProductCatalog` for tests and local runs."""

    SEARCH_LIMIT = 8

    def __init__(self, records: list[CatalogRecord]) -> None:
        self._records = list(records)

    def search(
        self,
        query: str,
        *,
        max_price_usd: Decimal | None = None,
        max_width: float | None = None,
        max_depth: float | None = None,
    ) -> list[CatalogProduct]:
        terms = [term for term in query.lower().split() if term]
        scored: list[tuple[int, CatalogProduct]] = []
        for record in self._records:
            if not _is_eligible(record):  # reapply Catalog Eligibility
                continue
            if max_width is not None and record.width > max_width:
                continue
            if max_depth is not None and record.depth > max_depth:
                continue
            if max_price_usd is not None:
                price = _to_decimal(record.price_amount)
                if price is None or price > max_price_usd:
                    continue
            haystack = _haystack(record)
            score = sum(1 for term in terms if term in haystack)
            if terms and score == 0:
                continue
            scored.append((score, _compact(record)))
        # Stable order: score desc, then original catalog order (deterministic).
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [product for _, product in scored[: self.SEARCH_LIMIT]]

    def get_details(self, product_id: str) -> CatalogProduct | None:
        for record in self._records:
            if record.product_id == product_id:
                return _compact(record) if _is_eligible(record) else None
        return None

    def hydrate(self, product_id: str) -> HydratedProduct | None:
        for record in self._records:
            if record.product_id == product_id:
                return HydratedProduct(
                    product_id=record.product_id,
                    name=record.name,
                    model_ref=record.model_ref,
                    width=record.width,
                    depth=record.depth,
                    height=record.height,
                    category=record.category,
                    price_amount=record.price_amount,
                    currency=record.currency,
                    description=record.description,
                    style=record.style,
                    deleted=record.deleted,
                )
        return None


def build_catalog() -> ProductCatalog:
    """Build the runtime Product catalog seam.

    The first slice ships an in-memory catalog; ticket 07 replaces this with the
    supplied RAG/catalog Adapter behind the same :class:`ProductCatalog` seam
    without changing the Designer or Module. It starts empty until that Adapter (or
    a seeded fixture) is wired.
    """
    return InMemoryCatalog([])

"""Issue 06/07: the in-memory Product catalog seam.

The catalog exposes a bounded semantic search and durable-identity hydration.
Compact tool results never leak internal rows, eligibility flags, retrieval order,
or credentials; hydration returns authoritative durable facts for deterministic
Candidate construction. The runtime RAG adapter (ticket 07) satisfies the same seam.
"""

from __future__ import annotations

from decimal import Decimal

import pytest

from livinit_agent.catalog import (
    CatalogProduct,
    CatalogRecord,
    CatalogTransportError,
    HydratedProduct,
    InMemoryCatalog,
    ProductCatalog,
)


def _records() -> list[CatalogRecord]:
    return [
        CatalogRecord(
            product_id="p-sofa",
            name="Two-Seat Sofa",
            model_ref="model://sofa",
            width=2.0,
            depth=0.9,
            height=0.8,
            category="sofa",
            price_amount="499.00",
            currency="USD",
            keywords=("sofa", "seating", "couch"),
        ),
        CatalogRecord(
            product_id="p-rug",
            name="Wool Rug",
            model_ref="model://rug",
            width=1.6,
            depth=1.0,
            height=0.02,
            category="rug",
            price_amount="120.00",
            currency="USD",
            keywords=("rug", "floor"),
        ),
        CatalogRecord(  # ineligible: dead-linked (empty model_ref)
            product_id="p-broken",
            name="Broken Lamp",
            model_ref="",
            width=0.3,
            depth=0.3,
            height=1.4,
            category="lamp",
            price_amount="60.00",
            currency="USD",
            keywords=("lamp", "light"),
        ),
        CatalogRecord(  # ineligible: deleted
            product_id="p-deleted",
            name="Retired Chair",
            model_ref="model://chair",
            width=0.6,
            depth=0.6,
            height=0.9,
            category="chair",
            price_amount="90.00",
            currency="USD",
            keywords=("chair", "seating"),
            deleted=True,
        ),
    ]


def _catalog() -> InMemoryCatalog:
    return InMemoryCatalog(_records())


def test_in_memory_catalog_satisfies_the_protocol() -> None:
    catalog: ProductCatalog = _catalog()
    assert catalog is not None


def test_search_returns_compact_facts_only() -> None:
    results = _catalog().search("comfortable sofa")
    assert results
    product = results[0]
    assert isinstance(product, CatalogProduct)
    # Compact facts only — no model_ref, no eligibility flags, no raw record.
    fields = set(CatalogProduct.model_fields)
    assert "model_ref" not in fields
    assert "deleted" not in fields
    assert "keywords" not in fields
    assert product.product_id == "p-sofa"


def test_search_drops_ineligible_records() -> None:
    ids = {p.product_id for p in _catalog().search("lamp chair sofa rug")}
    assert "p-broken" not in ids  # dead-linked
    assert "p-deleted" not in ids  # deleted
    assert {"p-sofa", "p-rug"} & ids


def test_search_applies_price_and_dimension_filters() -> None:
    cheap = _catalog().search("sofa rug", max_price_usd=Decimal("200"))
    assert {p.product_id for p in cheap} == {"p-rug"}  # sofa is 499
    narrow = _catalog().search("sofa rug", max_width=1.8)
    assert {p.product_id for p in narrow} == {"p-rug"}  # sofa is 2.0 wide


def test_search_is_bounded() -> None:
    many = [
        CatalogRecord(
            product_id=f"p-{i}",
            name=f"Sofa {i}",
            model_ref=f"model://{i}",
            width=1.0,
            depth=1.0,
            height=1.0,
            category="sofa",
            keywords=("sofa",),
        )
        for i in range(50)
    ]
    results = InMemoryCatalog(many).search("sofa")
    assert 0 < len(results) <= InMemoryCatalog.SEARCH_LIMIT


def test_get_details_returns_eligible_product_or_none() -> None:
    catalog = _catalog()
    assert catalog.get_details("p-sofa") is not None
    assert catalog.get_details("p-broken") is None  # ineligible
    assert catalog.get_details("p-missing") is None  # unknown


def test_hydrate_returns_durable_facts_for_any_present_record() -> None:
    catalog = _catalog()
    hydrated = catalog.hydrate("p-sofa")
    assert hydrated is not None
    assert hydrated.product_id == "p-sofa"
    assert hydrated.model_ref == "model://sofa"
    assert hydrated.width == 2.0
    # Present but ineligible records still hydrate (deterministic eligibility decides).
    assert catalog.hydrate("p-deleted") is not None
    assert catalog.hydrate("p-broken") is not None
    # Truly unknown identities cannot be hydrated.
    assert catalog.hydrate("p-missing") is None


def test_a_broken_catalog_raises_transport_error() -> None:
    class _BrokenCatalog(InMemoryCatalog):
        def hydrate(self, product_id: str) -> HydratedProduct | None:
            raise CatalogTransportError("catalog unavailable")

    with pytest.raises(CatalogTransportError):
        _BrokenCatalog(_records()).hydrate("p-sofa")

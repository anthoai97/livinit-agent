"""Issue 07: the runtime JSON-file catalog Adapter behind the ProductCatalog seam.

The Adapter must satisfy exactly the search/detail/hydrate behavior the in-memory
catalog is tested against, keep results compact, and map any read/parse failure to
:class:`CatalogTransportError` (which the graph turns into ``run_failed`` without
consuming Candidate repair).
"""

from __future__ import annotations

import json
from dataclasses import asdict
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from livinit_agent.catalog import (
    CatalogProduct,
    CatalogRecord,
    CatalogTransportError,
    InMemoryCatalog,
    JsonFileCatalog,
    ProductCatalog,
    build_catalog,
)
from livinit_agent.classify import Classification
from livinit_agent.designer import NewDesignProposal, Placement, SelectedProduct
from livinit_agent.graph import build_design_conversation

from .factories import catalog_records, studio_document
from .scripted_model import ScriptedDesigner, ScriptedStructuredModel


def _write_catalog(path: Path, records: list[CatalogRecord]) -> None:
    path.write_text(json.dumps([asdict(record) for record in records]), encoding="utf-8")


@pytest.fixture(params=["in_memory", "json_file"])
def catalog(request: pytest.FixtureRequest, tmp_path: Path) -> ProductCatalog:
    """The same catalog data behind both seam implementations."""
    records = catalog_records()
    if request.param == "in_memory":
        return InMemoryCatalog(records)
    path = tmp_path / "catalog.json"
    _write_catalog(path, records)
    return JsonFileCatalog(path)


# --- Shared contract: both implementations behave identically ---------------------


def test_search_returns_compact_eligible_facts(catalog: ProductCatalog) -> None:
    results = catalog.search("comfortable sofa")
    assert results
    assert all(isinstance(product, CatalogProduct) for product in results)
    assert "p-sofa" in {product.product_id for product in results}


def test_search_drops_ineligible_records(catalog: ProductCatalog) -> None:
    ids = {product.product_id for product in catalog.search("lamp chair sofa rug")}
    assert "p-broken" not in ids  # dead-linked
    assert "p-deleted" not in ids  # deleted


def test_search_with_no_eligible_results_is_empty(catalog: ProductCatalog) -> None:
    assert catalog.search("zzz-nonexistent-term") == []


def test_search_applies_price_and_dimension_filters(catalog: ProductCatalog) -> None:
    cheap = catalog.search("sofa rug", max_price_usd=Decimal("200"))
    assert {product.product_id for product in cheap} == {"p-rug"}
    narrow = catalog.search("sofa rug", max_width=1.8)
    assert {product.product_id for product in narrow} == {"p-rug"}


def test_get_details_returns_eligible_or_none(catalog: ProductCatalog) -> None:
    assert catalog.get_details("p-sofa") is not None
    assert catalog.get_details("p-broken") is None  # ineligible product fact
    assert catalog.get_details("p-missing") is None


def test_hydrate_returns_durable_facts_or_none(catalog: ProductCatalog) -> None:
    hydrated = catalog.hydrate("p-sofa")
    assert hydrated is not None
    assert hydrated.model_ref == "model://sofa"
    assert catalog.hydrate("p-missing") is None


# --- JsonFileCatalog transport failures -------------------------------------------


def test_missing_file_raises_transport_error(tmp_path: Path) -> None:
    catalog = JsonFileCatalog(tmp_path / "does-not-exist.json")
    with pytest.raises(CatalogTransportError):
        catalog.search("sofa")
    with pytest.raises(CatalogTransportError):
        catalog.hydrate("p-sofa")


def test_malformed_file_raises_transport_error(tmp_path: Path) -> None:
    path = tmp_path / "catalog.json"
    path.write_text("{ not valid json", encoding="utf-8")
    with pytest.raises(CatalogTransportError):
        JsonFileCatalog(path).search("sofa")


def test_non_array_file_raises_transport_error(tmp_path: Path) -> None:
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps({"product_id": "x"}), encoding="utf-8")
    with pytest.raises(CatalogTransportError):
        JsonFileCatalog(path).hydrate("x")


# --- The tracked runtime catalog file ---------------------------------------------


def test_shipped_catalog_file_loads_eligible_products() -> None:
    catalog = build_catalog()  # reads the tracked config/catalog.json
    results = catalog.search("sofa")
    assert results
    assert "sofa-2seat-linen" in {product.product_id for product in results}
    # Compact facts only — no model_ref field is exposed to the model.
    assert "model_ref" not in set(CatalogProduct.model_fields)


# --- Integration: a Validated Candidate through the runtime Adapter ----------------


def test_new_design_through_runtime_adapter_returns_validated_candidate(tmp_path: Path) -> None:
    _write_catalog(tmp_path / "catalog.json", catalog_records())
    adapter = JsonFileCatalog(tmp_path / "catalog.json")

    model = ScriptedStructuredModel([Classification(action="new_design")])
    designer = ScriptedDesigner(
        new_design=NewDesignProposal(
            design_direction="cosy",
            selections=[
                SelectedProduct(
                    product_id="p-sofa",
                    quantity=1,
                    purpose="seating",
                    placements=[Placement(position=(2.0, 1.5, 0.0))],
                )
            ],
        )
    )
    module = build_design_conversation(model=model, designer=designer, catalog=adapter).compile(
        checkpointer=InMemorySaver()
    )
    state = module.invoke(
        {"message": "design a cosy room", "baseline": studio_document(), "baseline_revision": 0},
        config={"configurable": {"thread_id": "t"}},
    )
    result: dict[str, Any] = state["result"]
    assert result["result"] == "validated_candidate"
    add = next(op for op in result["batch"]["operations"] if op["type"] == "asset_add")
    assert add["asset_id"] == "p-sofa"

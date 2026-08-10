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
    PostgresRagCatalog,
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


# --- PostgreSQL RAG adapter --------------------------------------------------------


class _FakeEmbeddings:
    def __init__(self, vector: list[float]) -> None:
        self._vector = vector
        self.queries: list[str] = []

    def embed_query(self, query: str) -> list[float]:
        self.queries.append(query)
        return self._vector


class _FakeCursor:
    def __init__(self, rows: list[dict[str, object]]) -> None:
        self._rows = rows
        self.statement = ""
        self.parameters: tuple[object, ...] = ()

    def __enter__(self) -> _FakeCursor:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def execute(self, statement: str, parameters: tuple[object, ...]) -> None:
        self.statement = statement
        self.parameters = parameters

    def fetchall(self) -> list[dict[str, object]]:
        return self._rows


class _FakeConnection:
    def __init__(self, rows: list[dict[str, object]]) -> None:
        self.cursor_instance = _FakeCursor(rows)
        self.closed = False

    def cursor(self) -> _FakeCursor:
        return self.cursor_instance

    def close(self) -> None:
        self.closed = True


def _rag_row(*, deleted: bool = False) -> dict[str, object]:
    return {
        "product_id": "p-rag-sofa",
        "name": "RAG sofa",
        "model_ref": "model://rag-sofa",
        "width": 2.1,
        "depth": 0.9,
        "height": 0.8,
        "category": "sofa",
        "price_amount": Decimal("900"),
        "description": "A linen sofa",
        "style": "modern",
        "deleted": deleted,
    }


def test_postgres_rag_catalog_searches_the_pipeline_vector_index() -> None:
    connection = _FakeConnection([_rag_row(), _rag_row(deleted=True)])
    embeddings = _FakeEmbeddings([0.5, -0.5])
    catalog = PostgresRagCatalog(
        "postgresql://example",
        embeddings=embeddings,
        connect=lambda _: connection,
        embedding_dimensions=2,
    )

    results = catalog.search("comfortable linen sofa", max_width=2.5)

    assert [product.product_id for product in results] == ["p-rag-sofa"]
    assert embeddings.queries == ["task: search result | query: comfortable linen sofa"]
    assert "FROM pipeline.asset_embeddings AS embeddings" in connection.cursor_instance.statement
    assert "JOIN pipeline.pipeline_assets AS catalog" in connection.cursor_instance.statement
    assert "embeddings.embedding <=> %s::vector" in connection.cursor_instance.statement
    assert connection.cursor_instance.parameters[-2:] == ("[0.5,-0.5]", 8)
    assert connection.closed is True


def test_postgres_rag_catalog_types_optional_null_search_filters() -> None:
    connection = _FakeConnection([_rag_row()])
    catalog = PostgresRagCatalog(
        "postgresql://example",
        embeddings=_FakeEmbeddings([0.5, -0.5]),
        connect=lambda _: connection,
        embedding_dimensions=2,
    )

    catalog.search("small coffee table")

    statement = connection.cursor_instance.statement
    assert "(%s::real IS NULL OR catalog.price <= %s::real)" in statement
    assert "(%s::real IS NULL OR catalog.width <= %s::real)" in statement
    assert "(%s::real IS NULL OR catalog.depth <= %s::real)" in statement
    assert connection.cursor_instance.parameters[:6] == (None, None, None, None, None, None)


def test_postgres_rag_catalog_rehydrates_authoritative_product_facts() -> None:
    connection = _FakeConnection([_rag_row()])
    catalog = PostgresRagCatalog("postgresql://example", connect=lambda _: connection)

    detail = catalog.get_details("p-rag-sofa")
    hydrated = catalog.hydrate("p-rag-sofa")

    assert detail is not None
    assert detail.product_id == "p-rag-sofa"
    assert hydrated is not None
    assert hydrated.model_ref == "model://rag-sofa"
    assert "WHERE catalog.asset_id::text = %s" in connection.cursor_instance.statement
    assert connection.closed is True


def test_postgres_rag_catalog_requires_an_embedding_credential(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    catalog = PostgresRagCatalog("postgresql://example")

    with pytest.raises(CatalogTransportError, match="GOOGLE_API_KEY"):
        catalog.search("sofa")


def test_build_catalog_uses_rag_when_connection_is_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RAG_CONNECTION_STRING", "postgresql://example")

    catalog = build_catalog()

    assert isinstance(catalog, PostgresRagCatalog)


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

"""The Product catalog seam.

The second seam with three real implementations (see ``docs/ARCHITECTURE.md``): a
PostgreSQL RAG catalog, a JSON-file catalog, and an in-memory catalog in tests. The
seam exposes two model-facing operations behind the Designer's Product tools —
``search`` and ``get_details`` (compact facts only) — plus deterministic ``hydrate``
of durable identities used *after* the Designer returns.

Compact tool results never expose credentials, raw rows, embeddings, retrieval
scores, eligibility flags, or stock claims (``docs/SPEC.md`` acceptance 16). A
transport failure raises :class:`CatalogTransportError`, which the graph maps to
``run_failed`` without consuming Candidate repair — distinct from a missing or
ineligible identity, which is a deterministic (repairable) proposal issue.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel

from livinit_agent.runtime_limits import RuntimeLimits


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


_CATALOG_PATH_ENV = "LIVINIT_CATALOG_PATH"
_RAG_CONNECTION_STRING_ENV = "RAG_CONNECTION_STRING"
_RAG_EMBED_MODEL_ENV = "RAG_EMBED_MODEL"
_RAG_EMBEDDING_DIMENSIONS_ENV = "RAG_EMBEDDING_DIMENSIONS"
_RAG_EMBED_MODEL_DEFAULT = "gemini-embedding-2-preview"
_RAG_EMBEDDING_DIMENSIONS_DEFAULT = 768
_RAG_QUERY_PREFIX = "task: search result | query: "


class QueryEmbedder(Protocol):
    """The small embedding surface needed by the PostgreSQL RAG adapter."""

    def embed_query(self, text: str) -> list[float]:
        """Embed one retrieval query."""
        ...


def _default_catalog_path() -> Path:
    # Repo layout: src/livinit_agent/catalog.py -> parents[2] is the repo root.
    return Path(__file__).resolve().parents[2] / "config" / "catalog.json"


def _record_from_mapping(item: Mapping[str, Any]) -> CatalogRecord:
    """Map one tracked catalog row to a :class:`CatalogRecord`.

    Structural problems (missing required keys, non-numeric dimensions) raise, so a
    malformed file becomes a transport failure. Values that are merely *ineligible*
    (empty ``model_ref``, non-positive dimensions, ``deleted``) parse fine and are
    dropped by the deterministic eligibility check, not by parsing.
    """
    return CatalogRecord(
        product_id=str(item["product_id"]),
        name=str(item["name"]),
        model_ref=str(item.get("model_ref", "")),
        width=float(item["width"]),
        depth=float(item["depth"]),
        height=float(item["height"]),
        category=item.get("category"),
        price_amount=item.get("price_amount"),
        currency=item.get("currency"),
        description=item.get("description"),
        style=item.get("style"),
        keywords=tuple(item.get("keywords", ())),
        deleted=bool(item.get("deleted", False)),
    )


class JsonFileCatalog:
    """Runtime :class:`ProductCatalog` backed by a tracked JSON catalog file.

    Records load lazily and are cached; retrieval, detail, and hydration reuse the
    in-memory engine, so this Adapter satisfies exactly the behavior the in-memory
    catalog is tested against. A missing or malformed file, or any read error,
    raises :class:`CatalogTransportError` on use — an infrastructure failure the
    graph maps to ``run_failed`` without consuming Candidate repair or exposing the
    underlying path.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._engine: InMemoryCatalog | None = None

    def _engine_or_load(self) -> InMemoryCatalog:
        if self._engine is None:
            try:
                raw = json.loads(self._path.read_text(encoding="utf-8"))
                if not isinstance(raw, list):
                    raise ValueError("catalog file must contain a JSON array of products")
                records = [_record_from_mapping(item) for item in raw]
            except (OSError, ValueError, TypeError, KeyError) as exc:
                raise CatalogTransportError("the product catalog could not be read") from exc
            self._engine = InMemoryCatalog(records)
        return self._engine

    def search(
        self,
        query: str,
        *,
        max_price_usd: Decimal | None = None,
        max_width: float | None = None,
        max_depth: float | None = None,
    ) -> list[CatalogProduct]:
        return self._engine_or_load().search(
            query, max_price_usd=max_price_usd, max_width=max_width, max_depth=max_depth
        )

    def get_details(self, product_id: str) -> CatalogProduct | None:
        return self._engine_or_load().get_details(product_id)

    def hydrate(self, product_id: str) -> HydratedProduct | None:
        return self._engine_or_load().hydrate(product_id)


class PostgresRagCatalog:
    """Read-only adapter for the companion pipeline's PostgreSQL RAG catalog.

    The pipeline persists 768-dimension Gemini embeddings in
    ``pipeline.asset_embeddings`` and the authoritative product facts in
    ``pipeline.pipeline_assets``. This adapter creates a query embedding in the
    same space, uses pgvector cosine distance to retrieve candidates, and always
    rehydrates product facts from the catalog table.
    """

    SEARCH_LIMIT = 8
    _EMBEDDINGS_TABLE = "pipeline.asset_embeddings"
    _CATALOG_TABLE = "pipeline.pipeline_assets"

    def __init__(
        self,
        connection_string: str,
        *,
        embeddings: QueryEmbedder | None = None,
        connect: Callable[[str], Any] | None = None,
        embedding_dimensions: int = _RAG_EMBEDDING_DIMENSIONS_DEFAULT,
    ) -> None:
        self._connection_string = connection_string
        self._embeddings = embeddings
        self._connect = connect or _connect_postgres
        self._embedding_dimensions = embedding_dimensions

    def search(
        self,
        query: str,
        *,
        max_price_usd: Decimal | None = None,
        max_width: float | None = None,
        max_depth: float | None = None,
    ) -> list[CatalogProduct]:
        embedding = self._embed_query(query)
        rows = self._fetch_all(
            f"""
            SELECT
                catalog.asset_id::text AS product_id,
                catalog.name,
                COALESCE(
                    NULLIF(catalog.optimized_model_url, ''),
                    NULLIF(catalog.model_url, ''),
                    ''
                ) AS model_ref,
                catalog.width,
                catalog.depth,
                catalog.height,
                catalog.category,
                catalog.price AS price_amount,
                catalog.description,
                catalog.style,
                COALESCE(catalog.is_deleted, false) OR COALESCE(catalog.model_missing, false)
                    AS deleted
            FROM {self._EMBEDDINGS_TABLE} AS embeddings
            JOIN {self._CATALOG_TABLE} AS catalog ON catalog.asset_id = embeddings.asset_id
            WHERE embeddings.embedding IS NOT NULL
              AND COALESCE(catalog.is_deleted, false) = false
              AND COALESCE(catalog.model_missing, false) = false
              AND COALESCE(
                    NULLIF(catalog.optimized_model_url, ''),
                    NULLIF(catalog.model_url, ''),
                    ''
                  ) <> ''
              AND catalog.width > 0
              AND catalog.depth > 0
              AND catalog.height > 0
              AND (%s::real IS NULL OR catalog.price <= %s::real)
              AND (%s::real IS NULL OR catalog.width <= %s::real)
              AND (%s::real IS NULL OR catalog.depth <= %s::real)
            ORDER BY embeddings.embedding <=> %s::vector
            LIMIT %s
            """,
            (
                max_price_usd,
                max_price_usd,
                max_width,
                max_width,
                max_depth,
                max_depth,
                _vector_literal(embedding),
                self.SEARCH_LIMIT,
            ),
        )
        return [
            _compact(record)
            for row in rows
            if _is_eligible(record := _record_from_rag_row(row))
        ]

    def get_details(self, product_id: str) -> CatalogProduct | None:
        record = self._record_by_id(product_id)
        return _compact(record) if record is not None and _is_eligible(record) else None

    def hydrate(self, product_id: str) -> HydratedProduct | None:
        record = self._record_by_id(product_id)
        if record is None:
            return None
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

    def _record_by_id(self, product_id: str) -> CatalogRecord | None:
        rows = self._fetch_all(
            f"""
            SELECT
                catalog.asset_id::text AS product_id,
                catalog.name,
                COALESCE(
                    NULLIF(catalog.optimized_model_url, ''),
                    NULLIF(catalog.model_url, ''),
                    ''
                ) AS model_ref,
                catalog.width,
                catalog.depth,
                catalog.height,
                catalog.category,
                catalog.price AS price_amount,
                catalog.description,
                catalog.style,
                COALESCE(catalog.is_deleted, false) OR COALESCE(catalog.model_missing, false)
                    AS deleted
            FROM {self._CATALOG_TABLE} AS catalog
            WHERE catalog.asset_id::text = %s
            """,
            (product_id,),
        )
        return _record_from_rag_row(rows[0]) if rows else None

    def _embed_query(self, query: str) -> list[float]:
        try:
            vector = list(self._embedder().embed_query(_RAG_QUERY_PREFIX + query))
        except CatalogTransportError:
            raise
        except Exception as exc:
            raise CatalogTransportError("the product catalog could not be searched") from exc
        if len(vector) != self._embedding_dimensions:
            raise CatalogTransportError(
                "the product catalog returned an embedding with an unexpected dimension"
            )
        try:
            if not all(math.isfinite(float(value)) for value in vector):
                raise ValueError("embedding must be finite")
        except (TypeError, ValueError) as exc:
            raise CatalogTransportError(
                "the product catalog returned an invalid embedding"
            ) from exc
        return vector

    def _embedder(self) -> QueryEmbedder:
        if self._embeddings is None:
            api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
            if not api_key:
                raise CatalogTransportError(
                    "RAG retrieval requires GOOGLE_API_KEY or GEMINI_API_KEY for query embeddings"
                )
            try:
                from langchain_google_genai import GoogleGenerativeAIEmbeddings

                self._embeddings = GoogleGenerativeAIEmbeddings(
                    model=os.environ.get(_RAG_EMBED_MODEL_ENV, _RAG_EMBED_MODEL_DEFAULT),
                    api_key=api_key,
                    output_dimensionality=self._embedding_dimensions,
                )
            except Exception as exc:
                raise CatalogTransportError(
                    "the product catalog embedding client could not start"
                ) from exc
        return self._embeddings

    def _fetch_all(self, statement: str, parameters: tuple[object, ...]) -> list[Mapping[str, Any]]:
        connection: Any | None = None
        try:
            connection = self._connect(self._connection_string)
            with connection.cursor() as cursor:
                cursor.execute(statement, parameters)
                return list(cursor.fetchall())
        except CatalogTransportError:
            raise
        except Exception as exc:
            raise CatalogTransportError("the product catalog could not be reached") from exc
        finally:
            if connection is not None:
                with suppress(Exception):
                    connection.close()


def _connect_postgres(connection_string: str) -> Any:
    """Connect lazily so local JSON runs do not require the PostgreSQL driver."""
    from psycopg import connect
    from psycopg.rows import dict_row

    return connect(
        connection_string,
        connect_timeout=int(min(8, RuntimeLimits.from_environment().tool_timeout_seconds)),
        row_factory=dict_row,
    )


def _vector_literal(vector: list[float]) -> str:
    """Format a pgvector literal after the numeric values have been validated."""
    return "[" + ",".join(str(float(value)) for value in vector) + "]"


def _record_from_rag_row(row: Mapping[str, Any]) -> CatalogRecord:
    """Map a pipeline catalog row into the private canonical record."""
    try:
        price = row.get("price_amount")
        return CatalogRecord(
            product_id=str(row["product_id"]),
            name=str(row["name"]),
            model_ref=str(row.get("model_ref") or ""),
            width=float(row["width"]),
            depth=float(row["depth"]),
            height=float(row["height"]),
            category=str(row["category"]) if row.get("category") is not None else None,
            price_amount=str(price) if price is not None else None,
            currency="USD",
            description=str(row["description"]) if row.get("description") is not None else None,
            style=str(row["style"]) if row.get("style") is not None else None,
            deleted=bool(row.get("deleted", False)),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise CatalogTransportError("the product catalog returned an invalid row") from exc


def _rag_embedding_dimensions() -> int:
    value = os.environ.get(_RAG_EMBEDDING_DIMENSIONS_ENV)
    if value is None:
        return _RAG_EMBEDDING_DIMENSIONS_DEFAULT
    try:
        dimensions = int(value)
    except ValueError as exc:
        raise CatalogTransportError(
            f"{_RAG_EMBEDDING_DIMENSIONS_ENV} must be a positive integer"
        ) from exc
    if dimensions <= 0:
        raise CatalogTransportError(f"{_RAG_EMBEDDING_DIMENSIONS_ENV} must be a positive integer")
    return dimensions


def build_catalog() -> ProductCatalog:
    """Build the runtime Product catalog seam.

    ``RAG_CONNECTION_STRING`` selects the PostgreSQL RAG adapter. Otherwise, the
    path comes from ``LIVINIT_CATALOG_PATH`` or the tracked ``config/catalog.json``.
    Tests inject an in-memory catalog instead; imports never require a database or
    catalog file until a live run actually reads it.
    """
    connection_string = os.environ.get(_RAG_CONNECTION_STRING_ENV)
    if connection_string:
        return PostgresRagCatalog(
            connection_string,
            embedding_dimensions=_rag_embedding_dimensions(),
        )
    override = os.environ.get(_CATALOG_PATH_ENV)
    path = Path(override) if override else _default_catalog_path()
    return JsonFileCatalog(path)

"""Issue 06: deterministic Product hydration + Catalog Eligibility (post-proposal).

After the Designer returns, deterministic code freshly hydrates every model-selected
identity, ignores model-provided facts, rejects invented/ineligible identities as
repairable issues, and lets a catalog transport failure propagate (mapped to
``run_failed`` by the graph, not a repairable issue).
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from livinit_agent.catalog import (
    CatalogProduct,
    CatalogTransportError,
    HydratedProduct,
    ProductCatalog,
)
from livinit_agent.contracts.studio import AssetSnapshot
from livinit_agent.domain.hydration import hydrate_selected, is_eligible, to_snapshot

from .factories import catalog_records, in_memory_catalog


def test_eligible_selection_hydrates_into_authoritative_snapshots() -> None:
    result = hydrate_selected(in_memory_catalog(), ["p-sofa", "p-rug"])
    assert result.issues == []
    assert set(result.snapshots) == {"p-sofa", "p-rug"}
    sofa = result.snapshots["p-sofa"]
    assert isinstance(sofa, AssetSnapshot)
    assert sofa.asset_id == "p-sofa"
    assert sofa.model_ref == "model://sofa"
    assert sofa.width == 2.0


def test_unknown_identity_is_a_repairable_issue() -> None:
    result = hydrate_selected(in_memory_catalog(), ["p-sofa", "p-invented"])
    assert "p-sofa" in result.snapshots
    assert "p-invented" not in result.snapshots
    assert any(issue.rule == "unknown_product" for issue in result.issues)


def test_ineligible_identity_is_a_repairable_issue() -> None:
    result = hydrate_selected(in_memory_catalog(), ["p-broken", "p-deleted"])
    assert result.snapshots == {}
    rules = {issue.rule for issue in result.issues}
    assert rules == {"catalog_eligibility"}


def test_duplicate_identities_hydrate_once() -> None:
    result = hydrate_selected(in_memory_catalog(), ["p-sofa", "p-sofa"])
    assert set(result.snapshots) == {"p-sofa"}


def test_transport_failure_propagates() -> None:
    class _BrokenCatalog:
        def search(self, *args: object, **kwargs: object) -> list[CatalogProduct]:
            return []  # pragma: no cover

        def get_details(self, product_id: str) -> None:  # pragma: no cover
            return None

        def hydrate(self, product_id: str) -> HydratedProduct | None:
            raise CatalogTransportError("catalog unavailable")

    catalog: ProductCatalog = _BrokenCatalog()
    with pytest.raises(CatalogTransportError):
        hydrate_selected(catalog, ["p-sofa"])


def test_is_eligible_rejects_bad_facts() -> None:
    base = HydratedProduct(
        product_id="p", name="n", model_ref="m", width=1.0, depth=1.0, height=1.0
    )
    assert is_eligible(base)
    assert not is_eligible(replace(base, model_ref=""))  # dead-linked / model-missing
    assert not is_eligible(replace(base, deleted=True))
    assert not is_eligible(replace(base, width=0.0))
    assert not is_eligible(replace(base, height=float("inf")))


def test_to_snapshot_uses_only_hydrated_facts() -> None:
    hydrated = HydratedProduct(
        product_id="p-x",
        name="Thing",
        model_ref="model://x",
        width=1.0,
        depth=2.0,
        height=3.0,
        category="decor",
        price_amount="10.00",
        currency="USD",
    )
    snapshot = to_snapshot(hydrated)
    assert snapshot.asset_id == "p-x"
    assert (snapshot.width, snapshot.depth, snapshot.height) == (1.0, 2.0, 3.0)
    assert snapshot.price_amount == "10.00"


def test_catalog_records_fixture_is_shaped_for_search() -> None:
    # Guard the shared fixture used across the new_design suite.
    ids = {record.product_id for record in catalog_records()}
    assert {"p-sofa", "p-rug", "p-broken", "p-deleted"} <= ids

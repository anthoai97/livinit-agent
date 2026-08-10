"""Issue 06: the Module new_design path end to end (scripted model + Designer + catalog)."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import InMemorySaver

from livinit_agent.catalog import CatalogTransportError, InMemoryCatalog, ProductCatalog
from livinit_agent.classify import Classification
from livinit_agent.designer import (
    DesignerLimitError,
    NewDesignProposal,
    Placement,
    SelectedProduct,
)
from livinit_agent.graph import build_design_conversation

from .factories import catalog_records, furnished_document, in_memory_catalog, studio_document
from .scripted_model import ScriptedDesigner, ScriptedStructuredModel


def _proposal(
    product_id: str = "p-sofa",
    position: tuple[float, float, float] = (2.0, 1.5, 0.0),
    quantity: int = 1,
    placements: list[Placement] | None = None,
) -> NewDesignProposal:
    return NewDesignProposal(
        design_direction="a cosy reading corner",
        selections=[
            SelectedProduct(
                product_id=product_id,
                quantity=quantity,
                purpose="seating",
                placements=placements or [Placement(position=position)],
            )
        ],
    )


_VALID = _proposal()
_OUT_OF_BOUNDS = _proposal(position=(3.9, 1.5, 0.0))  # sofa 2m wide -> past the 4m wall
_INVENTED = _proposal(product_id="p-nope")
_INELIGIBLE = _proposal(product_id="p-broken")


def _run(
    *,
    new_design: Any = None,
    raises: DesignerLimitError | None = None,
    catalog: ProductCatalog | None = None,
    baseline: dict[str, Any] | None = None,
    baseline_revision: int = 3,
    max_budget_usd: str | None = None,
    message: str = "design a cosy room",
) -> tuple[dict[str, Any], ScriptedDesigner]:
    model = ScriptedStructuredModel([Classification(action="new_design")])
    designer = ScriptedDesigner(new_design=new_design, raises=raises)
    module = build_design_conversation(
        model=model, designer=designer, catalog=catalog or in_memory_catalog()
    ).compile(checkpointer=InMemorySaver())
    payload: dict[str, Any] = {
        "message": message,
        "baseline": baseline or studio_document(),
        "baseline_revision": baseline_revision,
    }
    if max_budget_usd is not None:
        payload["max_budget_usd"] = max_budget_usd
    state = module.invoke(payload, config={"configurable": {"thread_id": "t"}})
    result: dict[str, Any] = state["result"]
    return result, designer


def test_valid_new_design_returns_validated_candidate_with_asset_add() -> None:
    result, designer = _run(new_design=_VALID)

    assert result["result"] == "validated_candidate"
    assert result["root_action"] == "new_design"
    assert result["base_revision"] == 3
    operations = result["batch"]["operations"]
    types = [op["type"] for op in operations]
    assert "asset_add" in types
    add = next(op for op in operations if op["type"] == "asset_add")
    assert add["asset_id"] == "p-sofa"
    # Product Instance ids are minted by deterministic code, never by the model.
    assert len(add["entity_id"]) == 32
    assert add["entity_id"] != "p-sofa"
    assert result["batch"]["base_revision"] == 3
    assert result["known_cost"]["amount"] == "499.00"
    assert len(designer.new_design_requests) == 1


def test_invented_product_is_repaired_into_a_validated_candidate() -> None:
    result, designer = _run(new_design=[_INVENTED, _VALID])

    assert result["result"] == "validated_candidate"
    assert len(designer.new_design_requests) == 2
    assert designer.new_design_requests[1].repair is not None
    assert designer.new_design_requests[1].repair.issues


def test_ineligible_product_is_repaired_into_a_validated_candidate() -> None:
    result, designer = _run(new_design=[_INELIGIBLE, _VALID])

    assert result["result"] == "validated_candidate"
    assert len(designer.new_design_requests) == 2


def test_spatially_invalid_first_proposal_is_repaired() -> None:
    result, designer = _run(new_design=[_OUT_OF_BOUNDS, _VALID])

    assert result["result"] == "validated_candidate"
    assert len(designer.new_design_requests) == 2


def test_second_invalid_proposal_returns_candidate_failed() -> None:
    result, designer = _run(new_design=[_OUT_OF_BOUNDS, _OUT_OF_BOUNDS])

    assert result["result"] == "candidate_failed"
    assert result["root_action"] == "new_design"
    assert any(issue["rule"] == "room_bounds" for issue in result["issues"])
    assert "batch" not in result
    assert len(designer.new_design_requests) == 2


def test_non_empty_baseline_returns_unsupported_without_invoking_designer() -> None:
    result, designer = _run(new_design=_VALID, baseline=furnished_document())

    assert result["result"] == "unsupported"
    assert "batch" not in result
    assert len(designer.new_design_requests) == 0  # Designer never invoked


def test_catalog_transport_failure_returns_run_failed_without_repair() -> None:
    class _BrokenCatalog(InMemoryCatalog):
        def hydrate(self, product_id: str) -> Any:
            raise CatalogTransportError("catalog unavailable")

    result, designer = _run(new_design=_VALID, catalog=_BrokenCatalog(catalog_records()))

    assert result["result"] == "run_failed"
    assert result["code"] == "catalog_unavailable"
    assert "batch" not in result
    assert len(designer.new_design_requests) == 1  # repair not consumed


def test_over_budget_design_fails_after_one_repair() -> None:
    result, _ = _run(new_design=[_VALID, _VALID], max_budget_usd="300")  # sofa is 499

    assert result["result"] == "candidate_failed"
    assert any(issue["rule"] == "budget" for issue in result["issues"])


def test_within_budget_design_is_validated() -> None:
    result, _ = _run(new_design=_VALID, max_budget_usd="600")

    assert result["result"] == "validated_candidate"


def test_designer_limit_returns_run_failed() -> None:
    result, designer = _run(raises=DesignerLimitError("model limit"))

    assert result["result"] == "run_failed"
    assert result["code"] == "model_or_tool_limit"
    assert len(designer.new_design_requests) == 1


def test_studio_state_patch_records_the_brief() -> None:
    result, _ = _run(new_design=_VALID, message="make it warm and minimal")

    operations = result["batch"]["operations"]
    patches = [op for op in operations if op["type"] == "studio_state_patch"]
    assert len(patches) == 1
    assert patches[0]["patch"]["prompt"] == "make it warm and minimal"

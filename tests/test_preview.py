"""Issue 09: deterministic, non-blocking top-down Preview."""

from __future__ import annotations

from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from livinit_agent.classify import Classification
from livinit_agent.contracts.studio import StudioDesignDocument
from livinit_agent.designer import (
    MoveProposal,
    MoveTarget,
    NewDesignProposal,
    Placement,
    SelectedProduct,
)
from livinit_agent.domain.preview import top_down_preview
from livinit_agent.graph import build_design_conversation

from .factories import design_entity, furnished_document, in_memory_catalog, studio_document
from .scripted_model import ScriptedDesigner, ScriptedStructuredModel


def _doc(entities: dict[str, Any]) -> StudioDesignDocument:
    return StudioDesignDocument.model_validate(studio_document(entities=entities))


# --- The preview function itself --------------------------------------------------


def test_preview_is_ok_with_a_data_image_ref() -> None:
    candidate = _doc({"a": design_entity(position=(2.0, 1.5, 0.0))})
    preview = top_down_preview(candidate)
    assert preview.status == "ok"
    assert preview.image_ref is not None
    assert preview.image_ref.startswith("data:image/svg+xml;base64,")


def test_identical_candidate_facts_produce_identical_geometry() -> None:
    entities = {"a": design_entity(position=(2.0, 1.5, 0.0))}
    first = top_down_preview(_doc(entities))
    second = top_down_preview(_doc(entities))
    assert first.image_ref == second.image_ref


def test_product_ordering_does_not_change_the_rendered_layout() -> None:
    a = design_entity(asset_id="a", position=(1.0, 1.0, 0.0))
    b = design_entity(asset_id="b", position=(3.0, 2.0, 0.0))
    forward = top_down_preview(_doc({"a": a, "b": b}))
    reversed_order = top_down_preview(_doc({"b": b, "a": a}))
    assert forward.image_ref == reversed_order.image_ref


# --- Wiring into validated_candidate ----------------------------------------------


def _run_new_design(**overrides: Any) -> dict[str, Any]:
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
    module = build_design_conversation(
        model=model, designer=designer, catalog=in_memory_catalog()
    ).compile(checkpointer=InMemorySaver())
    state = module.invoke(
        {"message": "design a room", "baseline": studio_document(), "baseline_revision": 0},
        config={"configurable": {"thread_id": "t"}},
    )
    return state


def test_validated_candidate_includes_a_successful_preview() -> None:
    state = _run_new_design()
    result = state["result"]
    assert result["result"] == "validated_candidate"
    assert result["preview"]["status"] == "ok"
    assert result["preview"]["image_ref"].startswith("data:image/svg+xml;base64,")


def test_preview_failure_is_non_blocking(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(candidate: StudioDesignDocument) -> Any:
        raise RuntimeError("render failed")

    monkeypatch.setattr("livinit_agent.graph.top_down_preview", _boom)
    state = _run_new_design()
    result = state["result"]
    # The Candidate remains valid; the batch is intact; the preview reports failure.
    assert result["result"] == "validated_candidate"
    assert result["batch"]["operations"]
    assert result["preview"]["status"] == "failed"
    assert result["preview"]["failure"]


def test_preview_bytes_do_not_enter_thread_state() -> None:
    state = _run_new_design()
    image_ref = state["result"]["preview"]["image_ref"]
    # The user-visible messages carry the short response, never the preview bytes.
    assert all(image_ref not in message for message in state["messages"])


def test_move_validated_candidate_also_includes_a_preview() -> None:
    model = ScriptedStructuredModel([Classification(action="move_product_instances")])
    designer = ScriptedDesigner(
        move=MoveProposal(targets=[MoveTarget(entity_id="ent-1", position=(1.5, 1.5, 0.0))])
    )
    module = build_design_conversation(model=model, designer=designer).compile(
        checkpointer=InMemorySaver()
    )
    state = module.invoke(
        {"message": "move the sofa", "baseline": furnished_document(), "baseline_revision": 1},
        config={"configurable": {"thread_id": "t"}},
    )
    assert state["result"]["result"] == "validated_candidate"
    assert state["result"]["preview"]["status"] == "ok"

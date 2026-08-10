"""Issue 11: verify the complete first-slice contract deterministically.

The live browser-to-agent run is opt-in (see tests/test_restart_persistence.py and
docs/DEVELOPMENT.md); this module proves the same contract end to end without model
credentials, plus the remaining failure boundaries and structural guarantees the
first slice must hold.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver

from livinit_agent.classify import Classification
from livinit_agent.designer import (
    MODEL_RUN_LIMIT,
    TOOL_RUN_LIMIT,
    DesignAnswer,
    MoveProposal,
    MoveTarget,
    NewDesignProposal,
    Placement,
    SelectedProduct,
)
from livinit_agent.domain.diff import UnsupportedOperationError
from livinit_agent.graph import build_design_conversation

from .factories import asset_snapshot, design_entity, in_memory_catalog, studio_document
from .scripted_model import ScriptedDesigner, ScriptedStructuredModel

_THREAD: RunnableConfig = {"configurable": {"thread_id": "contract"}}


def _new_design_proposal() -> NewDesignProposal:
    return NewDesignProposal(
        design_direction="a cosy reading corner",
        selections=[
            SelectedProduct(
                product_id="p-sofa",
                quantity=1,
                purpose="seating",
                placements=[Placement(position=(2.0, 1.5, 0.0))],
            )
        ],
    )


def test_full_conversation_contract_across_four_turns() -> None:
    # One checkpointer carries the thread; each turn compiles the graph with the
    # scripted responses that turn needs (the move must target the id minted in turn 1).
    saver = InMemorySaver()
    catalog = in_memory_catalog()

    def _run(
        model: ScriptedStructuredModel, designer: ScriptedDesigner, turn: dict[str, Any]
    ) -> dict[str, Any]:
        module = build_design_conversation(model=model, designer=designer, catalog=catalog).compile(
            checkpointer=saver
        )
        state: dict[str, Any] = module.invoke(turn, config=_THREAD)
        return state

    # Turn 1 — new design from an empty rectangular baseline.
    state1 = _run(
        ScriptedStructuredModel([Classification(action="new_design")]),
        ScriptedDesigner(new_design=_new_design_proposal()),
        {"message": "design a cosy room", "baseline": studio_document(), "baseline_revision": 0},
    )
    assert state1["result"]["result"] == "validated_candidate"
    add = next(op for op in state1["result"]["batch"]["operations"] if op["type"] == "asset_add")
    entity_id = add["entity_id"]
    assert state1["result"]["preview"]["status"] == "ok"

    # The caller applies the operations and returns the resulting document at a new
    # revision — modelled here as a baseline containing the added Product Instance.
    applied = studio_document(
        entities={
            entity_id: design_entity(
                asset_id="p-sofa",
                position=(2.0, 1.5, 0.0),
                snapshot=asset_snapshot(asset_id="p-sofa"),
            )
        }
    )

    # Turn 2 — move only that Product Instance.
    state2 = _run(
        ScriptedStructuredModel([Classification(action="move_product_instances")]),
        ScriptedDesigner(
            move=MoveProposal(targets=[MoveTarget(entity_id=entity_id, position=(1.2, 1.5, 0.0))])
        ),
        {"message": "slide the sofa left", "baseline": applied, "baseline_revision": 1},
    )
    assert state2["result"]["result"] == "validated_candidate"
    transforms = [
        op for op in state2["result"]["batch"]["operations"] if op["type"] == "asset_transform"
    ]
    assert len(transforms) == 1
    assert transforms[0]["entity_id"] == entity_id
    assert state2["result"]["base_revision"] == 1

    # Turn 3 — answer a question about the current design, no operations.
    state3 = _run(
        ScriptedStructuredModel([Classification(action="design_question")]),
        ScriptedDesigner(answer=DesignAnswer(answer="It is 4m by 3m.", evidence=["room"])),
        {"message": "how big is the room?", "baseline": applied, "baseline_revision": 1},
    )
    assert state3["result"]["result"] == "answer"
    assert "batch" not in state3["result"]

    # Turn 4 — reject an unsupported request without changing the design.
    state4 = _run(
        ScriptedStructuredModel([Classification(action="unsupported_or_unclear")]),
        ScriptedDesigner(),
        {"message": "repaint the ceiling gold", "baseline": applied, "baseline_revision": 1},
    )
    assert state4["result"]["result"] == "unsupported"
    assert "batch" not in state4["result"]

    # Continuity: every completed turn is recorded, and the last markers are current.
    assert len(state4["messages"]) == 8
    assert state4["last_baseline_revision"] == 1


def test_designer_budgets_match_the_spec() -> None:
    # A Designer invocation is bounded to 3 model requests and 6 Product-tool calls.
    assert MODEL_RUN_LIMIT == 3
    assert TOOL_RUN_LIMIT == 6


def test_runtime_code_has_no_sibling_repository_imports() -> None:
    src = Path(__file__).resolve().parents[1] / "src" / "livinit_agent"
    forbidden = ("livinit_pipeline", "web_pipeline")
    offenders: list[str] = []
    for path in src.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            for name in names:
                if any(name.split(".")[0] == root for root in forbidden):
                    offenders.append(f"{path.name}: {name}")
    assert offenders == []


def _run_new_design(monkeypatched: bool = False) -> tuple[dict[str, Any], ScriptedDesigner]:
    model = ScriptedStructuredModel([Classification(action="new_design")])
    designer = ScriptedDesigner(new_design=_new_design_proposal())
    module = build_design_conversation(
        model=model, designer=designer, catalog=in_memory_catalog()
    ).compile(checkpointer=InMemorySaver())
    state = module.invoke(
        {"message": "design a room", "baseline": studio_document(), "baseline_revision": 0},
        config={"configurable": {"thread_id": "t"}},
    )
    return state["result"], designer


def test_replay_mismatch_returns_run_failed_without_repair(monkeypatch: pytest.MonkeyPatch) -> None:
    # Replay produces a document that does not reproduce the Candidate.
    monkeypatch.setattr(
        "livinit_agent.graph.apply_operations",
        lambda baseline, operations, snapshots=None: baseline,
    )
    result, designer = _run_new_design()
    assert result["result"] == "run_failed"
    assert result["code"] == "replay_mismatch"
    assert "batch" not in result
    assert len(designer.new_design_requests) == 1  # replay mismatch never consumes repair


def test_unsupported_operation_returns_run_failed_without_repair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _raise(*_args: Any, **_kwargs: Any) -> Any:
        raise UnsupportedOperationError("op the first slice cannot apply")

    monkeypatch.setattr("livinit_agent.graph.apply_operations", _raise)
    result, designer = _run_new_design()
    assert result["result"] == "run_failed"
    assert result["code"] == "unsupported_operation"
    assert len(designer.new_design_requests) == 1

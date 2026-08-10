"""Issue 04: the Module move path end to end (with scripted model + Designer)."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import InMemorySaver

from livinit_agent.classify import Classification
from livinit_agent.designer import DesignerLimitError, MoveProposal, MoveTarget
from livinit_agent.graph import build_design_conversation

from .factories import furnished_document
from .scripted_model import ScriptedDesigner, ScriptedStructuredModel


def _run(
    *,
    move: MoveProposal | None = None,
    raises: DesignerLimitError | None = None,
    baseline_revision: int = 5,
) -> dict[str, Any]:
    model = ScriptedStructuredModel([Classification(action="move_product_instances")])
    designer = ScriptedDesigner(move=move, raises=raises)
    module = build_design_conversation(model=model, designer=designer).compile(
        checkpointer=InMemorySaver()
    )
    state = module.invoke(
        {
            "message": "move the sofa",
            "baseline": furnished_document(entity_id="ent-1"),
            "baseline_revision": baseline_revision,
        },
        config={"configurable": {"thread_id": "t"}},
    )
    result: dict[str, Any] = state["result"]
    return result


def test_valid_move_returns_validated_candidate_with_one_transform() -> None:
    result = _run(
        move=MoveProposal(targets=[MoveTarget(entity_id="ent-1", position=(1.5, 1.5, 0.0))])
    )

    assert result["result"] == "validated_candidate"
    assert result["root_action"] == "move_product_instances"
    assert result["base_revision"] == 5
    operations = result["batch"]["operations"]
    assert len(operations) == 1
    assert operations[0]["type"] == "asset_transform"
    assert operations[0]["entity_id"] == "ent-1"
    assert result["batch"]["base_revision"] == 5


def test_unchanged_move_returns_no_change() -> None:
    result = _run(move=MoveProposal(targets=[MoveTarget(entity_id="ent-1")]))
    assert result["result"] == "no_change"
    assert "batch" not in result


def test_unknown_target_returns_candidate_failed() -> None:
    result = _run(
        move=MoveProposal(targets=[MoveTarget(entity_id="ghost", position=(1.0, 1.0, 0.0))])
    )
    assert result["result"] == "candidate_failed"
    assert any(issue["rule"] == "unknown_target" for issue in result["issues"])
    assert "batch" not in result


def test_out_of_bounds_move_returns_candidate_failed() -> None:
    result = _run(
        move=MoveProposal(targets=[MoveTarget(entity_id="ent-1", position=(3.95, 1.5, 0.0))])
    )
    assert result["result"] == "candidate_failed"
    assert any(issue["rule"] == "room_bounds" for issue in result["issues"])


def test_designer_limit_returns_run_failed() -> None:
    result = _run(raises=DesignerLimitError("model limit"))
    assert result["result"] == "run_failed"
    assert result["code"] == "model_or_tool_limit"

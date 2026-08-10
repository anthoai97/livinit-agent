"""Issue 05: one whole-Candidate repair for the move path."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import InMemorySaver

from livinit_agent.classify import Classification
from livinit_agent.designer import DesignerError, MoveProposal, MoveTarget
from livinit_agent.graph import build_design_conversation

from .factories import asset_snapshot, design_entity, furnished_document, studio_document
from .scripted_model import ScriptedDesigner, ScriptedStructuredModel


def _run(
    baseline: dict[str, Any],
    *,
    move: Any = None,
    raises: DesignerError | None = None,
) -> tuple[dict[str, Any], ScriptedDesigner, ScriptedStructuredModel]:
    model = ScriptedStructuredModel([Classification(action="move_product_instances")])
    designer = ScriptedDesigner(move=move, raises=raises)
    module = build_design_conversation(model=model, designer=designer).compile(
        checkpointer=InMemorySaver()
    )
    state = module.invoke(
        {"message": "move things", "baseline": baseline, "baseline_revision": 2},
        config={"configurable": {"thread_id": "t"}},
    )
    return state["result"], designer, model


_OUT_OF_BOUNDS = MoveProposal(targets=[MoveTarget(entity_id="ent-1", position=(3.95, 1.5, 0.0))])
_VALID = MoveProposal(targets=[MoveTarget(entity_id="ent-1", position=(1.5, 1.5, 0.0))])
_UNKNOWN = MoveProposal(targets=[MoveTarget(entity_id="ghost", position=(1.0, 1.0, 0.0))])


def test_first_failure_is_repaired_into_a_validated_candidate() -> None:
    result, designer, model = _run(furnished_document(), move=[_OUT_OF_BOUNDS, _VALID])

    assert result["result"] == "validated_candidate"
    # Exactly one classify + two Designer invocations (first + one repair).
    assert model.request_count == 1
    assert len(designer.move_requests) == 2
    # The repair invocation received the prior issues.
    assert designer.move_requests[1].repair is not None
    assert designer.move_requests[1].repair.issues


def test_second_failure_returns_candidate_failed_with_final_issues() -> None:
    result, designer, _ = _run(furnished_document(), move=[_OUT_OF_BOUNDS, _UNKNOWN])

    assert result["result"] == "candidate_failed"
    # The final (second-attempt) issues are returned.
    assert any(issue["rule"] == "unknown_target" for issue in result["issues"])
    assert "batch" not in result
    # The repair is used at most once — no third Designer invocation.
    assert len(designer.move_requests) == 2


def test_infrastructure_failure_never_invokes_repair() -> None:
    result, designer, _ = _run(furnished_document(), raises=DesignerError("catalog down"))

    assert result["result"] == "run_failed"
    assert result["code"] == "designer_failed"
    assert len(designer.move_requests) == 1  # repair not invoked


# --- Candidate Size Issue (>50 operations) ---------------------------------------


def _grid_baseline(count: int) -> dict[str, Any]:
    entities: dict[str, Any] = {}
    y = 0.3
    while len(entities) < count:
        x = 0.3
        while x < 3.7 and len(entities) < count:
            eid = f"e{len(entities)}"
            snapshot = {
                **asset_snapshot(asset_id=f"a-{eid}"),
                "width": 0.1,
                "depth": 0.1,
                "category": "decor",
            }
            entities[eid] = design_entity(
                asset_id=f"a-{eid}", position=(x, y, 0.0), snapshot=snapshot
            )
            x += 0.3
        y += 0.3
    return studio_document(entities=entities)


def _nudge_all(baseline: dict[str, Any]) -> MoveProposal:
    targets = [
        MoveTarget(
            entity_id=eid,
            position=(
                entity["transform"]["position"][0] + 0.05,
                entity["transform"]["position"][1],
                0.0,
            ),
        )
        for eid, entity in baseline["entities"].items()
    ]
    return MoveProposal(targets=targets)


def test_more_than_fifty_operations_is_a_repairable_candidate_size_issue() -> None:
    baseline = _grid_baseline(51)
    nudge = _nudge_all(baseline)

    # Both attempts move 51 instances -> 51 operations each -> Candidate Size Issue twice.
    result, designer, _ = _run(baseline, move=[nudge, nudge])

    assert result["result"] == "candidate_failed"
    assert [issue["rule"] for issue in result["issues"]] == ["candidate_size"]
    assert len(designer.move_requests) == 2  # size issue is repairable, tried once

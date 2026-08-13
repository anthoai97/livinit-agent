"""Ticket 22: redacted custom-stream traces and bounded runtime limits."""

from __future__ import annotations

import time
from typing import Any, cast

import pytest

from livinit_agent.catalog import CatalogRecord, InMemoryCatalog
from livinit_agent.classify import Classification
from livinit_agent.designer import DesignAnswer, NewDesignProposal, Placement, SelectedProduct
from livinit_agent.graph import build_design_conversation
from livinit_agent.runtime_limits import (
    MODEL_TIMEOUT_SECONDS,
    TOOL_TIMEOUT_SECONDS,
    TURN_TIMEOUT_SECONDS,
    RuntimeLimitExceeded,
    RuntimeLimits,
    RuntimeTurnTimeoutError,
    activate_turn_budget,
    call_with_timeout,
    ensure_turn_budget,
    finish_turn_budget,
    start_turn_budget,
)
from livinit_agent.tracing import emit_trace

from .factories import studio_document
from .scripted_model import ScriptedDesigner, ScriptedStructuredModel


def _custom_events(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [chunk["data"] for chunk in chunks if chunk["type"] == "custom"]


def test_custom_stream_reports_a_redacted_specialist_turn() -> None:
    module = build_design_conversation(
        model=ScriptedStructuredModel([Classification(action="design_question")]),
        designer=ScriptedDesigner(answer=DesignAnswer(answer="4m by 3m", evidence=["room"])),
    ).compile()

    chunks = cast(
        list[dict[str, Any]],
        list(
            module.stream(
                {
                    "message": "How large is the room?",
                    "baseline": studio_document(),
                    "baseline_revision": 1,
                },
                stream_mode="custom",
                version="v2",
            )
        ),
    )
    events = _custom_events(chunks)

    assert [event["event"] for event in events] == [
        "turn_started",
        "classification_started",
        "classification_completed",
        "specialist_started",
        "specialist_completed",
        "terminal_result",
    ]
    assert all(event["schema_version"] == "livinit-trace.v1" for event in events)
    assert len({event["turn_id"] for event in events}) == 1
    assert all(event["elapsed_ms"] >= 0 for event in events)
    assert all(event["debug_payload"] is None for event in events)
    assert all("How large" not in str(event) for event in events)


def test_full_trace_payloads_are_explicitly_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVINIT_TRACE_FULL_PAYLOADS", "true")

    trace = emit_trace(
        "turn_started",
        turn_id="turn-1",
        debug_payload={"prompt": "local-only diagnostic"},
    )

    assert trace.debug_payload == {"prompt": "local-only diagnostic"}


def test_default_runtime_limits_match_the_ticket_contract() -> None:
    assert RuntimeLimits.from_environment() == RuntimeLimits(
        tool_timeout_seconds=TOOL_TIMEOUT_SECONDS,
        model_timeout_seconds=MODEL_TIMEOUT_SECONDS,
        turn_timeout_seconds=TURN_TIMEOUT_SECONDS,
    )
    assert (TOOL_TIMEOUT_SECONDS, MODEL_TIMEOUT_SECONDS, TURN_TIMEOUT_SECONDS) == (
        20.0,
        45.0,
        180.0,
    )


def test_runtime_limit_override_and_timeout_are_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVINIT_MODEL_TIMEOUT_SECONDS", "0.01")
    assert RuntimeLimits.from_environment().model_timeout_seconds == 0.01

    with pytest.raises(RuntimeLimitExceeded, match="model"):
        call_with_timeout(lambda: time.sleep(0.1), stage="model", timeout_seconds=0.01)


def test_turn_budget_crosses_graph_node_contexts_and_expires_safely() -> None:
    start_turn_budget("turn-timeout", RuntimeLimits(turn_timeout_seconds=0.01))
    try:
        time.sleep(0.02)
        activate_turn_budget("turn-timeout")
        with pytest.raises(RuntimeTurnTimeoutError):
            ensure_turn_budget()
    finally:
        finish_turn_budget("turn-timeout")


def test_expired_total_turn_returns_a_safe_terminal_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LIVINIT_TURN_TIMEOUT_SECONDS", "0.01")

    class SlowModel(ScriptedStructuredModel):
        def parse(self, *args: Any, **kwargs: Any) -> Any:
            time.sleep(0.02)
            return super().parse(*args, **kwargs)

    module = build_design_conversation(
        model=SlowModel([Classification(action="design_question")]),
        designer=ScriptedDesigner(answer=DesignAnswer(answer="ok", evidence=[])),
    ).compile()

    result = module.invoke(
        {"message": "How large is the room?", "baseline": studio_document(), "baseline_revision": 1}
    )["result"]

    assert result["result"] == "run_failed"
    assert result["code"] == "turn_timeout"


def test_direct_catalog_timeout_returns_a_safe_stage_specific_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LIVINIT_TOOL_TIMEOUT_SECONDS", "0.01")

    class SlowCatalog(InMemoryCatalog):
        def hydrate(self, product_id: str) -> Any:
            time.sleep(0.02)
            return super().hydrate(product_id)

    module = build_design_conversation(
        model=ScriptedStructuredModel([Classification(action="new_design")]),
        designer=ScriptedDesigner(
            new_design=NewDesignProposal(
                design_direction="Warm room.",
                selections=[
                    SelectedProduct(
                        product_id="p-sofa",
                        quantity=1,
                        purpose="Seating.",
                        placements=[Placement(position=(2.0, 1.5, 0.0))],
                    )
                ],
            )
        ),
        catalog=SlowCatalog(
            [
                CatalogRecord(
                    product_id="p-sofa",
                    name="Sofa",
                    model_ref="model://sofa",
                    width=2.0,
                    depth=0.9,
                    height=0.8,
                    category="sofa",
                )
            ]
        ),
    ).compile()

    result = module.invoke(
        {"message": "Design a sofa room.", "baseline": studio_document(), "baseline_revision": 1}
    )["result"]

    assert result["result"] == "run_failed"
    assert result["code"] == "catalog_timeout"


def test_repair_trace_names_the_retained_and_invalidated_artifacts() -> None:
    from livinit_agent.contracts.design import (
        ArtifactProvenance,
        CurationCandidate,
        CurationPacket,
        DesignDirection,
        DesignPlan,
        DesignRequirement,
        LayoutPlacement,
        LayoutProposal,
        ProductChoice,
        ProductSelection,
    )
    from livinit_agent.spatial_planner import MoveLayoutRequest, NewLayoutRequest
    from livinit_agent.specialists import CurationRequest, NewDesignHandoffRequest

    class Architect:
        def make_plan(self, request: NewDesignHandoffRequest) -> DesignPlan:
            return DesignPlan(
                artifact_id="plan",
                provenance=ArtifactProvenance(
                    run_id=request.run_id, producer="architect", attempt=1
                ),
                direction=DesignDirection(summary="Warm room."),
                requirements=[
                    DesignRequirement(
                        id="sofa",
                        statement="Provide a sofa.",
                        source="user_request",
                        strength="hard_constraint",
                        category="functional",
                        verification_method="catalog_hydration",
                    )
                ],
                requested_product_roles=[
                    {"role": "sofa", "quantity": 1, "requirement_ids": ["sofa"]}
                ],
            )

        def select_products(self, plan: DesignPlan, packet: CurationPacket) -> ProductSelection:
            candidate = packet.candidates[0]
            return ProductSelection(
                artifact_id="selection",
                provenance=ArtifactProvenance(
                    run_id=plan.provenance.run_id,
                    producer="architect",
                    attempt=2,
                    consumed_artifact_ids=[plan.artifact_id, packet.artifact_id],
                ),
                selections=[
                    ProductChoice(
                        selection_id="selection-sofa",
                        product_id=candidate.product_id,
                        quantity=1,
                        purpose="Seating.",
                        requirement_ids=["sofa"],
                        curation_candidate_id=candidate.candidate_id,
                    )
                ],
            )

    class Curator:
        def __init__(self) -> None:
            self.calls = 0

        def curate(self, request: CurationRequest) -> CurationPacket:
            self.calls += 1
            return CurationPacket(
                artifact_id=f"packet-{self.calls}",
                provenance=ArtifactProvenance(
                    run_id=request.run_id,
                    producer="asset_curator",
                    attempt=self.calls,
                    consumed_artifact_ids=[request.plan.artifact_id],
                ),
                candidates=[
                    CurationCandidate(
                        candidate_id=f"candidate-{self.calls}",
                        requested_role="sofa",
                        product_id="p-broken" if self.calls == 1 else "p-sofa",
                        rank=1,
                        rationale="Catalog result.",
                        requirement_ids=["sofa"],
                    )
                ],
            )

    class Planner:
        def place_products(self, request: NewLayoutRequest) -> LayoutProposal:
            return LayoutProposal(
                artifact_id="layout",
                provenance=ArtifactProvenance(
                    run_id=request.run_id,
                    producer="spatial_planner",
                    attempt=1,
                    consumed_artifact_ids=[request.plan.artifact_id, request.selection.artifact_id],
                ),
                placements=[
                    LayoutPlacement(
                        placement_id="placement",
                        selection_id="selection-sofa",
                        position=(2.0, 1.5, 0.0),
                    )
                ],
            )

        def move_products(self, request: MoveLayoutRequest) -> LayoutProposal:
            raise AssertionError("not used")

    module = build_design_conversation(
        model=ScriptedStructuredModel([Classification(action="new_design")]),
        designer=ScriptedDesigner(),
        architect=Architect(),
        asset_curator=Curator(),
        spatial_planner=Planner(),
        catalog=InMemoryCatalog(
            [
                CatalogRecord(
                    product_id="p-sofa",
                    name="Sofa",
                    model_ref="model://sofa",
                    width=2.0,
                    depth=0.9,
                    height=0.8,
                    category="sofa",
                ),
                CatalogRecord(
                    product_id="p-broken",
                    name="Broken sofa",
                    model_ref="",
                    width=2.0,
                    depth=0.9,
                    height=0.8,
                    category="sofa",
                ),
            ]
        ),
    ).compile()
    events = _custom_events(
        cast(
            list[dict[str, Any]],
            list(
                module.stream(
                    {
                        "message": "design a sofa room",
                        "baseline": studio_document(),
                        "baseline_revision": 1,
                    },
                    stream_mode="custom",
                    version="v2",
                )
            ),
        )
    )

    assert any(event["event"] == "repair_routed" for event in events)
    assert any(event["event"] == "artifact_invalidated" for event in events)
    retained = next(event for event in events if event["event"] == "artifact_retained")
    assert retained["artifact_ids"] == ["plan"]

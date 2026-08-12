"""Architect → Asset Curator → Architect Product Selection handoff."""

from __future__ import annotations

from decimal import Decimal
from typing import Any, cast

import pytest
from langchain_core.language_models import BaseChatModel

from livinit_agent.catalog import CatalogProduct, CatalogTransportError, InMemoryCatalog
from livinit_agent.contracts.design import (
    ArtifactProvenance,
    CurationCandidate,
    CurationPacket,
    DesignDirection,
    DesignPlan,
    DesignRequirement,
    ProductChoice,
    ProductSelection,
    RequestedProductRole,
)
from livinit_agent.specialists import (
    CatalogAssetCurator,
    CurationRequest,
    HandoffError,
    LangChainArchitect,
    LangChainAssetCurator,
    NewDesignHandoff,
    NewDesignHandoffRequest,
    SpecialistError,
)

from .factories import catalog_records


def _plan() -> DesignPlan:
    return DesignPlan(
        artifact_id="plan-1",
        provenance=ArtifactProvenance(run_id="run-1", producer="architect", attempt=1),
        direction=DesignDirection(summary="Warm living room."),
        requested_product_roles=[
            {"role": "sofa", "quantity": 1, "requirement_ids": ["req-sofa"]},
            {"role": "coffee_table", "quantity": 1, "requirement_ids": ["req-table"]},
            {"role": "rug", "quantity": 1, "requirement_ids": ["req-rug"]},
        ],
        requirements=[
            DesignRequirement(
                id="req-sofa",
                statement="Provide one sofa.",
                source="user_request",
                strength="hard_constraint",
                category="functional",
                verification_method="catalog_hydration",
            ),
            DesignRequirement(
                id="req-table",
                statement="Provide one small coffee table.",
                source="user_request",
                strength="hard_constraint",
                category="functional",
                verification_method="catalog_hydration",
            ),
            DesignRequirement(
                id="req-rug",
                statement="Provide one rug.",
                source="user_request",
                strength="hard_constraint",
                category="functional",
                verification_method="catalog_hydration",
            ),
        ],
    )


def _packet(plan: DesignPlan) -> CurationPacket:
    roles = ["sofa", "coffee table", "rug"]
    product_ids = ["p-sofa", "p-table", "p-rug"]
    requirement_ids = ["req-sofa", "req-table", "req-rug"]
    candidates = [
        CurationCandidate(
            candidate_id=f"candidate-{product_id}",
            requested_role=role.replace(" ", "_"),
            product_id=product_id,
            rank=1,
            rationale=f"Fits the {role} requirement.",
            requirement_ids=[requirement_id],
            catalog_evidence=[f"catalog search for {role}"],
        )
        for role, product_id, requirement_id in zip(
            roles, product_ids, requirement_ids, strict=True
        )
    ]
    return CurationPacket(
        artifact_id="packet-1",
        provenance=ArtifactProvenance(
            run_id="run-1",
            producer="asset_curator",
            attempt=1,
            consumed_artifact_ids=[plan.artifact_id],
        ),
        candidates=candidates,
    )


def _selection(plan: DesignPlan, packet: CurationPacket) -> ProductSelection:
    return ProductSelection(
        artifact_id="selection-1",
        provenance=ArtifactProvenance(
            run_id="run-1",
            producer="architect",
            attempt=2,
            consumed_artifact_ids=[plan.artifact_id, packet.artifact_id],
        ),
        selections=[
            ProductChoice(
                selection_id="selection-sofa",
                product_id="p-sofa",
                quantity=1,
                purpose="Primary seating.",
                requirement_ids=["req-sofa"],
                curation_candidate_id="candidate-p-sofa",
            ),
            ProductChoice(
                selection_id="selection-table",
                product_id="p-table",
                quantity=1,
                purpose="Coffee surface.",
                requirement_ids=["req-table"],
                curation_candidate_id="candidate-p-table",
            ),
            ProductChoice(
                selection_id="selection-rug",
                product_id="p-rug",
                quantity=1,
                purpose="Soft floor layer.",
                requirement_ids=["req-rug"],
                curation_candidate_id="candidate-p-rug",
            ),
        ],
    )


class _Architect:
    def __init__(self, plan: DesignPlan, selection: ProductSelection) -> None:
        self._plan = plan
        self._selection = selection
        self.plan_requests: list[NewDesignHandoffRequest] = []
        self.selection_packets: list[CurationPacket] = []

    def make_plan(self, request: NewDesignHandoffRequest) -> DesignPlan:
        self.plan_requests.append(request)
        return self._plan

    def select_products(self, plan: DesignPlan, packet: CurationPacket) -> ProductSelection:
        assert plan == self._plan
        self.selection_packets.append(packet)
        return self._selection


class _AssetCurator:
    def __init__(self, packet: CurationPacket) -> None:
        self._packet = packet
        self.requests: list[CurationRequest] = []

    def curate(self, request: CurationRequest) -> CurationPacket:
        self.requests.append(request)
        return self._packet


def _catalog() -> InMemoryCatalog:
    return InMemoryCatalog(
        [
            *catalog_records(),
            type(catalog_records()[0])(
                product_id="p-table",
                name="Small Coffee Table",
                model_ref="model://table",
                width=0.8,
                depth=0.5,
                height=0.4,
                category="coffee_table",
                price_amount="150.00",
                currency="USD",
                keywords=("coffee", "table"),
            ),
        ]
    )


def test_living_room_handoff_selects_sofa_coffee_table_and_rug_with_hydrated_facts() -> None:
    plan = _plan()
    packet = _packet(plan)
    architect = _Architect(plan, _selection(plan, packet))
    curator = _AssetCurator(packet)

    result = NewDesignHandoff(architect, curator, _catalog()).run(
        NewDesignHandoffRequest(
            run_id="run-1",
            message="Design a living room with a sofa, small coffee table, and rug.",
            room_summary="4m x 3m room",
        )
    )

    assert [choice.product_id for choice in result.selection.selections] == [
        "p-sofa",
        "p-table",
        "p-rug",
    ]
    assert set(result.hydrated_snapshots) == {"p-sofa", "p-table", "p-rug"}
    assert result.hydrated_snapshots["p-table"].model_ref == "model://table"
    assert result.hydrated_snapshots["p-sofa"].price_amount == "499.00"
    assert len(curator.requests) == 1
    assert [role.role for role in curator.requests[0].roles] == ["sofa", "coffee_table", "rug"]


def test_missing_required_role_cannot_be_reported_as_success() -> None:
    plan = _plan()
    packet = _packet(plan)
    partial = _selection(plan, packet).model_copy(
        update={"selections": _selection(plan, packet).selections[:-1]}
    )

    with pytest.raises(HandoffError, match="req-rug"):
        NewDesignHandoff(_Architect(plan, partial), _AssetCurator(packet), _catalog()).run(
            NewDesignHandoffRequest(run_id="run-1", message="living room", room_summary="room")
        )


def test_selection_cannot_satisfy_a_multiple_quantity_role_with_too_few_products() -> None:
    plan = _plan().model_copy(
        update={
            "requested_product_roles": [
                RequestedProductRole(role="sofa", quantity=2, requirement_ids=["req-sofa"]),
                *list(_plan().requested_product_roles[1:]),
            ]
        }
    )
    packet = _packet(plan)

    with pytest.raises(HandoffError, match="sofa"):
        handoff = NewDesignHandoff(
            _Architect(plan, _selection(plan, packet)), _AssetCurator(packet), _catalog()
        )
        handoff.run(
            NewDesignHandoffRequest(run_id="run-1", message="living room", room_summary="room")
        )


def test_curator_searches_each_requested_role_once() -> None:
    plan = _plan()

    class _RecordingCatalog(InMemoryCatalog):
        def __init__(self) -> None:
            super().__init__(
                [
                    *catalog_records(),
                    type(catalog_records()[0])(
                        product_id="p-table",
                        name="Small Coffee Table",
                        model_ref="model://table",
                        width=0.8,
                        depth=0.5,
                        height=0.4,
                        category="coffee_table",
                        price_amount="150.00",
                        currency="USD",
                        keywords=("coffee", "table"),
                    ),
                ]
            )
            self.queries: list[str] = []

        def search(
            self,
            query: str,
            *,
            max_price_usd: Decimal | None = None,
            max_width: float | None = None,
            max_depth: float | None = None,
        ) -> list[CatalogProduct]:
            self.queries.append(query)
            return super().search(
                query,
                max_price_usd=max_price_usd,
                max_width=max_width,
                max_depth=max_depth,
            )

    catalog = _RecordingCatalog()
    curator = CatalogAssetCurator.from_catalog(catalog)
    packet = curator.curate(
        CurationRequest.from_plan(
            run_id="run-1", plan=plan, max_budget_usd=Decimal("1000")
        )
    )

    assert len(catalog.queries) == 3
    assert {candidate.product_id for candidate in packet.candidates} >= {
        "p-sofa",
        "p-table",
        "p-rug",
    }


def test_curation_request_cannot_omit_or_replace_a_design_plan_role() -> None:
    plan = _plan()
    request = CurationRequest.from_plan(run_id="run-1", plan=plan, max_budget_usd=None)

    assert request.roles == plan.requested_product_roles


def test_catalog_transport_gets_one_technical_retry_without_changing_the_architect_plan() -> None:
    plan = _plan()
    packet = _packet(plan)
    architect = _Architect(plan, _selection(plan, packet))

    class _FlakyCurator(_AssetCurator):
        def __init__(self, packet: CurationPacket) -> None:
            super().__init__(packet)
            self.attempts = 0

        def curate(self, request: CurationRequest) -> CurationPacket:
            self.attempts += 1
            if self.attempts == 1:
                raise CatalogTransportError("temporary outage")
            return super().curate(request)

    curator = _FlakyCurator(packet)
    NewDesignHandoff(architect, curator, _catalog()).run(
        NewDesignHandoffRequest(run_id="run-1", message="living room", room_summary="room")
    )

    assert curator.attempts == 2
    assert len(architect.plan_requests) == 1


def test_non_transport_empty_curation_is_not_retried() -> None:
    plan = _plan()
    architect = _Architect(plan, _selection(plan, _packet(plan)))
    empty = CurationPacket(
        artifact_id="empty",
        provenance=ArtifactProvenance(
            run_id="run-1",
            producer="asset_curator",
            attempt=1,
            consumed_artifact_ids=[plan.artifact_id],
        ),
    )
    curator = _AssetCurator(empty)

    with pytest.raises(HandoffError, match="no candidates"):
        NewDesignHandoff(architect, curator, _catalog()).run(
            NewDesignHandoffRequest(run_id="run-1", message="living room", room_summary="room")
        )

    assert len(curator.requests) == 1


@pytest.mark.parametrize(
    ("artifact", "message"),
    [
        (
            "packet",
            "Curation Packet must belong to the Design Plan run",
        ),
        (
            "selection",
            "Product Selection must record the Design Plan and Curation Packet",
        ),
    ],
)
def test_handoff_rejects_artifacts_without_the_preceding_lineage(
    artifact: str, message: str
) -> None:
    plan = _plan()
    packet = _packet(plan)
    selection = _selection(plan, packet)
    if artifact == "packet":
        packet = packet.model_copy(
            update={
                "provenance": packet.provenance.model_copy(update={"run_id": "other-run"})
            }
        )
    else:
        selection = selection.model_copy(
            update={
                "provenance": selection.provenance.model_copy(
                    update={"consumed_artifact_ids": [plan.artifact_id]}
                )
            }
        )

    with pytest.raises(HandoffError, match=message):
        NewDesignHandoff(_Architect(plan, selection), _AssetCurator(packet), _catalog()).run(
            NewDesignHandoffRequest(run_id="run-1", message="living room", room_summary="room")
        )


def test_live_architect_and_curator_have_asymmetric_static_tool_authorization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, Any]] = []

    class _Agent:
        def __init__(self, response: object) -> None:
            self._response = response

        def invoke(self, payload: object) -> dict[str, object]:
            return {"structured_response": self._response}

    responses = iter(
        [
            {
                "direction": {"summary": "Warm room."},
                "requirements": [
                    {
                        "id": "req-sofa",
                        "statement": "Provide one sofa.",
                        "source": "user_request",
                        "strength": "hard_constraint",
                        "category": "functional",
                        "verification_method": "catalog_hydration",
                    }
                ],
                "requested_product_roles": [
                    {"role": "sofa", "quantity": 1, "requirement_ids": ["req-sofa"]}
                ],
            },
            {"candidates": []},
        ]
    )

    def fake_create_agent(**kwargs: Any) -> _Agent:
        captured.append(kwargs)
        response_type = kwargs["response_format"]
        return _Agent(response_type.model_validate(next(responses)))

    monkeypatch.setattr("livinit_agent.specialists.create_agent", fake_create_agent)
    architect = LangChainArchitect(cast(BaseChatModel, object()))
    plan = architect.make_plan(
        NewDesignHandoffRequest(run_id="run-1", message="living room", room_summary="room")
    )
    curator = LangChainAssetCurator(cast(BaseChatModel, object()), _catalog())
    curator.curate(CurationRequest.from_plan(run_id="run-1", plan=plan, max_budget_usd=None))

    assert [tool.name for tool in captured[0]["tools"]] == ["load_skill"]
    assert [tool.name for tool in captured[1]["tools"]] == [
        "search_products",
        "get_product_details",
        "load_skill",
    ]


def test_live_curator_rejects_a_candidate_not_returned_by_its_authorized_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Agent:
        def invoke(self, payload: object) -> dict[str, object]:
            return {
                "structured_response": {
                    "candidates": [
                        {
                            "requested_role": "sofa",
                            "product_id": "p-sofa",
                            "rank": 1,
                            "rationale": "Looks suitable.",
                            "requirement_ids": ["req-sofa"],
                        }
                    ]
                }
            }

    def fake_create_agent(**kwargs: Any) -> _Agent:
        response_type = kwargs["response_format"]
        agent = _Agent()
        original_invoke = agent.invoke

        def invoke(payload: object) -> dict[str, object]:
            response = original_invoke(payload)
            response["structured_response"] = response_type.model_validate(
                response["structured_response"]
            )
            return response

        agent.invoke = invoke  # type: ignore[method-assign]
        return agent

    monkeypatch.setattr("livinit_agent.specialists.create_agent", fake_create_agent)

    with pytest.raises(SpecialistError, match="authorized requested-role search"):
        LangChainAssetCurator(cast(BaseChatModel, object()), _catalog()).curate(
            CurationRequest.from_plan(run_id="run-1", plan=_plan(), max_budget_usd=None)
        )

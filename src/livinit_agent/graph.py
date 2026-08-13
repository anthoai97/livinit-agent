"""The Design Conversation Module graph, registered in ``langgraph.json``.

Flow:

    START -> prepare_turn -> (invalid baseline) -----------------> END
                          \\-> classify -> new_design ------------> design_turn -> END
                                        -> move_product_instances -> move_products -> END
                                        -> design_question --------> answer_question -> END
                                        -> unsupported_or_unclear --> unsupported -> END
                                        -> (classifier failure) ---> END  (run_failed)

``prepare_turn`` runs before any model, so a malformed document, an unsupported room,
or unusable baseline Product facts return ``invalid_input`` without a model request.
Classification returns data only; LangGraph — not the model — selects the next branch.
A classifier failure surfaces as ``run_failed`` and routes straight to END.

The exported ``graph`` is compiled without a checkpointer (Agent Server injects
persistence). Direct tests compile ``build_design_conversation()`` with an
``InMemorySaver`` and may inject a scripted model, Designer, and catalog.
"""

from __future__ import annotations

import os
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Annotated, Any, TypedDict

from langgraph.config import get_config
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from livinit_agent.catalog import CatalogTransportError, ProductCatalog, build_catalog
from livinit_agent.classify import classify_request
from livinit_agent.context import room_summary
from livinit_agent.contracts.design import (
    ArtifactProvenance,
    CurationPacket,
    DesignPlan,
    LayoutProposal,
    ProductSelection,
    ReviewDecision,
)
from livinit_agent.contracts.io import (
    Answer,
    CallerInput,
    CandidateFailed,
    CandidateSummary,
    DecisionRequired,
    InvalidInput,
    NoChange,
    PreviewResult,
    ProposedOperationBatch,
    RootAction,
    RunFailed,
    Unsupported,
    ValidatedCandidate,
    ValidationIssue,
    canonical_terminal_result,
)
from livinit_agent.contracts.studio import StudioDesignDocument
from livinit_agent.design_reviewer import (
    DesignReviewer,
    LangChainDesignReviewer,
    review_request,
    validate_review_decision,
)
from livinit_agent.designer import (
    AnswerRequest,
    Designer,
    DesignerError,
    DesignerLimitError,
    InstanceContext,
    InstanceFact,
    MoveProposal,
    MoveRequest,
    NewDesignProposal,
    NewDesignRepairContext,
    NewDesignRequest,
    RejectedInstance,
    RepairContext,
    build_designer,
)
from livinit_agent.domain.baseline import check_baseline_products
from livinit_agent.domain.candidate import build_move_candidate, build_new_design_candidate
from livinit_agent.domain.diff import (
    UnsupportedOperationError,
    apply_operations,
    diff_move_operations,
    diff_new_design_operations,
)
from livinit_agent.domain.digest import baseline_digest
from livinit_agent.domain.hydration import hydrate_selected
from livinit_agent.domain.preview import top_down_preview
from livinit_agent.domain.room import NormalizedRoom, RoomRejection, normalize_room
from livinit_agent.domain.validation import known_cost, validate_move, validate_new_design
from livinit_agent.model import ModelConfigError, ModelError, StructuredModel, build_model
from livinit_agent.repair_routing import (
    RepairRoute,
    apply_decision_choice,
    find_hard_constraint_conflict,
    route_review_decision,
    route_validation_issues,
)
from livinit_agent.runtime_limits import (
    RuntimeLimitConfigurationError,
    RuntimeLimitExceeded,
    RuntimeTurnTimeoutError,
    activate_turn_budget,
    ensure_turn_budget,
    finish_turn_budget,
    start_turn_budget,
)
from livinit_agent.spatial_planner import (
    ExistingProductInstanceFact,
    LangChainSpatialPlanner,
    MoveLayoutRequest,
    NewLayoutRequest,
    SpatialPlanner,
    compact_room,
    move_proposal_from_layout,
    new_design_proposal_from_layout,
    selected_product_facts,
    validate_move_layout_handoff,
    validate_new_layout_handoff,
)
from livinit_agent.specialists import (
    HandoffError,
    LangChainArchitect,
    LangChainAssetCurator,
    NewDesignHandoff,
    NewDesignHandoffRequest,
    SpecialistError,
    SpecialistLimitError,
)
from livinit_agent.tracing import (
    TraceEventName,
    emit_trace,
    finish_trace_turn,
    start_trace_turn,
    trace_turn_id,
)

# Bound on the earlier user-visible messages projected into model-visible context.
MAX_HISTORY_MESSAGES = 10
# Bound on Product Instances detailed in model-visible question context. The true
# total is always in the Room summary, so a capped detail list stays faithful.
MAX_CONTEXT_INSTANCES = 50
# One Proposed Operation Batch permits 1-50 operations.
MAX_BATCH_OPERATIONS = 50
_DEV_CHAT_COMPAT_ENV = "LIVINIT_DEV_CHAT_COMPAT"

# Explicit noun phrases supported by the useful first-slice demo. This is a narrow,
# deterministic gate, not an attempt to interpret arbitrary interior-design intent.
_EXPLICIT_PRODUCT_REQUIREMENTS: dict[str, tuple[re.Pattern[str], set[str]]] = {
    "sofa": (re.compile(r"\b(?:sofas?|couches?)\b", re.IGNORECASE), {"sofa", "couch"}),
    "coffee_table": (
        re.compile(r"\bcoffee\s+tables?\b", re.IGNORECASE),
        {"coffee_table"},
    ),
    "rug": (
        re.compile(r"\b(?:rugs?|carpets?|runners?)\b", re.IGNORECASE),
        {"rug", "area_rug", "carpet", "runner"},
    ),
}


@dataclass
class Repairable:
    """A single attempt failed on repairable grounds (a factual or size issue).

    Only these grounds consume the one Designer repair; unsupported operation types,
    replay mismatches, and infrastructure failures return a terminal dict instead.
    ``build_repair`` turns the rendered issues into the action-specific repair context
    the next Designer invocation receives (it has already captured the prior proposal).
    """

    issues: list[ValidationIssue]
    build_repair: Callable[[list[str]], Any]
    review: ReviewDecision | None = None


def _model_config_failed(exc: ModelConfigError) -> dict[str, Any]:
    """A configuration / provider-initialization failure crosses as a safe run_failed."""
    return {
        "result": RunFailed(
            code="model_unavailable",
            message=f"The model profile could not be initialized. {exc}",
        ).model_dump(mode="json")
    }


def _designer_run_failed(exc: DesignerError, detail: str) -> dict[str, Any]:
    """Map any Designer failure to a safe run_failed (a limit gets its own code)."""
    if isinstance(exc, DesignerLimitError):
        return {
            "result": RunFailed(
                code="model_or_tool_limit",
                message="The designer exceeded its model- or tool-call budget.",
            ).model_dump(mode="json")
        }
    return {"result": RunFailed(code="designer_failed", message=detail).model_dump(mode="json")}


def _specialist_run_failed(code: str) -> dict[str, Any]:
    """Map a specialist failure to a safe, non-partial terminal result."""
    messages = {
        "model_or_tool_limit": "A specialist exceeded its model- or tool-call budget.",
        "spatial_planner_failed": "The Spatial Planner could not produce a layout proposal.",
        "design_reviewer_failed": "The Design Reviewer could not produce a valid review decision.",
        "specialist_handoff_failed": "A specialist handoff failed its typed boundary checks.",
        "specialist_failed": "A specialist could not produce a valid design artifact.",
    }
    return {"result": RunFailed(code=code, message=messages[code]).model_dump(mode="json")}


_CompletedResult = (
    Answer | NoChange | Unsupported | ValidatedCandidate | CandidateFailed | DecisionRequired
)


def _review_not_applicable() -> ReviewDecision:
    """Record the pre-review first-slice outcome in the new public result contract."""
    return ReviewDecision(
        artifact_id=uuid.uuid4().hex,
        provenance=ArtifactProvenance(
            run_id=uuid.uuid4().hex,
            producer="orchestrator",
            attempt=1,
        ),
        outcome="not_applicable",
    )


def _completed(
    user_message: str,
    result: _CompletedResult,
    *,
    development_chat_mode: bool = False,
) -> dict[str, Any]:
    """A completed conversational turn: the terminal result plus the appended pair of
    the user message and the terminal user-facing response."""
    if development_chat_mode:
        # Agent Chat UI already submitted the human message. Its single assistant
        # message is added at the terminal boundary after canonical serialization.
        messages: list[Any] = []
    else:
        messages = [user_message, result.message]
    return {
        "result": result.model_dump(mode="json"),
        "messages": messages,
    }


def _render_issue(issue: ValidationIssue) -> str:
    """A complete, model-visible rendering of one deterministic issue for repair."""
    parts = [f"{issue.rule}: {issue.explanation}"]
    if issue.identities:
        parts.append(f"(affects {', '.join(issue.identities)})")
    if issue.evidence:
        parts.append(f"[evidence: {issue.evidence}]")
    return " ".join(parts)


def _explicit_product_issues(
    message: str, candidate: StudioDesignDocument
) -> list[ValidationIssue]:
    """Reject omission of explicit first-slice Product types from the user brief."""
    present = {
        (entity.asset_snapshot.category or "").strip().lower().replace("-", "_").replace(" ", "_")
        for entity in candidate.entities.values()
    }
    missing = [
        product_type
        for product_type, (pattern, accepted_categories) in _EXPLICIT_PRODUCT_REQUIREMENTS.items()
        if pattern.search(message) and present.isdisjoint(accepted_categories)
    ]
    if not missing:
        return []
    readable = ", ".join(product_type.replace("_", " ") for product_type in missing)
    return [
        ValidationIssue(
            rule="brief_fulfillment",
            identities=missing,
            evidence=f"The user explicitly requested: {readable}.",
            explanation=f"The proposal omitted explicitly requested Product types: {readable}.",
        )
    ]


def _run_with_one_repair(
    *,
    root_action: RootAction,
    failure_message: str,
    user_message: str,
    development_chat_mode: bool,
    attempt: Callable[[Any], dict[str, Any] | Repairable],
) -> dict[str, Any]:
    """Run one attempt; on a repairable failure, run exactly one replacement attempt."""
    first = attempt(None)
    if isinstance(first, dict):
        return first  # validated / no_change / run_failed — no repair consumed
    repair = first.build_repair([_render_issue(issue) for issue in first.issues])
    second = attempt(repair)
    if isinstance(second, dict):
        return second
    failed = CandidateFailed(root_action=root_action, issues=second.issues, message=failure_message)
    return _completed(user_message, failed, development_chat_mode=development_chat_mode)


def _preview(candidate: StudioDesignDocument) -> PreviewResult:
    """Render a non-blocking top-down Preview of the verified Candidate.

    A Preview failure is reported inside ``validated_candidate`` and never changes the
    operation batch or invalidates the Candidate.
    """
    try:
        return top_down_preview(candidate)
    except Exception:  # non-blocking: report failure without touching the batch
        return PreviewResult(
            status="failed", failure="The top-down preview could not be generated."
        )


def _append_messages(existing: list[Any] | None, new: list[Any]) -> list[Any]:
    """Append production strings; merge chat message dictionaries by stable id."""
    merged: list[Any] = []
    message_indexes: dict[str, int] = {}
    for message in [*(existing or []), *new]:
        message_id = message.get("id") if isinstance(message, dict) else None
        if isinstance(message_id, str) and message_id:
            prior_index = message_indexes.get(message_id)
            if prior_index is not None:
                merged[prior_index] = message
                continue
            message_indexes[message_id] = len(merged)
        merged.append(message)
    return merged


def _development_chat_compat_enabled() -> bool:
    return os.environ.get(_DEV_CHAT_COMPAT_ENV, "").lower() in {"1", "true", "yes", "on"}


def _message_text(message: Any) -> str:
    """Extract visible text from a string or an Agent Chat UI message object."""
    if isinstance(message, str):
        return message
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return "\n".join(
        str(part["text"])
        for part in content
        if isinstance(part, dict)
        and part.get("type") == "text"
        and isinstance(part.get("text"), str)
    )


def _latest_human_message(messages: list[Any] | None) -> Any | None:
    for message in reversed(messages or []):
        if isinstance(message, dict) and message.get("type") == "human" and _message_text(message):
            return message
    return None


def _recent_message_texts(messages: list[Any] | None) -> list[str]:
    history: list[str] = []
    for message in messages or []:
        # Development assistant messages mirror the complete canonical FE result.
        # Keep them visible for inspection, but do not feed that payload to a model.
        if isinstance(message, dict) and message.get("type") == "ai":
            continue
        text = _message_text(message)
        if not text:
            continue
        history.append(text)
    return history[-MAX_HISTORY_MESSAGES:]


def _development_chat_baseline() -> dict[str, Any]:
    """A fixed empty room for the generic Agent Chat UI development bridge only."""
    return {
        "schema_version": "studio-design.v2",
        "room": {
            "room_id": "development-chat-room",
            "geometry": {
                "room_area": [4.0, 3.0],
                "room_vertices": [
                    [0.0, 0.0],
                    [4.0, 0.0],
                    [4.0, 3.0],
                    [0.0, 3.0],
                ],
                "wall_height": 2.5,
                "room_doors": [],
                "room_windows": [],
            },
        },
        "entities": {},
        "surface_finishes": {},
        "studio_state": {"schema_version": 1},
    }


def _instance_context(document: StudioDesignDocument) -> list[InstanceContext]:
    """A bounded, compact per-instance projection for a question.

    Field-narrowed (never the whole Studio document) and count-bounded. The true
    total instance count is always conveyed separately by ``room_summary``, so a
    capped detail list stays faithful about how many products the room holds.
    """
    entities = list(document.entities.items())[:MAX_CONTEXT_INSTANCES]
    return [
        InstanceContext(
            entity_id=entity_id,
            product=entity.asset_snapshot.name,
            category=entity.asset_snapshot.category,
            width=entity.asset_snapshot.width,
            depth=entity.asset_snapshot.depth,
            height=entity.asset_snapshot.height,
            price_amount=entity.asset_snapshot.price_amount,
            currency=entity.asset_snapshot.currency,
            position=entity.transform.position,
        )
        for entity_id, entity in entities
    ]


def _max_budget_usd(state: State) -> Decimal | None:
    raw = state.get("max_budget_usd")
    if raw is None:
        return None
    try:
        return Decimal(str(raw))
    except (InvalidOperation, ValueError):
        return None


class State(TypedDict, total=False):
    # Caller-supplied turn (baseline stays raw so a malformed document surfaces as a
    # typed invalid_input rather than a framework validation error).
    message: str
    baseline: dict[str, Any]
    baseline_revision: int
    max_budget_usd: Any
    decision_response: dict[str, str] | None
    # Application-owned thread State, checkpointed for user-visible continuity: the
    # user-visible messages and the last observed baseline revision + canonical digest.
    # Deterministic reducers/writes only; no model writes here, and no duplicate
    # Design, Candidate, report, batch, or result is ever checkpointed.
    messages: Annotated[list[Any], _append_messages]
    last_baseline_revision: int
    last_baseline_digest: str
    # Invocation-local routing + output (overwritten each turn; cleared by prepare_turn).
    development_chat_mode: bool
    root_action: str
    result: dict[str, Any]


def _complete_validated_candidate(
    state: State, result: ValidatedCandidate, candidate: StudioDesignDocument
) -> dict[str, Any]:
    """Complete a validated turn and adopt it only for the development chat adapter."""
    development_chat_mode = state.get("development_chat_mode", False)
    completed = _completed(
        state["message"],
        result,
        development_chat_mode=development_chat_mode,
    )
    if not development_chat_mode:
        return completed

    next_revision = state["baseline_revision"] + 1
    completed.update(
        {
            "baseline": candidate.model_dump(mode="json"),
            "baseline_revision": next_revision,
            "last_baseline_revision": next_revision,
            "last_baseline_digest": baseline_digest(candidate),
        }
    )
    return completed


def build_design_conversation(
    model: StructuredModel | None = None,
    designer: Designer | None = None,
    catalog: ProductCatalog | None = None,
    architect: Any | None = None,
    asset_curator: Any | None = None,
    spatial_planner: SpatialPlanner | None = None,
    design_reviewer: DesignReviewer | None = None,
) -> StateGraph[State, Any, Any, Any]:
    """Build the Module's graph. Compile without a checkpointer for Agent Server."""
    resolved_model = model
    resolved_designer = designer
    resolved_catalog = catalog
    resolved_architect = architect
    resolved_asset_curator = asset_curator
    resolved_spatial_planner = spatial_planner
    resolved_design_reviewer = design_reviewer
    resolved_chat_model: Any | None = None
    use_specialists = (
        designer is None
        or architect is not None
        or asset_curator is not None
        or spatial_planner is not None
    )
    review_enabled = designer is None or design_reviewer is not None

    def _trace(
        state: State,
        event: TraceEventName,
        *,
        run_id: str | None = None,
        specialist: str | None = None,
        attempt: int | None = None,
        artifact_ids: list[str] | None = None,
        consumed_artifact_ids: list[str] | None = None,
        loaded_skills: list[Any] | None = None,
        result: str | None = None,
        failure_code: str | None = None,
        retryable: bool | None = None,
        details: dict[str, str | int | float | bool] | None = None,
    ) -> None:
        """Emit redacted, custom-stream-only progress without adding trace State."""
        turn_id = trace_turn_id(_turn_key())
        if turn_id is None:
            return
        emit_trace(
            event,
            turn_id=turn_id,
            run_id=run_id,
            specialist=specialist,
            attempt=attempt,
            artifact_ids=artifact_ids,
            consumed_artifact_ids=consumed_artifact_ids,
            loaded_skills=loaded_skills,
            result=result,
            failure_code=failure_code,
            retryable=retryable,
            details=details,
        )

    def _trace_artifact(state: State, artifact: Any) -> None:
        provenance = getattr(artifact, "provenance", None)
        if provenance is None:
            return
        _trace(
            state,
            "artifact_created",
            run_id=provenance.run_id,
            specialist=provenance.producer,
            attempt=provenance.attempt,
            artifact_ids=[artifact.artifact_id],
            consumed_artifact_ids=list(provenance.consumed_artifact_ids),
            loaded_skills=list(provenance.loaded_skills),
        )
        for skill in provenance.loaded_skills:
            _trace(
                state,
                "skill_loaded",
                run_id=provenance.run_id,
                specialist=provenance.producer,
                attempt=provenance.attempt,
                loaded_skills=[skill],
            )

    def _trace_specialist_start(
        state: State, specialist: str, *, run_id: str, attempt: int
    ) -> None:
        _trace(state, "specialist_started", run_id=run_id, specialist=specialist, attempt=attempt)

    def _trace_specialist_completed(
        state: State,
        specialist: str,
        *,
        run_id: str,
        attempt: int,
        failure_code: str | None = None,
        retryable: bool = False,
    ) -> None:
        _trace(
            state,
            "specialist_completed",
            run_id=run_id,
            specialist=specialist,
            attempt=attempt,
            result="failed" if failure_code is not None else "completed",
            failure_code=failure_code,
            retryable=retryable if failure_code is not None else None,
        )

    def _trace_designer_skills(
        state: State,
        designer: Any | None,
        *,
        specialist: str,
        run_id: str,
        attempt: int,
    ) -> None:
        """Expose Skill evidence for Designer calls that do not mint an Artifact."""
        skill_trace = getattr(designer, "latest_skill_trace", None)
        loaded_skills = getattr(skill_trace, "loaded_skills", ())
        for skill in loaded_skills:
            _trace(
                state,
                "skill_loaded",
                run_id=run_id,
                specialist=specialist,
                attempt=attempt,
                loaded_skills=[skill],
            )

    def _turn_key() -> str:
        """Identify the active invocation without adding tracing data to State."""
        try:
            configurable = get_config().get("configurable", {})
        except RuntimeError:
            return "direct"
        runtime = configurable.get("__pregel_runtime")
        control = getattr(runtime, "control", None)
        if control is not None:
            # LangGraph replaces the Runtime wrapper for each node but keeps the
            # RunControl object for one invocation. Its process-local identity keeps
            # overlapping no-thread-id runs separate without checkpointing metadata.
            return f"control:{id(control)}"
        thread_id = configurable.get("thread_id")
        if isinstance(thread_id, str) and thread_id:
            return f"thread:{thread_id}"
        return "direct"

    def _current_turn_id() -> str:
        turn_id = trace_turn_id(_turn_key())
        if turn_id is None:
            raise RuntimeError("The Design Conversation trace turn was not initialized.")
        return turn_id

    def _turn_timeout_result(state: State) -> dict[str, Any]:
        return {
            "result": RunFailed(
                code="turn_timeout",
                message="The design turn exceeded its total time budget.",
            ).model_dump(mode="json")
        }

    def _catalog_timeout_result(state: State) -> dict[str, Any]:
        _trace(
            state,
            "catalog_completed",
            result="failed",
            failure_code="tool_timeout",
            retryable=True,
        )
        return {
            "result": RunFailed(
                code="catalog_timeout",
                message="A product catalog operation exceeded its Tool time limit.",
            ).model_dump(mode="json")
        }

    def _model_timeout_result(state: State) -> dict[str, Any]:
        return {
            "result": RunFailed(
                code="model_timeout",
                message="A specialist exceeded its model time limit.",
            ).model_dump(mode="json")
        }

    def _runtime_limit_result(state: State, exc: RuntimeLimitExceeded) -> dict[str, Any]:
        """Map bounded external stages to safe, stage-specific terminal failures."""
        if isinstance(exc, RuntimeTurnTimeoutError) or exc.stage == "turn":
            return _turn_timeout_result(state)
        if exc.stage == "tool":
            return _catalog_timeout_result(state)
        return _model_timeout_result(state)

    def _timeout_failure_code(exc: RuntimeLimitExceeded) -> str:
        if isinstance(exc, RuntimeTurnTimeoutError) or exc.stage == "turn":
            return "turn_timeout"
        return "tool_timeout" if exc.stage == "tool" else "model_timeout"

    def _invalidated_artifact_ids(
        directive: Any,
        *,
        plan: DesignPlan | None,
        packet: CurationPacket | None,
        selection: ProductSelection | None,
        layout: LayoutProposal | None,
        review: ReviewDecision | None,
    ) -> list[str]:
        """Name the exact prior Artifacts invalidated by one repair directive."""
        artifacts = {
            "design_plan": plan,
            "curation_packet": packet,
            "product_selection": selection,
            "layout_proposal": layout,
            "review_decision": review,
        }
        return [
            artifact.artifact_id
            for artifact_type in directive.invalidated_artifact_types
            if (artifact := artifacts.get(artifact_type)) is not None
        ]

    def _enter_turn_node(state: State) -> dict[str, Any] | None:
        """Activate and enforce the one total budget at each graph-node boundary."""
        turn_id = _current_turn_id()
        activate_turn_budget(turn_id)
        try:
            ensure_turn_budget()
        except RuntimeLimitExceeded as exc:
            return _runtime_limit_result(state, exc)
        return None

    def _model() -> StructuredModel:
        nonlocal resolved_model
        if resolved_model is None:
            resolved_model = build_model()
        return resolved_model

    def _catalog() -> ProductCatalog:
        nonlocal resolved_catalog
        if resolved_catalog is None:
            resolved_catalog = build_catalog()
        return resolved_catalog

    def _designer() -> Designer:
        nonlocal resolved_designer
        if resolved_designer is None:
            resolved_designer = build_designer(_catalog())
        return resolved_designer

    def _architect() -> Any:
        nonlocal resolved_architect
        if resolved_architect is None:
            resolved_architect = LangChainArchitect(_chat_model())
        return resolved_architect

    def _asset_curator() -> Any:
        nonlocal resolved_asset_curator
        if resolved_asset_curator is None:
            resolved_asset_curator = LangChainAssetCurator(_chat_model(), _catalog())
        return resolved_asset_curator

    def _spatial_planner() -> SpatialPlanner:
        nonlocal resolved_spatial_planner
        if resolved_spatial_planner is None:
            resolved_spatial_planner = LangChainSpatialPlanner(_chat_model())
        return resolved_spatial_planner

    def _design_reviewer() -> DesignReviewer:
        nonlocal resolved_design_reviewer
        if resolved_design_reviewer is None:
            resolved_design_reviewer = LangChainDesignReviewer(_chat_model())
        return resolved_design_reviewer

    def _chat_model() -> Any:
        nonlocal resolved_chat_model
        if resolved_chat_model is not None:
            return resolved_chat_model

        from livinit_agent.model import build_chat_model

        resolved_chat_model = build_chat_model()
        return resolved_chat_model

    def prepare_turn(state: State) -> dict[str, Any]:
        turn_key = _turn_key()
        turn_id = start_trace_turn(turn_key)
        try:
            start_turn_budget(turn_id)
        except RuntimeLimitConfigurationError:
            return {
                "result": RunFailed(
                    code="runtime_limit_configuration",
                    message="A configured runtime limit is invalid.",
                ).model_dump(mode="json"),
            }
        emit_trace("turn_started", turn_id=turn_id)
        development_chat_mode = False
        message = state.get("message")
        baseline = state.get("baseline")
        baseline_revision = state.get("baseline_revision")
        max_budget_usd = state.get("max_budget_usd")
        decision_response = state.get("decision_response")
        if _development_chat_compat_enabled():
            chat_message = _latest_human_message(state.get("messages"))
            if chat_message is not None:
                # The generic Agent Chat UI posts only a LangChain human message.
                # In this explicit development mode, bridge it to the caller contract
                # with a fixed empty room on the first turn. A validated Candidate is
                # adopted below, so later turns operate on the actual current layout.
                development_chat_mode = True
                message = _message_text(chat_message)
                if state.get("development_chat_mode", False) and state.get("baseline"):
                    baseline = state["baseline"]
                    baseline_revision = state.get("baseline_revision", 0)
                else:
                    baseline = _development_chat_baseline()
                    baseline_revision = 0
                max_budget_usd = None
        try:
            turn = CallerInput.model_validate(
                {
                    "message": message,
                    "baseline": baseline,
                    "baseline_revision": baseline_revision,
                    "max_budget_usd": max_budget_usd,
                    "decision_response": decision_response,
                }
            )
        except ValidationError:
            return {
                "result": InvalidInput(
                    code="malformed_input",
                    message="The baseline design document or turn fields are malformed "
                    "or incomplete.",
                ).model_dump(mode="json")
            }

        room = normalize_room(turn.baseline.room.geometry)
        if isinstance(room, RoomRejection):
            return {
                "result": InvalidInput(code=room.code, message=room.message).model_dump(mode="json")
            }

        rejection = check_baseline_products(turn.baseline)
        if rejection is not None:
            return {
                "result": InvalidInput(code=rejection.code, message=rejection.message).model_dump(
                    mode="json"
                )
            }

        # Baseline reconciliation against the last observed markers (ticket 08). A lower
        # revision is stale; the same revision with a different canonical digest is a
        # conflict. Both fail before classification and leave prior thread State intact.
        current_revision = turn.baseline_revision
        current_digest = baseline_digest(turn.baseline)
        prior_revision = state.get("last_baseline_revision")
        prior_digest = state.get("last_baseline_digest")
        if prior_revision is not None:
            if current_revision < prior_revision:
                return {
                    "result": InvalidInput(
                        code="stale_baseline",
                        message="The baseline revision is older than the last observed "
                        "revision for this conversation.",
                    ).model_dump(mode="json")
                }
            if current_revision == prior_revision and current_digest != prior_digest:
                return {
                    "result": InvalidInput(
                        code="revision_conflict",
                        message="The baseline shares its revision with a different "
                        "document already observed for this conversation.",
                    ).model_dump(mode="json")
                }

        # Valid turn: update the last-observed markers and clear any prior terminal
        # result so a resumed thread re-classifies instead of short-circuiting to END.
        return {
            "message": turn.message,
            "baseline": turn.baseline.model_dump(mode="json"),
            "baseline_revision": turn.baseline_revision,
            "max_budget_usd": turn.max_budget_usd,
            "decision_response": (
                turn.decision_response.model_dump(mode="json")
                if turn.decision_response is not None
                else None
            ),
            "result": {},
            "last_baseline_revision": current_revision,
            "last_baseline_digest": current_digest,
            "development_chat_mode": development_chat_mode,
        }

    def classify(state: State) -> dict[str, Any]:
        if timed_out := _enter_turn_node(state):
            return timed_out
        document = StudioDesignDocument.model_validate(state["baseline"])
        _trace(state, "classification_started")
        try:
            action = classify_request(_model(), state["message"], room_summary(document))
        except ModelConfigError as exc:
            return _model_config_failed(exc)
        except RuntimeLimitExceeded as exc:
            _trace(
                state,
                "classification_completed",
                result="failed",
                failure_code=_timeout_failure_code(exc),
                retryable=True,
            )
            return _runtime_limit_result(state, exc)
        except ModelError:
            _trace(
                state,
                "classification_completed",
                result="failed",
                failure_code="classifier_failed",
                retryable=False,
            )
            return {
                "result": RunFailed(
                    code="classifier_failed",
                    message="The request could not be classified.",
                ).model_dump(mode="json")
            }
        _trace(state, "classification_completed", result=action)
        return {"root_action": action}

    def answer_question(state: State) -> dict[str, Any]:
        if timed_out := _enter_turn_node(state):
            return timed_out
        document = StudioDesignDocument.model_validate(state["baseline"])
        request = AnswerRequest(
            message=state["message"],
            room_summary=room_summary(document),
            instances=_instance_context(document),
            recent_messages=_recent_message_texts(state.get("messages")),
        )
        run_id = _current_turn_id()
        designer: Designer | None = None
        try:
            _trace_specialist_start(state, "architect", run_id=run_id, attempt=1)
            designer = _designer()
            answer = designer.answer(request)
        except ModelConfigError as exc:
            _trace_designer_skills(
                state, designer, specialist="architect", run_id=run_id, attempt=1
            )
            _trace_specialist_completed(
                state,
                "architect",
                run_id=run_id,
                attempt=1,
                failure_code="model_unavailable",
            )
            return _model_config_failed(exc)
        except RuntimeLimitExceeded as exc:
            _trace_designer_skills(
                state, designer, specialist="architect", run_id=run_id, attempt=1
            )
            _trace_specialist_completed(
                state,
                "architect",
                run_id=run_id,
                attempt=1,
                failure_code=_timeout_failure_code(exc),
                retryable=True,
            )
            return _runtime_limit_result(state, exc)
        except DesignerError as exc:
            _trace_designer_skills(
                state, designer, specialist="architect", run_id=run_id, attempt=1
            )
            _trace_specialist_completed(
                state,
                "architect",
                run_id=run_id,
                attempt=1,
                failure_code="designer_failed",
            )
            return _designer_run_failed(exc, "The designer could not produce an answer.")
        _trace_designer_skills(state, designer, specialist="architect", run_id=run_id, attempt=1)
        _trace_specialist_completed(state, "architect", run_id=run_id, attempt=1)
        return _completed(
            state["message"],
            Answer(message=answer.answer, evidence=answer.evidence),
            development_chat_mode=state.get("development_chat_mode", False),
        )

    # --- move_product_instances ---------------------------------------------------

    def move_products(state: State) -> dict[str, Any]:
        if timed_out := _enter_turn_node(state):
            return timed_out
        baseline = StudioDesignDocument.model_validate(state["baseline"])
        room = normalize_room(baseline.room.geometry)
        if isinstance(room, RoomRejection):  # defensive: prepare_turn already validated
            return {
                "result": InvalidInput(code=room.code, message=room.message).model_dump(mode="json")
            }
        if use_specialists:
            return _attempt_specialist_move(state, baseline, room)
        return _run_with_one_repair(
            root_action="move_product_instances",
            failure_message="The move could not be validated after one repair.",
            user_message=state["message"],
            development_chat_mode=state.get("development_chat_mode", False),
            attempt=lambda repair: _attempt_move(state, baseline, room, repair=repair),
        )

    def _attempt_specialist_move(
        state: State,
        baseline: StudioDesignDocument,
        room: NormalizedRoom,
    ) -> dict[str, Any]:
        message = state["message"].lower()
        target_ids = {
            entity_id
            for entity_id, entity in baseline.entities.items()
            if entity_id.lower() in message
            or entity.asset_snapshot.name.lower() in message
            or (
                entity.asset_snapshot.category is not None
                and entity.asset_snapshot.category.lower().replace("_", " ") in message
            )
        }
        instances = [
            ExistingProductInstanceFact(
                entity_id=entity_id,
                product_id=entity.asset_id,
                width=entity.asset_snapshot.width,
                depth=entity.asset_snapshot.depth,
                height=entity.asset_snapshot.height,
                position=entity.transform.position,
                rotation=entity.transform.rotation,
                scale=entity.transform.scale,
            )
            for entity_id, entity in baseline.entities.items()
            if entity_id in target_ids
        ]
        if not instances:
            return _completed(
                state["message"],
                Unsupported(
                    message="The requested Product Instance could not be identified unambiguously."
                ),
                development_chat_mode=state.get("development_chat_mode", False),
            )
        if len(instances) > 1:
            return _completed(
                state["message"],
                Unsupported(
                    message=(
                        "The move request matches multiple Product Instances; name one instance "
                        "more specifically."
                    )
                ),
                development_chat_mode=state.get("development_chat_mode", False),
            )
        request = MoveLayoutRequest(
            run_id=uuid.uuid4().hex,
            message=state["message"],
            room=compact_room(room, baseline),
            instances=instances,
        )
        try:
            _trace_specialist_start(
                state, "spatial_planner", run_id=request.run_id, attempt=1
            )
            layout = _spatial_planner().move_products(request)
            validate_move_layout_handoff(request, layout)
            proposal = move_proposal_from_layout(layout)
        except RuntimeLimitExceeded as exc:
            _trace_specialist_completed(
                state,
                "spatial_planner",
                run_id=request.run_id,
                attempt=1,
                failure_code=_timeout_failure_code(exc),
                retryable=True,
            )
            return _runtime_limit_result(state, exc)
        except ModelConfigError as exc:
            _trace_specialist_completed(
                state,
                "spatial_planner",
                run_id=request.run_id,
                attempt=1,
                failure_code="model_unavailable",
            )
            return _model_config_failed(exc)
        except SpecialistLimitError:
            _trace_specialist_completed(
                state,
                "spatial_planner",
                run_id=request.run_id,
                attempt=1,
                failure_code="model_or_tool_limit",
            )
            return _specialist_run_failed("model_or_tool_limit")
        except SpecialistError:
            _trace_specialist_completed(
                state,
                "spatial_planner",
                run_id=request.run_id,
                attempt=1,
                failure_code="spatial_planner_failed",
            )
            return _specialist_run_failed("spatial_planner_failed")
        _trace_specialist_completed(state, "spatial_planner", run_id=request.run_id, attempt=1)
        _trace_artifact(state, layout)
        evaluated = _evaluate_move(state, baseline, room, proposal)
        if isinstance(evaluated, dict):
            return evaluated
        return _completed(
            state["message"],
            CandidateFailed(
                root_action="move_product_instances",
                issues=evaluated.issues,
                message="The move did not pass deterministic Validation.",
            ),
            development_chat_mode=state.get("development_chat_mode", False),
        )

    def _attempt_move(
        state: State,
        baseline: StudioDesignDocument,
        room: NormalizedRoom,
        *,
        repair: RepairContext | None,
    ) -> dict[str, Any] | Repairable:
        """One move attempt. A dict is terminal; a ``Repairable`` may consume the repair."""
        instances = [
            InstanceFact(
                entity_id=entity_id,
                product=entity.asset_snapshot.name,
                position=entity.transform.position,
                rotation=entity.transform.rotation,
                scale=entity.transform.scale,
            )
            for entity_id, entity in baseline.entities.items()
        ]
        request = MoveRequest(
            message=state["message"],
            room_summary=room_summary(baseline),
            instances=instances,
            recent_messages=_recent_message_texts(state.get("messages")),
            repair=repair,
        )
        try:
            proposal = _designer().propose_move(request)
        except RuntimeLimitExceeded as exc:
            return _runtime_limit_result(state, exc)
        except ModelConfigError as exc:
            return _model_config_failed(exc)
        except DesignerError as exc:
            return _designer_run_failed(exc, "The designer could not produce a move proposal.")

        return _evaluate_move(state, baseline, room, proposal)

    def _evaluate_move(
        state: State,
        baseline: StudioDesignDocument,
        room: NormalizedRoom,
        proposal: MoveProposal,
    ) -> dict[str, Any] | Repairable:
        """Evaluate one move Candidate, containing every unexpected failure as run_failed."""
        try:
            return _evaluate_move_core(state, baseline, room, proposal)
        except UnsupportedOperationError:
            return {"result": _unsupported_operation_result()}
        except Exception:  # unexpected candidate/diff/replay failure — not repairable
            return {"result": _candidate_evaluation_failed()}

    def _evaluate_move_core(
        state: State,
        baseline: StudioDesignDocument,
        room: NormalizedRoom,
        proposal: MoveProposal,
    ) -> dict[str, Any] | Repairable:
        def make_repair(rendered: list[str]) -> RepairContext:
            return RepairContext(prior_targets=proposal.targets, issues=rendered)

        candidate = build_move_candidate(baseline, proposal)
        report = validate_move(baseline, candidate, proposal, room)
        _trace(
            state,
            "validation_completed",
            result=report.status,
            details={"issue_count": len(report.issues)},
        )
        if report.status == "fail":
            return Repairable(issues=report.issues, build_repair=make_repair)

        _trace(state, "diff_started")
        operations = diff_move_operations(baseline, candidate)
        _trace(
            state,
            "diff_completed",
            result="completed",
            details={"operation_count": len(operations)},
        )
        if not operations:
            return _completed(
                state["message"],
                NoChange(
                    root_action="move_product_instances",
                    message="The requested move is already satisfied by the baseline.",
                ),
                development_chat_mode=state.get("development_chat_mode", False),
            )
        if len(operations) > MAX_BATCH_OPERATIONS:
            return Repairable(
                issues=[_size_issue(len(operations), "move")], build_repair=make_repair
            )

        replayed = apply_operations(baseline, operations)
        if baseline_digest(replayed) != baseline_digest(candidate):
            _trace(state, "replay_completed", result="failed", failure_code="replay_mismatch")
            return {"result": _replay_mismatch()}
        _trace(state, "replay_completed", result="completed")

        batch = ProposedOperationBatch(
            id=uuid.uuid4().hex,
            base_revision=state["baseline_revision"],
            operations=operations,
        )
        result = ValidatedCandidate(
            root_action="move_product_instances",
            base_revision=state["baseline_revision"],
            design=candidate,
            batch=batch,
            replay_verified=True,
            report=report,
            review=_review_not_applicable(),
            summary=CandidateSummary(text=f"Moved {len(operations)} product instance(s)."),
            known_cost=known_cost(candidate),
            preview=_preview(candidate),
            message="Here is the updated layout.",
        )
        _trace(
            state,
            "preview_completed",
            result=result.preview.status if result.preview is not None else "not_applicable",
        )
        return _complete_validated_candidate(state, result, candidate)

    # --- new_design ---------------------------------------------------------------

    def design_turn(state: State) -> dict[str, Any]:
        if timed_out := _enter_turn_node(state):
            return timed_out
        baseline = StudioDesignDocument.model_validate(state["baseline"])
        if baseline.entities:
            # new_design requires an empty room; a furnished baseline is out of slice.
            return _completed(
                state["message"],
                Unsupported(
                    message="A new design requires an empty room, but this baseline "
                    "already contains product instances.",
                ),
                development_chat_mode=state.get("development_chat_mode", False),
            )
        room = normalize_room(baseline.room.geometry)
        if isinstance(room, RoomRejection):  # defensive: prepare_turn already validated
            return {
                "result": InvalidInput(code=room.code, message=room.message).model_dump(mode="json")
            }
        max_budget = _max_budget_usd(state)
        if use_specialists:
            return _attempt_specialist_new_design(state, baseline, room, max_budget)
        return _run_with_one_repair(
            root_action="new_design",
            failure_message="The new design could not be validated after one repair.",
            user_message=state["message"],
            development_chat_mode=state.get("development_chat_mode", False),
            attempt=lambda repair: _attempt_new_design(
                state, baseline, room, max_budget, repair=repair
            ),
        )

    def _attempt_specialist_new_design(
        state: State,
        baseline: StudioDesignDocument,
        room: NormalizedRoom,
        max_budget: Decimal | None,
    ) -> dict[str, Any]:
        run_id = _current_turn_id()
        request = NewDesignHandoffRequest(
            run_id=run_id,
            message=state["message"],
            room_summary=room_summary(baseline),
            max_budget_usd=max_budget,
        )
        try:
            _trace_specialist_start(state, "architect", run_id=run_id, attempt=1)
            handoff_runner = NewDesignHandoff(_architect(), _asset_curator(), _catalog())
            plan = handoff_runner.make_plan(request)
        except RuntimeLimitExceeded as exc:
            _trace_specialist_completed(
                state,
                "architect",
                run_id=run_id,
                attempt=1,
                failure_code=_timeout_failure_code(exc),
                retryable=True,
            )
            return _runtime_limit_result(state, exc)
        except ModelConfigError as exc:
            _trace_specialist_completed(
                state, "architect", run_id=run_id, attempt=1, failure_code="model_unavailable"
            )
            return _model_config_failed(exc)
        except SpecialistLimitError:
            _trace_specialist_completed(
                state, "architect", run_id=run_id, attempt=1, failure_code="model_or_tool_limit"
            )
            return _specialist_run_failed("model_or_tool_limit")
        except SpecialistError:
            _trace_specialist_completed(
                state, "architect", run_id=run_id, attempt=1, failure_code="specialist_failed"
            )
            return _specialist_run_failed("specialist_failed")
        except ValueError:
            _trace_specialist_completed(
                state,
                "architect",
                run_id=run_id,
                attempt=1,
                failure_code="specialist_handoff_failed",
            )
            return _specialist_run_failed("specialist_handoff_failed")
        _trace_specialist_completed(state, "architect", run_id=run_id, attempt=1)
        _trace_artifact(state, plan)

        conflict = find_hard_constraint_conflict(plan)
        if conflict is not None:
            response = state.get("decision_response")
            if response is None:
                return _completed(
                    state["message"],
                    DecisionRequired(
                        root_action="new_design",
                        base_revision=state["baseline_revision"],
                        safe_design=baseline,
                        conflicts=[conflict],
                        message="Choose which conflicting Hard Constraint should take priority.",
                    ),
                    development_chat_mode=state.get("development_chat_mode", False),
                )
            if response.get("conflict_id") != conflict.conflict_id:
                return _completed(
                    state["message"],
                    Unsupported(
                        message=(
                            "The Decision Response does not match this Hard Constraint "
                            "conflict."
                        )
                    ),
                    development_chat_mode=state.get("development_chat_mode", False),
                )
            try:
                plan = apply_decision_choice(plan, conflict, response.get("choice_id", ""))
            except ValueError:
                return _completed(
                    state["message"],
                    Unsupported(message="The supplied Decision Response choice is not valid."),
                    development_chat_mode=state.get("development_chat_mode", False),
                )

        return _run_specialist_new_design_repairs(
            state,
            baseline,
            room,
            max_budget,
            request,
            handoff_runner,
            plan,
        )

    def _run_specialist_new_design_repairs(
        state: State,
        baseline: StudioDesignDocument,
        room: NormalizedRoom,
        max_budget: Decimal | None,
        request: NewDesignHandoffRequest,
        handoff_runner: NewDesignHandoff,
        initial_plan: DesignPlan,
    ) -> dict[str, Any]:
        """Run no more than two owner-scoped repairs, retaining unaffected artifacts."""
        plan = initial_plan
        packet: CurationPacket | None = None
        selection: ProductSelection | None = None
        layout: LayoutProposal | None = None
        route: RepairRoute | None = None
        repaired_owners: set[str] = set()
        last_issues: list[ValidationIssue] = []
        last_review: ReviewDecision | None = None

        for directive_attempt in range(3):
            directive = route.directive if route is not None else None
            if directive is not None:
                if directive.owner in repaired_owners or len(repaired_owners) >= 2:
                    return _completed(
                        state["message"],
                        CandidateFailed(
                            root_action="new_design",
                            issues=last_issues,
                            review=last_review,
                            message=(
                                "Targeted repairs were exhausted before the design became valid."
                            ),
                        ),
                        development_chat_mode=state.get("development_chat_mode", False),
                    )
                repaired_owners.add(directive.owner)
                _trace(
                    state,
                    "repair_routed",
                    run_id=request.run_id,
                    specialist=directive.owner,
                    attempt=directive.provenance.attempt,
                    artifact_ids=[directive.artifact_id],
                    details={"owner": directive.owner},
                )
                _trace(
                    state,
                    "artifact_invalidated",
                    run_id=request.run_id,
                    artifact_ids=_invalidated_artifact_ids(
                        directive,
                        plan=plan,
                        packet=packet,
                        selection=selection,
                        layout=layout,
                        review=last_review,
                    ),
                    consumed_artifact_ids=[directive.artifact_id],
                    details={"artifact_types": ",".join(directive.invalidated_artifact_types)},
                )

            active_specialist: str | None = None
            active_attempt: int | None = None
            try:
                if directive is None or directive.owner == "architect":
                    if directive is not None:
                        active_specialist = "architect"
                        active_attempt = directive.provenance.attempt + 1
                        _trace_specialist_start(
                            state,
                            "architect",
                            run_id=request.run_id,
                            attempt=active_attempt,
                        )
                        plan = handoff_runner.make_plan(
                            request.model_copy(update={"repair": directive})
                        )
                        _trace_specialist_completed(
                            state,
                            "architect",
                            run_id=request.run_id,
                            attempt=active_attempt,
                        )
                        active_specialist = None
                        active_attempt = None
                        _trace_artifact(state, plan)
                    active_specialist = "asset_curator"
                    active_attempt = directive_attempt + 1
                    _trace_specialist_start(
                        state, "asset_curator", run_id=request.run_id, attempt=active_attempt
                    )
                    _trace(state, "catalog_started", run_id=request.run_id)
                    handoff = handoff_runner.run_from_plan(request, plan)
                    _trace(state, "catalog_completed", run_id=request.run_id, result="completed")
                    _trace_specialist_completed(
                        state, "asset_curator", run_id=request.run_id, attempt=directive_attempt + 1
                    )
                    active_specialist = None
                    active_attempt = None
                elif directive.owner == "asset_curator":
                    active_specialist = "asset_curator"
                    active_attempt = directive.provenance.attempt
                    _trace_specialist_start(
                        state,
                        "asset_curator",
                        run_id=request.run_id,
                        attempt=active_attempt,
                    )
                    _trace(state, "catalog_started", run_id=request.run_id)
                    handoff = handoff_runner.run_from_plan(request, plan, repair=directive)
                    _trace(state, "catalog_completed", run_id=request.run_id, result="completed")
                    _trace_specialist_completed(
                        state,
                        "asset_curator",
                        run_id=request.run_id,
                        attempt=active_attempt,
                    )
                    active_specialist = None
                    active_attempt = None
                else:
                    if packet is None or selection is None:
                        return _specialist_run_failed("specialist_handoff_failed")
                    _trace(state, "hydration_started", run_id=request.run_id)
                    handoff = handoff_runner.hydrate_selection(
                        plan=plan, packet=packet, selection=selection
                    )
                    _trace(state, "hydration_completed", run_id=request.run_id, result="completed")
                plan, packet, selection = handoff.plan, handoff.packet, handoff.selection
                if directive is not None and directive.owner == "asset_curator":
                    _trace(
                        state,
                        "artifact_retained",
                        run_id=request.run_id,
                        artifact_ids=[plan.artifact_id],
                    )
                elif directive is not None and directive.owner == "spatial_planner":
                    _trace(
                        state,
                        "artifact_retained",
                        run_id=request.run_id,
                        artifact_ids=[plan.artifact_id, packet.artifact_id, selection.artifact_id],
                    )
                if directive is None or directive.owner != "spatial_planner":
                    _trace_artifact(state, packet)
                    _trace_artifact(state, selection)
                _trace(state, "hydration_started", run_id=request.run_id)
                _trace(state, "hydration_completed", run_id=request.run_id, result="completed")
                layout_request = NewLayoutRequest(
                    run_id=request.run_id,
                    plan=plan,
                    selection=selection,
                    products=selected_product_facts(selection, handoff.hydrated_snapshots),
                    room=compact_room(room, baseline),
                    max_budget_usd=max_budget,
                    repair=(
                        directive
                        if directive is not None and directive.owner == "spatial_planner"
                        else None
                    ),
                )
                active_specialist = "spatial_planner"
                active_attempt = directive_attempt + 1
                _trace_specialist_start(
                    state, "spatial_planner", run_id=request.run_id, attempt=active_attempt
                )
                layout = _spatial_planner().place_products(layout_request)
                validate_new_layout_handoff(layout_request, layout)
                _trace_specialist_completed(
                    state, "spatial_planner", run_id=request.run_id, attempt=active_attempt
                )
                active_specialist = None
                active_attempt = None
                _trace_artifact(state, layout)
                proposal = new_design_proposal_from_layout(plan, selection, layout)
            except RuntimeLimitExceeded as exc:
                if active_specialist is not None and active_attempt is not None:
                    _trace_specialist_completed(
                        state,
                        active_specialist,
                        run_id=request.run_id,
                        attempt=active_attempt,
                        failure_code=_timeout_failure_code(exc),
                        retryable=True,
                    )
                return _runtime_limit_result(state, exc)
            except ModelConfigError as exc:
                return _model_config_failed(exc)
            except CatalogTransportError:
                _trace(
                    state,
                    "catalog_completed",
                    run_id=request.run_id,
                    result="failed",
                    failure_code="catalog_unavailable",
                    retryable=True,
                )
                return {
                    "result": RunFailed(
                        code="catalog_unavailable",
                        message="The product catalog could not be reached.",
                    ).model_dump(mode="json")
                }
            except HandoffError as exc:
                if (
                    not exc.issues
                    or exc.plan is None
                    or exc.packet is None
                    or exc.selection is None
                ):
                    return _specialist_run_failed("specialist_handoff_failed")
                plan, packet, selection = exc.plan, exc.packet, exc.selection
                last_issues = exc.issues
                route = route_validation_issues(
                    run_id=request.run_id,
                    issues=exc.issues,
                    attempt=directive_attempt + 1,
                )
                if route is None:
                    return _completed(
                        state["message"],
                        CandidateFailed(
                            root_action="new_design",
                            issues=last_issues,
                            message=(
                                "The selected Products could not be repaired from catalog "
                                "evidence."
                            ),
                        ),
                        development_chat_mode=state.get("development_chat_mode", False),
                    )
                continue
            except SpecialistLimitError:
                return _specialist_run_failed("model_or_tool_limit")
            except SpecialistError:
                return _specialist_run_failed("specialist_failed")
            except ValueError:
                return _specialist_run_failed("specialist_handoff_failed")
            evaluated = _evaluate_new_design(
                state,
                baseline,
                room,
                proposal,
                max_budget,
                design_plan=plan,
                product_selection=selection,
                layout=layout,
            )
            if isinstance(evaluated, dict):
                return evaluated
            last_issues = evaluated.issues
            last_review = evaluated.review
            route = (
                route_review_decision(
                    run_id=request.run_id, review=evaluated.review, attempt=directive_attempt + 1
                )
                if evaluated.review is not None and evaluated.review.outcome == "repair_required"
                else route_validation_issues(
                    run_id=request.run_id, issues=evaluated.issues, attempt=directive_attempt + 1
                )
            )
            if route is None:
                return _completed(
                    state["message"],
                    CandidateFailed(
                        root_action="new_design",
                        issues=last_issues,
                        review=last_review,
                        message="The new design could not be repaired from the available evidence.",
                    ),
                    development_chat_mode=state.get("development_chat_mode", False),
                )
        return _completed(
            state["message"],
            CandidateFailed(
                root_action="new_design",
                issues=last_issues,
                review=last_review,
                message="Targeted repairs were exhausted before the design became valid.",
            ),
            development_chat_mode=state.get("development_chat_mode", False),
        )

    def _attempt_new_design(
        state: State,
        baseline: StudioDesignDocument,
        room: NormalizedRoom,
        max_budget: Decimal | None,
        *,
        repair: NewDesignRepairContext | None,
    ) -> dict[str, Any] | Repairable:
        request = NewDesignRequest(
            message=state["message"],
            room_summary=room_summary(baseline),
            max_budget_usd=str(max_budget) if max_budget is not None else None,
            recent_messages=_recent_message_texts(state.get("messages")),
            repair=repair,
        )
        try:
            proposal = _designer().propose_new_design(request)
        except RuntimeLimitExceeded as exc:
            return _runtime_limit_result(state, exc)
        except ModelConfigError as exc:
            return _model_config_failed(exc)
        except DesignerError as exc:
            return _designer_run_failed(
                exc, "The designer could not produce a new design proposal."
            )

        return _evaluate_new_design(state, baseline, room, proposal, max_budget)

    def _evaluate_new_design(
        state: State,
        baseline: StudioDesignDocument,
        room: NormalizedRoom,
        proposal: NewDesignProposal,
        max_budget: Decimal | None,
        *,
        design_plan: Any | None = None,
        product_selection: Any | None = None,
        layout: LayoutProposal | None = None,
    ) -> dict[str, Any] | Repairable:
        """Evaluate one new-Design Candidate.

        A catalog transport failure is ``run_failed`` (infrastructure); an unsupported
        operation, replay mismatch, or any unexpected exception is also ``run_failed``.
        None of these consume the one Designer repair.
        """
        try:
            return _evaluate_new_design_core(
                state,
                baseline,
                room,
                proposal,
                max_budget,
                design_plan=design_plan,
                product_selection=product_selection,
                layout=layout,
            )
        except RuntimeLimitExceeded as exc:
            return _runtime_limit_result(state, exc)
        except CatalogTransportError:
            return {
                "result": RunFailed(
                    code="catalog_unavailable",
                    message="The product catalog could not be reached.",
                ).model_dump(mode="json")
            }
        except UnsupportedOperationError:
            return {"result": _unsupported_operation_result()}
        except Exception:  # unexpected hydration/candidate/diff/replay failure
            return {"result": _candidate_evaluation_failed()}

    def _evaluate_new_design_core(
        state: State,
        baseline: StudioDesignDocument,
        room: NormalizedRoom,
        proposal: NewDesignProposal,
        max_budget: Decimal | None,
        *,
        design_plan: Any | None = None,
        product_selection: Any | None = None,
        layout: LayoutProposal | None = None,
    ) -> dict[str, Any] | Repairable:
        rejected_candidate: StudioDesignDocument | None = None

        def make_repair(rendered: list[str]) -> NewDesignRepairContext:
            return NewDesignRepairContext(
                prior_selections=proposal.selections,
                rejected_instances=(
                    [
                        RejectedInstance(
                            entity_id=entity_id,
                            product_id=entity.asset_id,
                            product_name=entity.asset_snapshot.name,
                            width=entity.asset_snapshot.width,
                            depth=entity.asset_snapshot.depth,
                            position=entity.transform.position,
                        )
                        for entity_id, entity in rejected_candidate.entities.items()
                    ]
                    if rejected_candidate is not None
                    else []
                ),
                issues=rendered,
            )

        product_ids = [selection.product_id for selection in proposal.selections]
        _trace(state, "hydration_started", details={"product_count": len(product_ids)})
        hydration = hydrate_selected(_catalog(), product_ids)
        _trace(
            state,
            "hydration_completed",
            result="failed" if hydration.issues else "completed",
            details={"issue_count": len(hydration.issues)},
        )
        if hydration.issues:
            # Invented / ineligible identities are repairable proposal issues.
            return Repairable(issues=hydration.issues, build_repair=make_repair)

        candidate = build_new_design_candidate(
            baseline, proposal, hydration.snapshots, brief=state["message"]
        )
        rejected_candidate = candidate
        fulfillment_issues = _explicit_product_issues(state["message"], candidate)
        if fulfillment_issues:
            return Repairable(issues=fulfillment_issues, build_repair=make_repair)
        report = validate_new_design(baseline, candidate, proposal, room, max_budget)
        _trace(
            state,
            "validation_completed",
            result=report.status,
            details={"issue_count": len(report.issues)},
        )
        if report.status == "fail":
            return Repairable(issues=report.issues, build_repair=make_repair)

        _trace(state, "diff_started")
        operations = diff_new_design_operations(baseline, candidate)
        _trace(
            state,
            "diff_completed",
            result="completed",
            details={"operation_count": len(operations)},
        )
        if not operations:  # defensive: a validated, non-empty selection always adds
            return _completed(
                state["message"],
                NoChange(
                    root_action="new_design",
                    message="The requested design matches the current empty room.",
                ),
                development_chat_mode=state.get("development_chat_mode", False),
            )
        if len(operations) > MAX_BATCH_OPERATIONS:
            return Repairable(
                issues=[_size_issue(len(operations), "design")], build_repair=make_repair
            )

        replayed = apply_operations(baseline, operations, snapshots=hydration.snapshots)
        if baseline_digest(replayed) != baseline_digest(candidate):
            _trace(state, "replay_completed", result="failed", failure_code="replay_mismatch")
            return {"result": _replay_mismatch()}
        _trace(state, "replay_completed", result="completed")

        batch = ProposedOperationBatch(
            id=uuid.uuid4().hex,
            base_revision=state["baseline_revision"],
            operations=operations,
        )
        review = _review_not_applicable()
        if (
            review_enabled
            and isinstance(design_plan, DesignPlan)
            and isinstance(product_selection, ProductSelection)
            and layout is not None
        ):
            review_run_id = design_plan.provenance.run_id
            reviewer: DesignReviewer | None = None
            try:
                _trace(state, "review_started", run_id=review_run_id)
                _trace_specialist_start(
                    state, "design_reviewer", run_id=review_run_id, attempt=1
                )
                request = review_request(
                    run_id=review_run_id,
                    plan=design_plan,
                    selection=product_selection,
                    layout=layout,
                    candidate=candidate,
                )
                reviewer = _design_reviewer()
                review = reviewer.review(request)
                validate_review_decision(request, review)
                _trace_specialist_completed(
                    state, "design_reviewer", run_id=review_run_id, attempt=1
                )
                _trace_artifact(state, review)
                _trace(
                    state,
                    "review_completed",
                    run_id=review_run_id,
                    result=review.outcome,
                )
            except ModelConfigError as exc:
                _trace_designer_skills(
                    state, reviewer, specialist="design_reviewer", run_id=review_run_id, attempt=1
                )
                _trace_specialist_completed(
                    state,
                    "design_reviewer",
                    run_id=review_run_id,
                    attempt=1,
                    failure_code="model_unavailable",
                )
                _trace(
                    state,
                    "review_completed",
                    run_id=review_run_id,
                    result="failed",
                    failure_code="model_unavailable",
                    retryable=True,
                )
                return _model_config_failed(exc)
            except RuntimeLimitExceeded as exc:
                _trace_designer_skills(
                    state, reviewer, specialist="design_reviewer", run_id=review_run_id, attempt=1
                )
                _trace_specialist_completed(
                    state,
                    "design_reviewer",
                    run_id=review_run_id,
                    attempt=1,
                    failure_code=_timeout_failure_code(exc),
                    retryable=True,
                )
                _trace(
                    state,
                    "review_completed",
                    run_id=review_run_id,
                    result="failed",
                    failure_code=_timeout_failure_code(exc),
                    retryable=True,
                )
                return _runtime_limit_result(state, exc)
            except SpecialistLimitError:
                _trace_designer_skills(
                    state, reviewer, specialist="design_reviewer", run_id=review_run_id, attempt=1
                )
                _trace_specialist_completed(
                    state,
                    "design_reviewer",
                    run_id=review_run_id,
                    attempt=1,
                    failure_code="model_or_tool_limit",
                )
                _trace(
                    state,
                    "review_completed",
                    run_id=review_run_id,
                    result="failed",
                    failure_code="model_or_tool_limit",
                    retryable=False,
                )
                return _specialist_run_failed("model_or_tool_limit")
            except Exception:
                _trace_designer_skills(
                    state, reviewer, specialist="design_reviewer", run_id=review_run_id, attempt=1
                )
                _trace_specialist_completed(
                    state,
                    "design_reviewer",
                    run_id=review_run_id,
                    attempt=1,
                    failure_code="design_reviewer_failed",
                )
                _trace(
                    state,
                    "review_completed",
                    run_id=review_run_id,
                    result="failed",
                    failure_code="design_reviewer_failed",
                    retryable=False,
                )
                return _specialist_run_failed("design_reviewer_failed")
            if review.outcome == "repair_required":
                return Repairable(
                    issues=[],
                    review=review,
                    build_repair=lambda _rendered: None,
                )
        result = ValidatedCandidate(
            root_action="new_design",
            base_revision=state["baseline_revision"],
            design=candidate,
            batch=batch,
            replay_verified=True,
            design_plan=design_plan,
            product_selection=product_selection,
            report=report,
            review=review,
            summary=CandidateSummary(
                text=f"Created a design with {len(candidate.entities)} product instance(s)."
            ),
            known_cost=known_cost(candidate),
            preview=_preview(candidate),
            message="Here is a new design for your room.",
        )
        _trace(
            state,
            "preview_completed",
            result=result.preview.status if result.preview is not None else "not_applicable",
        )
        return _complete_validated_candidate(state, result, candidate)

    # --- shared terminal results --------------------------------------------------

    def _unsupported_operation_result() -> dict[str, Any]:
        return RunFailed(
            code="unsupported_operation",
            message="The diff produced an operation the first slice cannot apply.",
        ).model_dump(mode="json")

    def _replay_mismatch() -> dict[str, Any]:
        return RunFailed(
            code="replay_mismatch",
            message="Replaying the operations did not reproduce the candidate.",
        ).model_dump(mode="json")

    def _candidate_evaluation_failed() -> dict[str, Any]:
        return RunFailed(
            code="candidate_evaluation_failed",
            message="An unexpected error occurred while evaluating the candidate.",
        ).model_dump(mode="json")

    def _size_issue(count: int, kind: str) -> ValidationIssue:
        return ValidationIssue(
            rule="candidate_size",
            evidence=f"{count} operations exceed the batch limit of {MAX_BATCH_OPERATIONS}",
            explanation=f"The {kind} needs more operations than one batch permits.",
        )

    def unsupported(state: State) -> dict[str, Any]:
        if timed_out := _enter_turn_node(state):
            return timed_out
        return _completed(
            state["message"],
            Unsupported(
                message="This request is outside the first slice or too unclear to act on safely.",
            ),
            development_chat_mode=state.get("development_chat_mode", False),
        )

    def present_terminal_result(state: State) -> dict[str, Any]:
        """Ensure every development-chat terminal result is visible to the chat UI.

        Successful conversational branches already append their assistant message via
        ``_completed``. Infrastructure and model failures intentionally do not append
        production conversation history, but the generic development UI only renders
        the ``messages`` channel. Present those failures there without changing the
        production caller contract.
        """
        turn_id = _current_turn_id()
        timed_out = _enter_turn_node(state)
        result = timed_out["result"] if timed_out is not None else state.get("result")
        if not isinstance(result, dict) or not isinstance(result.get("message"), str):
            finish_turn_budget(turn_id)
            finish_trace_turn(_turn_key())
            return {"decision_response": None}
        # A Decision Response belongs to exactly one invocation. LangGraph
        # checkpointers retain State for a thread, so clear it at every terminal
        # boundary rather than letting a later turn silently reuse an old choice.
        completed: dict[str, Any] = {"decision_response": None}
        # A terminal error may happen after the caller baseline parsed but before a
        # Candidate exists. Preserve that safe, caller-owned document for the FE;
        # malformed input has no parsed document and therefore intentionally gets no
        # safe Design. The success branch already carries its replay-verified Design.
        if result.get("result") != "validated_candidate" and result.get("safe_design") is None:
            try:
                safe_design = StudioDesignDocument.model_validate(state.get("baseline"))
            except ValidationError:
                pass
            else:
                completed["result"] = {
                    **result,
                    "safe_design": safe_design.model_dump(mode="json"),
                }
                result = completed["result"]

        canonical_result, serialized_result = canonical_terminal_result(result)
        completed["result"] = canonical_result
        _trace(
            state,
            "terminal_result",
            result=canonical_result["result"],
            failure_code=canonical_result.get("code"),
            retryable=(
                True
                if canonical_result.get("result") == "run_failed"
                and canonical_result.get("code")
                in {"catalog_timeout", "catalog_unavailable", "model_unavailable"}
                else False
                if canonical_result.get("result") == "run_failed"
                else None
            ),
        )

        if not state.get("development_chat_mode", False):
            finish_turn_budget(turn_id)
            finish_trace_turn(_turn_key())
            return completed
        messages = state.get("messages") or []
        last_message = messages[-1] if messages else None
        completed["messages"] = [
            {
                "id": (
                    last_message["id"]
                    if isinstance(last_message, dict)
                    and last_message.get("type") == "ai"
                    and isinstance(last_message.get("id"), str)
                    else uuid.uuid4().hex
                ),
                "type": "ai",
                "content": serialized_result,
            }
        ]
        finish_turn_budget(turn_id)
        finish_trace_turn(_turn_key())
        return completed

    def after_prepare(state: State) -> str:
        return "end" if state.get("result") else "classify"

    def route_action(state: State) -> str:
        # A classifier failure sets a terminal result and no root_action; go to END.
        if state.get("result"):
            return "end"
        return state["root_action"]

    builder: StateGraph[State, Any, Any, Any] = StateGraph(State)
    builder.add_node("prepare_turn", prepare_turn)
    builder.add_node("classify", classify)
    builder.add_node("answer_question", answer_question)
    builder.add_node("move_products", move_products)
    builder.add_node("design_turn", design_turn)
    builder.add_node("unsupported", unsupported)
    builder.add_node("present_terminal_result", present_terminal_result)

    builder.add_edge(START, "prepare_turn")
    builder.add_conditional_edges(
        "prepare_turn",
        after_prepare,
        {"end": "present_terminal_result", "classify": "classify"},
    )
    builder.add_conditional_edges(
        "classify",
        route_action,
        {
            "end": "present_terminal_result",
            "new_design": "design_turn",
            "move_product_instances": "move_products",
            "design_question": "answer_question",
            "unsupported_or_unclear": "unsupported",
        },
    )
    builder.add_edge("answer_question", "present_terminal_result")
    builder.add_edge("move_products", "present_terminal_result")
    builder.add_edge("design_turn", "present_terminal_result")
    builder.add_edge("unsupported", "present_terminal_result")
    builder.add_edge("present_terminal_result", END)
    return builder


graph = build_design_conversation().compile()

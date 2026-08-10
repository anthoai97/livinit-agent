"""The Design Conversation Module graph, registered in ``langgraph.json``.

Flow (the new_design handler arrives in ticket 06):

    START -> prepare_turn -> (invalid baseline) -----------------> END
                          \\-> classify -> new_design ------------> not_implemented -> END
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
``InMemorySaver`` and may inject a scripted model and Designer.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from livinit_agent.classify import classify_request
from livinit_agent.context import room_summary
from livinit_agent.contracts.io import (
    Answer,
    CallerInput,
    CandidateFailed,
    CandidateSummary,
    InvalidInput,
    NoChange,
    ProposedOperationBatch,
    RunFailed,
    Unsupported,
    ValidatedCandidate,
    ValidationIssue,
)
from livinit_agent.contracts.studio import StudioDesignDocument
from livinit_agent.designer import (
    AnswerRequest,
    Designer,
    DesignerError,
    DesignerLimitError,
    InstanceContext,
    InstanceFact,
    MoveProposal,
    MoveRequest,
    MoveTarget,
    RepairContext,
    build_designer,
)
from livinit_agent.domain.baseline import check_baseline_products
from livinit_agent.domain.candidate import build_move_candidate
from livinit_agent.domain.diff import (
    UnsupportedOperationError,
    apply_operations,
    diff_move_operations,
)
from livinit_agent.domain.digest import baseline_digest
from livinit_agent.domain.room import NormalizedRoom, RoomRejection, normalize_room
from livinit_agent.domain.validation import known_cost, validate_move
from livinit_agent.model import ModelError, StructuredModel, build_model

# Bound on the earlier user-visible messages projected into model-visible context.
MAX_HISTORY_MESSAGES = 10
# Bound on Product Instances detailed in model-visible question context. The true
# total is always in the Room summary, so a capped detail list stays faithful.
MAX_CONTEXT_INSTANCES = 50
# One Proposed Operation Batch permits 1-50 operations.
MAX_BATCH_OPERATIONS = 50


@dataclass
class Repairable:
    """A single attempt failed on repairable grounds (a factual or size issue).

    Only these grounds consume the one Designer repair; unsupported operation types,
    replay mismatches, and infrastructure failures return a terminal dict instead.
    """

    prior_targets: list[MoveTarget]
    issues: list[ValidationIssue] = field(default_factory=list)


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


def _render_issue(issue: ValidationIssue) -> str:
    """A complete, model-visible rendering of one deterministic issue for repair."""
    parts = [f"{issue.rule}: {issue.explanation}"]
    if issue.identities:
        parts.append(f"(affects {', '.join(issue.identities)})")
    if issue.evidence:
        parts.append(f"[evidence: {issue.evidence}]")
    return " ".join(parts)


def _append_messages(existing: list[str] | None, new: list[str]) -> list[str]:
    return (existing or []) + list(new)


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


class State(TypedDict, total=False):
    # Caller-supplied turn (baseline stays raw so a malformed document surfaces as a
    # typed invalid_input rather than a framework validation error).
    message: str
    baseline: dict[str, Any]
    baseline_revision: int
    max_budget_usd: Any
    # Application-owned thread State: user-visible messages (revision/digest markers
    # arrive in ticket 08). Deterministic reducer only; no model writes here.
    messages: Annotated[list[str], _append_messages]
    # Invocation-local routing + output.
    root_action: str
    result: dict[str, Any]


def build_design_conversation(
    model: StructuredModel | None = None,
    designer: Designer | None = None,
) -> StateGraph[State, Any, Any, Any]:
    """Build the Module's graph. Compile without a checkpointer for Agent Server."""
    resolved_model = model
    resolved_designer = designer

    def _model() -> StructuredModel:
        nonlocal resolved_model
        if resolved_model is None:
            resolved_model = build_model()
        return resolved_model

    def _designer() -> Designer:
        nonlocal resolved_designer
        if resolved_designer is None:
            resolved_designer = build_designer()
        return resolved_designer

    def prepare_turn(state: State) -> dict[str, Any]:
        try:
            turn = CallerInput.model_validate(
                {
                    "message": state.get("message"),
                    "baseline": state.get("baseline"),
                    "baseline_revision": state.get("baseline_revision"),
                    "max_budget_usd": state.get("max_budget_usd"),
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
                "result": InvalidInput(
                    code=rejection.code, message=rejection.message
                ).model_dump(mode="json")
            }
        return {}

    def classify(state: State) -> dict[str, Any]:
        document = StudioDesignDocument.model_validate(state["baseline"])
        try:
            action = classify_request(_model(), state["message"], room_summary(document))
        except ModelError:
            return {
                "result": RunFailed(
                    code="classifier_failed",
                    message="The request could not be classified.",
                ).model_dump(mode="json")
            }
        return {"root_action": action}

    def answer_question(state: State) -> dict[str, Any]:
        document = StudioDesignDocument.model_validate(state["baseline"])
        earlier = state.get("messages", [])
        request = AnswerRequest(
            message=state["message"],
            room_summary=room_summary(document),
            instances=_instance_context(document),
            recent_messages=earlier[-MAX_HISTORY_MESSAGES:],
        )
        try:
            answer = _designer().answer(request)
        except DesignerError as exc:
            return _designer_run_failed(exc, "The designer could not produce an answer.")
        return {
            "result": Answer(message=answer.answer, evidence=answer.evidence).model_dump(
                mode="json"
            ),
            "messages": [state["message"], answer.answer],
        }

    def move_products(state: State) -> dict[str, Any]:
        baseline = StudioDesignDocument.model_validate(state["baseline"])
        room = normalize_room(baseline.room.geometry)
        if isinstance(room, RoomRejection):  # defensive: prepare_turn already validated
            return {
                "result": InvalidInput(code=room.code, message=room.message).model_dump(mode="json")
            }

        first = _attempt_move(state, baseline, room, repair=None)
        if isinstance(first, dict):
            return first  # validated / no_change / run_failed — no repair consumed

        # One repair: return the prior proposal and every deterministic issue.
        repair = RepairContext(
            prior_targets=first.prior_targets,
            issues=[_render_issue(issue) for issue in first.issues],
        )
        second = _attempt_move(state, baseline, room, repair=repair)
        if isinstance(second, dict):
            return second
        return {
            "result": CandidateFailed(
                root_action="move_product_instances",
                issues=second.issues,
                message="The move could not be validated after one repair.",
            ).model_dump(mode="json")
        }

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
            recent_messages=state.get("messages", [])[-MAX_HISTORY_MESSAGES:],
            repair=repair,
        )
        try:
            proposal = _designer().propose_move(request)
        except DesignerError as exc:
            return _designer_run_failed(exc, "The designer could not produce a move proposal.")

        return _evaluate_candidate(state, baseline, room, proposal)

    def _evaluate_candidate(
        state: State,
        baseline: StudioDesignDocument,
        room: NormalizedRoom,
        proposal: MoveProposal,
    ) -> dict[str, Any] | Repairable:
        """Evaluate one Candidate, containing every unexpected failure as run_failed.

        Factual failures return a ``Repairable`` (consuming the one repair). An
        unsupported operation type, replay mismatch, or any *unexpected* construction,
        diff, or replay exception returns a terminal dict and never consumes repair.
        """
        try:
            return _evaluate_candidate_core(state, baseline, room, proposal)
        except UnsupportedOperationError:
            return {"result": _unsupported_operation_result()}
        except Exception:  # unexpected candidate/diff/replay failure — not repairable
            return {
                "result": RunFailed(
                    code="candidate_evaluation_failed",
                    message="An unexpected error occurred while evaluating the candidate.",
                ).model_dump(mode="json")
            }

    def _evaluate_candidate_core(
        state: State,
        baseline: StudioDesignDocument,
        room: NormalizedRoom,
        proposal: MoveProposal,
    ) -> dict[str, Any] | Repairable:
        candidate = build_move_candidate(baseline, proposal)
        report = validate_move(baseline, candidate, proposal, room)
        if report.status == "fail":
            return Repairable(prior_targets=proposal.targets, issues=report.issues)

        operations = diff_move_operations(baseline, candidate)

        if not operations:
            return {
                "result": NoChange(
                    root_action="move_product_instances",
                    message="The requested move is already satisfied by the baseline.",
                ).model_dump(mode="json")
            }

        if len(operations) > MAX_BATCH_OPERATIONS:
            # A Candidate Size Issue is repairable, not a Validation Issue.
            size_issue = ValidationIssue(
                rule="candidate_size",
                evidence=f"{len(operations)} operations exceed the batch limit of "
                f"{MAX_BATCH_OPERATIONS}",
                explanation="The move needs more operations than one batch permits.",
            )
            return Repairable(prior_targets=proposal.targets, issues=[size_issue])

        replayed = apply_operations(baseline, operations)

        if baseline_digest(replayed) != baseline_digest(candidate):
            return {
                "result": RunFailed(
                    code="replay_mismatch",
                    message="Replaying the operations did not reproduce the candidate.",
                ).model_dump(mode="json")
            }

        batch = ProposedOperationBatch(
            id=uuid.uuid4().hex,
            base_revision=state["baseline_revision"],
            operations=operations,
        )
        result = ValidatedCandidate(
            root_action="move_product_instances",
            base_revision=state["baseline_revision"],
            batch=batch,
            report=report,
            summary=CandidateSummary(text=f"Moved {len(operations)} product instance(s)."),
            known_cost=known_cost(candidate),
            message="Here is the updated layout.",
        )
        return {
            "result": result.model_dump(mode="json"),
            "messages": [state["message"], result.message],
        }

    def _unsupported_operation_result() -> dict[str, Any]:
        return RunFailed(
            code="unsupported_operation",
            message="The diff produced an operation the first slice cannot apply.",
        ).model_dump(mode="json")

    def unsupported(state: State) -> dict[str, Any]:
        return {
            "result": Unsupported(
                message="This request is outside the first slice or too unclear to act on safely.",
            ).model_dump(mode="json")
        }

    def not_implemented(state: State) -> dict[str, Any]:
        action = state.get("root_action", "unknown")
        return {
            "result": RunFailed(
                code="not_implemented",
                message=f"The '{action}' action is recognized but its handler is not "
                "implemented yet.",
            ).model_dump(mode="json")
        }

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
    builder.add_node("unsupported", unsupported)
    builder.add_node("not_implemented", not_implemented)

    builder.add_edge(START, "prepare_turn")
    builder.add_conditional_edges(
        "prepare_turn", after_prepare, {"end": END, "classify": "classify"}
    )
    builder.add_conditional_edges(
        "classify",
        route_action,
        {
            "end": END,
            "new_design": "not_implemented",
            "move_product_instances": "move_products",
            "design_question": "answer_question",
            "unsupported_or_unclear": "unsupported",
        },
    )
    builder.add_edge("answer_question", END)
    builder.add_edge("move_products", END)
    builder.add_edge("unsupported", END)
    builder.add_edge("not_implemented", END)
    return builder


graph = build_design_conversation().compile()

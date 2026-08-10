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

import uuid
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from livinit_agent.catalog import CatalogTransportError, ProductCatalog, build_catalog
from livinit_agent.classify import classify_request
from livinit_agent.context import room_summary
from livinit_agent.contracts.io import (
    Answer,
    CallerInput,
    CandidateFailed,
    CandidateSummary,
    InvalidInput,
    NoChange,
    PreviewResult,
    ProposedOperationBatch,
    RootAction,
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
    NewDesignProposal,
    NewDesignRepairContext,
    NewDesignRequest,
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
    ``build_repair`` turns the rendered issues into the action-specific repair context
    the next Designer invocation receives (it has already captured the prior proposal).
    """

    issues: list[ValidationIssue]
    build_repair: Callable[[list[str]], Any]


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


def _render_issue(issue: ValidationIssue) -> str:
    """A complete, model-visible rendering of one deterministic issue for repair."""
    parts = [f"{issue.rule}: {issue.explanation}"]
    if issue.identities:
        parts.append(f"(affects {', '.join(issue.identities)})")
    if issue.evidence:
        parts.append(f"[evidence: {issue.evidence}]")
    return " ".join(parts)


def _run_with_one_repair(
    *,
    root_action: RootAction,
    failure_message: str,
    user_message: str,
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
    failed = CandidateFailed(
        root_action=root_action, issues=second.issues, message=failure_message
    )
    return {"result": failed.model_dump(mode="json"), "messages": [user_message, failed.message]}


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
    # Application-owned thread State, checkpointed for user-visible continuity: the
    # user-visible messages and the last observed baseline revision + canonical digest.
    # Deterministic reducers/writes only; no model writes here, and no duplicate
    # Design, Candidate, report, batch, or result is ever checkpointed.
    messages: Annotated[list[str], _append_messages]
    last_baseline_revision: int
    last_baseline_digest: str
    # Invocation-local routing + output (overwritten each turn; cleared by prepare_turn).
    root_action: str
    result: dict[str, Any]


def build_design_conversation(
    model: StructuredModel | None = None,
    designer: Designer | None = None,
    catalog: ProductCatalog | None = None,
) -> StateGraph[State, Any, Any, Any]:
    """Build the Module's graph. Compile without a checkpointer for Agent Server."""
    resolved_model = model
    resolved_designer = designer
    resolved_catalog = catalog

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
            "result": {},
            "last_baseline_revision": current_revision,
            "last_baseline_digest": current_digest,
        }

    def classify(state: State) -> dict[str, Any]:
        document = StudioDesignDocument.model_validate(state["baseline"])
        try:
            action = classify_request(_model(), state["message"], room_summary(document))
        except ModelConfigError as exc:
            return _model_config_failed(exc)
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
        except ModelConfigError as exc:
            return _model_config_failed(exc)
        except DesignerError as exc:
            return _designer_run_failed(exc, "The designer could not produce an answer.")
        return {
            "result": Answer(message=answer.answer, evidence=answer.evidence).model_dump(
                mode="json"
            ),
            "messages": [state["message"], answer.answer],
        }

    # --- move_product_instances ---------------------------------------------------

    def move_products(state: State) -> dict[str, Any]:
        baseline = StudioDesignDocument.model_validate(state["baseline"])
        room = normalize_room(baseline.room.geometry)
        if isinstance(room, RoomRejection):  # defensive: prepare_turn already validated
            return {
                "result": InvalidInput(code=room.code, message=room.message).model_dump(mode="json")
            }
        return _run_with_one_repair(
            root_action="move_product_instances",
            failure_message="The move could not be validated after one repair.",
            user_message=state["message"],
            attempt=lambda repair: _attempt_move(state, baseline, room, repair=repair),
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
            recent_messages=state.get("messages", [])[-MAX_HISTORY_MESSAGES:],
            repair=repair,
        )
        try:
            proposal = _designer().propose_move(request)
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
        if report.status == "fail":
            return Repairable(issues=report.issues, build_repair=make_repair)

        operations = diff_move_operations(baseline, candidate)
        if not operations:
            no_change = NoChange(
                root_action="move_product_instances",
                message="The requested move is already satisfied by the baseline.",
            )
            return {
                "result": no_change.model_dump(mode="json"),
                "messages": [state["message"], no_change.message],
            }
        if len(operations) > MAX_BATCH_OPERATIONS:
            return Repairable(
                issues=[_size_issue(len(operations), "move")], build_repair=make_repair
            )

        replayed = apply_operations(baseline, operations)
        if baseline_digest(replayed) != baseline_digest(candidate):
            return {"result": _replay_mismatch()}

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
            preview=_preview(candidate),
            message="Here is the updated layout.",
        )
        return {
            "result": result.model_dump(mode="json"),
            "messages": [state["message"], result.message],
        }

    # --- new_design ---------------------------------------------------------------

    def design_turn(state: State) -> dict[str, Any]:
        baseline = StudioDesignDocument.model_validate(state["baseline"])
        if baseline.entities:
            # new_design requires an empty room; a furnished baseline is out of slice.
            unsupported_result = Unsupported(
                message="A new design requires an empty room, but this baseline already "
                "contains product instances.",
            )
            return {
                "result": unsupported_result.model_dump(mode="json"),
                "messages": [state["message"], unsupported_result.message],
            }
        room = normalize_room(baseline.room.geometry)
        if isinstance(room, RoomRejection):  # defensive: prepare_turn already validated
            return {
                "result": InvalidInput(code=room.code, message=room.message).model_dump(mode="json")
            }
        max_budget = _max_budget_usd(state)
        return _run_with_one_repair(
            root_action="new_design",
            failure_message="The new design could not be validated after one repair.",
            user_message=state["message"],
            attempt=lambda repair: _attempt_new_design(
                state, baseline, room, max_budget, repair=repair
            ),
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
            recent_messages=state.get("messages", [])[-MAX_HISTORY_MESSAGES:],
            repair=repair,
        )
        try:
            proposal = _designer().propose_new_design(request)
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
    ) -> dict[str, Any] | Repairable:
        """Evaluate one new-Design Candidate.

        A catalog transport failure is ``run_failed`` (infrastructure); an unsupported
        operation, replay mismatch, or any unexpected exception is also ``run_failed``.
        None of these consume the one Designer repair.
        """
        try:
            return _evaluate_new_design_core(state, baseline, room, proposal, max_budget)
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
    ) -> dict[str, Any] | Repairable:
        def make_repair(rendered: list[str]) -> NewDesignRepairContext:
            return NewDesignRepairContext(
                prior_selections=proposal.selections, issues=rendered
            )

        product_ids = [selection.product_id for selection in proposal.selections]
        hydration = hydrate_selected(_catalog(), product_ids)
        if hydration.issues:
            # Invented / ineligible identities are repairable proposal issues.
            return Repairable(issues=hydration.issues, build_repair=make_repair)

        candidate = build_new_design_candidate(
            baseline, proposal, hydration.snapshots, brief=state["message"]
        )
        report = validate_new_design(baseline, candidate, proposal, room, max_budget)
        if report.status == "fail":
            return Repairable(issues=report.issues, build_repair=make_repair)

        operations = diff_new_design_operations(baseline, candidate)
        if not operations:  # defensive: a validated, non-empty selection always adds
            no_change = NoChange(
                root_action="new_design",
                message="The requested design matches the current empty room.",
            )
            return {
                "result": no_change.model_dump(mode="json"),
                "messages": [state["message"], no_change.message],
            }
        if len(operations) > MAX_BATCH_OPERATIONS:
            return Repairable(
                issues=[_size_issue(len(operations), "design")], build_repair=make_repair
            )

        replayed = apply_operations(baseline, operations, snapshots=hydration.snapshots)
        if baseline_digest(replayed) != baseline_digest(candidate):
            return {"result": _replay_mismatch()}

        batch = ProposedOperationBatch(
            id=uuid.uuid4().hex,
            base_revision=state["baseline_revision"],
            operations=operations,
        )
        result = ValidatedCandidate(
            root_action="new_design",
            base_revision=state["baseline_revision"],
            batch=batch,
            report=report,
            summary=CandidateSummary(
                text=f"Created a design with {len(candidate.entities)} product instance(s)."
            ),
            known_cost=known_cost(candidate),
            preview=_preview(candidate),
            message="Here is a new design for your room.",
        )
        return {
            "result": result.model_dump(mode="json"),
            "messages": [state["message"], result.message],
        }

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
        result = Unsupported(
            message="This request is outside the first slice or too unclear to act on safely.",
        )
        return {
            "result": result.model_dump(mode="json"),
            "messages": [state["message"], result.message],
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
    builder.add_node("design_turn", design_turn)
    builder.add_node("unsupported", unsupported)

    builder.add_edge(START, "prepare_turn")
    builder.add_conditional_edges(
        "prepare_turn", after_prepare, {"end": END, "classify": "classify"}
    )
    builder.add_conditional_edges(
        "classify",
        route_action,
        {
            "end": END,
            "new_design": "design_turn",
            "move_product_instances": "move_products",
            "design_question": "answer_question",
            "unsupported_or_unclear": "unsupported",
        },
    )
    builder.add_edge("answer_question", END)
    builder.add_edge("move_products", END)
    builder.add_edge("design_turn", END)
    builder.add_edge("unsupported", END)
    return builder


graph = build_design_conversation().compile()

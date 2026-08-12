"""Caller input and the single terminal-result union the Module returns.

The caller supplies the authoritative baseline on every turn (``thread_id`` arrives
through Agent Server thread configuration, not here). The Module returns exactly one
terminal result. Only ``invalid_input`` (and, provisionally, ``unsupported``) is
produced in the first ticket; later tickets fill the mutating branches.
"""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from livinit_agent.contracts.design import DesignPlan, ProductSelection, ReviewDecision
from livinit_agent.contracts.operations import StudioOperation
from livinit_agent.contracts.studio import StudioDesignDocument

RootAction = Literal[
    "new_design",
    "move_product_instances",
    "design_question",
    "unsupported_or_unclear",
]


class CallerInput(BaseModel):
    """One user turn. Unknown keys are tolerated (Agent Server may add envelope fields)."""

    model_config = ConfigDict(extra="ignore")

    message: str = Field(min_length=1)
    baseline: StudioDesignDocument
    baseline_revision: int = Field(ge=0)
    max_budget_usd: Decimal | None = Field(default=None, ge=0)
    decision_response: DecisionResponse | None = None


class ResultModel(BaseModel):
    """Base for Module outputs: strict, because we own their shape."""

    model_config = ConfigDict(extra="forbid")


class TerminalResultModel(ResultModel):
    """The versioned, caller-facing envelope around one terminal outcome."""

    schema_version: Literal["design-run-result.v1"] = "design-run-result.v1"


class FallbackResultModel(TerminalResultModel):
    """A terminal branch that can safely return the parsed Baseline Design."""

    safe_design: StudioDesignDocument | None = None


# --- Supporting result sub-models -------------------------------------------------


class ProposedOperationBatch(ResultModel):
    """Ordered operations derived from a Validated Candidate against one revision."""

    id: str
    base_revision: int
    operations: list[StudioOperation]


class ValidationIssue(ResultModel):
    rule: str
    identities: list[str] = Field(default_factory=list)
    evidence: str
    explanation: str


class ValidationReport(ResultModel):
    status: Literal["pass", "fail"]
    checks: list[str] = Field(default_factory=list)
    issues: list[ValidationIssue] = Field(default_factory=list)


class KnownCost(ResultModel):
    amount: Decimal
    currency: str = "USD"
    incomplete: bool = False


class CandidateSummary(ResultModel):
    text: str


class PreviewResult(ResultModel):
    status: Literal["ok", "failed"]
    image_ref: str | None = None
    failure: str | None = None


class DecisionResponse(ResultModel):
    """The caller's explicit answer to a prior Decision Required outcome."""

    conflict_id: str = Field(min_length=1)
    choice_id: str = Field(min_length=1)


class DecisionChoice(ResultModel):
    """One explicit trade-off the caller may select for a hard-constraint conflict."""

    choice_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    trade_off: str = Field(min_length=1)


class DecisionConflict(ResultModel):
    """One stable conflict and the trade-offs that can resolve it."""

    conflict_id: str = Field(min_length=1)
    requirement_ids: list[str] = Field(min_length=2)
    message: str = Field(min_length=1)
    choices: list[DecisionChoice] = Field(min_length=2)

    @model_validator(mode="after")
    def choice_ids_are_unique(self) -> DecisionConflict:
        choice_ids = [choice.choice_id for choice in self.choices]
        if len(choice_ids) != len(set(choice_ids)):
            raise ValueError("Decision Required choice ids must be unique per conflict.")
        return self

    @model_validator(mode="after")
    def requirement_ids_are_distinct(self) -> DecisionConflict:
        if len(self.requirement_ids) != len(set(self.requirement_ids)):
            raise ValueError("Decision Required conflicts need distinct requirement ids.")
        return self


# --- Terminal results -------------------------------------------------------------


class ValidatedCandidate(TerminalResultModel):
    result: Literal["validated_candidate"] = "validated_candidate"
    root_action: RootAction
    base_revision: int
    design: StudioDesignDocument
    batch: ProposedOperationBatch
    replay_verified: Literal[True]
    design_plan: DesignPlan | None = None
    product_selection: ProductSelection | None = None
    report: ValidationReport
    review: ReviewDecision
    summary: CandidateSummary
    known_cost: KnownCost | None = None
    preview: PreviewResult | None = None
    message: str

    @model_validator(mode="after")
    def contains_only_replay_verified_factual_success(self) -> ValidatedCandidate:
        if self.report.status != "pass":
            raise ValueError("A Validated Candidate requires a passing Validation Report.")
        if not self.batch.operations:
            raise ValueError("A Validated Candidate requires a non-empty operation batch.")
        if self.batch.base_revision != self.base_revision:
            raise ValueError("The operation batch must target the result base revision.")
        return self


class Answer(FallbackResultModel):
    result: Literal["answer"] = "answer"
    message: str
    evidence: list[str] = Field(default_factory=list)


class NoChange(FallbackResultModel):
    result: Literal["no_change"] = "no_change"
    root_action: RootAction
    message: str


class Unsupported(FallbackResultModel):
    result: Literal["unsupported"] = "unsupported"
    message: str


class InvalidInput(FallbackResultModel):
    result: Literal["invalid_input"] = "invalid_input"
    code: str
    message: str


class CandidateFailed(FallbackResultModel):
    result: Literal["candidate_failed"] = "candidate_failed"
    root_action: RootAction
    issues: list[ValidationIssue] = Field(default_factory=list)
    review: ReviewDecision | None = None
    message: str


class RunFailed(FallbackResultModel):
    result: Literal["run_failed"] = "run_failed"
    code: str
    message: str


class DecisionRequired(TerminalResultModel):
    """A caller choice is needed; no Candidate or operation batch is proposed."""

    result: Literal["decision_required"] = "decision_required"
    root_action: RootAction
    base_revision: int
    safe_design: StudioDesignDocument
    conflicts: list[DecisionConflict] = Field(min_length=1)
    message: str

    @model_validator(mode="after")
    def conflict_ids_are_unique(self) -> DecisionRequired:
        conflict_ids = [conflict.conflict_id for conflict in self.conflicts]
        if len(conflict_ids) != len(set(conflict_ids)):
            raise ValueError("Decision Required conflict ids must be unique.")
        return self


TerminalResult = Annotated[
    ValidatedCandidate
    | Answer
    | NoChange
    | Unsupported
    | InvalidInput
    | CandidateFailed
    | RunFailed
    | DecisionRequired,
    Field(discriminator="result"),
]
"""Discriminated union over the ``result`` field of the seven terminal results."""


_TERMINAL_RESULT_ADAPTER: TypeAdapter[TerminalResult] = TypeAdapter(TerminalResult)


def canonical_terminal_result(result: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Validate and serialize the public terminal result exactly once.

    The dictionary remains the production FE payload in graph State. The JSON string
    is the byte-stable development Agent Chat mirror of that same payload.
    """
    payload = _TERMINAL_RESULT_ADAPTER.validate_python(result).model_dump(mode="json")
    return payload, json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)

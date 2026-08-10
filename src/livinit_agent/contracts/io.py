"""Caller input and the single terminal-result union the Module returns.

The caller supplies the authoritative baseline on every turn (``thread_id`` arrives
through Agent Server thread configuration, not here). The Module returns exactly one
terminal result. Only ``invalid_input`` (and, provisionally, ``unsupported``) is
produced in the first ticket; later tickets fill the mutating branches.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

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


class ResultModel(BaseModel):
    """Base for Module outputs: strict, because we own their shape."""

    model_config = ConfigDict(extra="forbid")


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


# --- Terminal results -------------------------------------------------------------


class ValidatedCandidate(ResultModel):
    result: Literal["validated_candidate"] = "validated_candidate"
    root_action: RootAction
    base_revision: int
    batch: ProposedOperationBatch
    report: ValidationReport
    summary: CandidateSummary
    known_cost: KnownCost | None = None
    preview: PreviewResult | None = None
    message: str


class Answer(ResultModel):
    result: Literal["answer"] = "answer"
    message: str
    evidence: list[str] = Field(default_factory=list)


class NoChange(ResultModel):
    result: Literal["no_change"] = "no_change"
    root_action: RootAction
    message: str


class Unsupported(ResultModel):
    result: Literal["unsupported"] = "unsupported"
    message: str


class InvalidInput(ResultModel):
    result: Literal["invalid_input"] = "invalid_input"
    code: str
    message: str


class CandidateFailed(ResultModel):
    result: Literal["candidate_failed"] = "candidate_failed"
    root_action: RootAction
    issues: list[ValidationIssue] = Field(default_factory=list)
    message: str


class RunFailed(ResultModel):
    result: Literal["run_failed"] = "run_failed"
    code: str
    message: str


TerminalResult = Annotated[
    ValidatedCandidate
    | Answer
    | NoChange
    | Unsupported
    | InvalidInput
    | CandidateFailed
    | RunFailed,
    Field(discriminator="result"),
]
"""Discriminated union over the ``result`` field of the seven terminal results."""

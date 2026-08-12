"""Evidence-bound Design Review after deterministic Candidate validation.

The reviewer may assess requirement and Product-purpose evidence, but it never
constructs Candidates, changes Product choices, or overrides factual Validation.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable, Mapping
from typing import Literal, Protocol

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from livinit_agent.contracts.design import (
    ArtifactProvenance,
    DesignPlan,
    LayoutProposal,
    LoadedSkill,
    ProductSelection,
    ReviewDecision,
    ReviewEvidence,
    ReviewFinding,
)
from livinit_agent.contracts.studio import StudioDesignDocument, Vec3
from livinit_agent.runtime_skills import (
    RuntimeSkillRegistry,
    RuntimeSkillTrace,
    build_runtime_skill_registry,
)
from livinit_agent.specialists import SpecialistError, run_live_specialist

ReviewOutcome = Literal["approved", "approved_with_advice", "repair_required"]
ReviewBasis = Literal[
    "design_requirement",
    "hard_constraint",
    "product_purpose_mismatch",
    "aesthetic_observation",
]
RepairOwner = Literal["architect", "asset_curator", "spatial_planner"]


class DesignReviewer(Protocol):
    """Reviews evidence only; it never repairs, validates, or creates operations."""

    def review(self, request: DesignReviewRequest) -> ReviewDecision: ...


class ReviewedProductInstance(BaseModel):
    """Compact post-validation Product Instance evidence for Design Review."""

    entity_id: str = Field(min_length=1)
    product_id: str = Field(min_length=1)
    product_name: str = Field(min_length=1)
    category: str | None = None
    position: Vec3
    selection_id: str | None = None
    purpose: str | None = None


class DesignReviewRequest(BaseModel):
    """Validated Design evidence available to one independent reviewer invocation."""

    run_id: str = Field(min_length=1)
    plan: DesignPlan
    selection: ProductSelection
    layout: LayoutProposal
    instances: list[ReviewedProductInstance] = Field(default_factory=list)


class ReviewFindingDraft(BaseModel):
    """Model observation before deterministic review eligibility normalization."""

    severity: Literal["advisory", "blocking"]
    basis: ReviewBasis
    requirement_id: str | None = None
    evidence: list[ReviewEvidence] = Field(default_factory=list)
    repair_owner: RepairOwner | None = None
    message: str = Field(min_length=1)


class ReviewDecisionDraft(BaseModel):
    """Model review outcome before deterministic provenance and safety attachment."""

    outcome: ReviewOutcome
    findings: list[ReviewFindingDraft] = Field(default_factory=list)


def _artifact_id() -> str:
    return uuid.uuid4().hex


class LangChainDesignReviewer:
    """Live reviewer with a role-scoped Skill loader and no factual authority Tools."""

    def __init__(
        self,
        model: BaseChatModel,
        skill_registry: RuntimeSkillRegistry | None = None,
    ) -> None:
        self._model = model
        self._skill_registry = skill_registry or build_runtime_skill_registry()
        self.latest_skill_trace: RuntimeSkillTrace | None = None

    def review(self, request: DesignReviewRequest) -> ReviewDecision:
        draft, trace = run_live_specialist(
            model=self._model,
            skill_registry=self._skill_registry,
            role="design_reviewer",
            system_prompt=(
                "Review only the supplied factually valid Candidate evidence. Do not validate "
                "geometry, select Products, place Products, create operations, or repair. An "
                "observation may block only when it identifies a Design Requirement, Hard "
                "Constraint, or Product-purpose mismatch and includes concrete evidence and a "
                "responsible specialist. Unsupported aesthetic criticism must be advisory."
            ),
            response_format=ReviewDecisionDraft,
            prompt=f"Design Review request:\n{request.model_dump_json()}",
        )
        self.latest_skill_trace = trace
        return decision_from_draft(request, draft, loaded_skills=trace.loaded_skills)


class ScriptedDesignReviewer:
    """Scripted reviewer used to prove review authority without credentials or network."""

    def __init__(self, decisions: Iterable[ReviewDecision]) -> None:
        self._decisions = list(decisions)
        self.requests: list[DesignReviewRequest] = []

    def review(self, request: DesignReviewRequest) -> ReviewDecision:
        self.requests.append(request)
        if not self._decisions:
            raise AssertionError("ScriptedDesignReviewer has no scripted Review Decision.")
        return self._decisions.pop(0)


def review_request(
    *,
    run_id: str,
    plan: DesignPlan,
    selection: ProductSelection,
    layout: LayoutProposal,
    candidate: StudioDesignDocument,
) -> DesignReviewRequest:
    """Build the compact review projection only after a Candidate passed facts and replay."""
    # Candidate identities are minted after layout, so map each placement's selection
    # purpose in deterministic insertion order rather than exposing model authority.
    choice_instances = [
        choice
        for choice in selection.selections
        for _ in range(choice.quantity)
    ]
    return DesignReviewRequest(
        run_id=run_id,
        plan=plan,
        selection=selection,
        layout=layout,
        instances=[
            ReviewedProductInstance(
                entity_id=entity_id,
                product_id=entity.asset_id,
                product_name=entity.asset_snapshot.name,
                category=entity.asset_snapshot.category,
                position=entity.transform.position,
                selection_id=choice_instances[index].selection_id
                if index < len(choice_instances)
                else None,
                purpose=choice_instances[index].purpose if index < len(choice_instances) else None,
            )
            for index, (entity_id, entity) in enumerate(candidate.entities.items())
        ],
    )


def decision_from_draft(
    request: DesignReviewRequest,
    draft: ReviewDecisionDraft,
    *,
    loaded_skills: tuple[LoadedSkill, ...] = (),
) -> ReviewDecision:
    """Attach deterministic provenance and downgrade unsupported blocking observations."""
    requirements = {requirement.id: requirement for requirement in request.plan.requirements}
    findings = [
        _normalized_finding(finding, requirements)
        for finding in draft.findings
    ]
    outcome = _normalized_outcome(draft.outcome, findings)
    return ReviewDecision(
        artifact_id=_artifact_id(),
        provenance=ArtifactProvenance(
            run_id=request.run_id,
            producer="design_reviewer",
            attempt=1,
            consumed_artifact_ids=[
                request.plan.artifact_id,
                request.selection.artifact_id,
                request.layout.artifact_id,
            ],
            loaded_skills=list(loaded_skills),
        ),
        outcome=outcome,
        findings=findings,
    )


def _normalized_finding(
    draft: ReviewFindingDraft,
    requirements: Mapping[str, object],
) -> ReviewFinding:
    blocking = draft.severity == "blocking" and _is_eligible_blocking_finding(draft, requirements)
    return ReviewFinding(
        finding_id=_artifact_id(),
        severity="blocking" if blocking else "advisory",
        basis=draft.basis,
        requirement_id=draft.requirement_id,
        evidence=draft.evidence,
        repair_owner=draft.repair_owner,
        message=draft.message,
    )


def _is_eligible_blocking_finding(
    finding: ReviewFindingDraft,
    requirements: Mapping[str, object],
) -> bool:
    if finding.basis == "aesthetic_observation":
        return False
    if finding.requirement_id not in requirements or not finding.evidence:
        return False
    if finding.repair_owner is None:
        return False
    if finding.basis == "hard_constraint":
        if finding.requirement_id is None:
            return False
        requirement = requirements[finding.requirement_id]
        return getattr(requirement, "strength", None) == "hard_constraint"
    return True


def _is_eligible_blocking_review_finding(
    finding: ReviewFinding,
    requirements: Mapping[str, object],
) -> bool:
    if finding.basis == "aesthetic_observation":
        return False
    if finding.requirement_id not in requirements or not finding.evidence:
        return False
    if finding.repair_owner is None:
        return False
    if finding.basis == "hard_constraint":
        if finding.requirement_id is None:
            return False
        return getattr(requirements[finding.requirement_id], "strength", None) == "hard_constraint"
    return finding.basis in {"design_requirement", "product_purpose_mismatch"}


def _normalized_outcome(
    _requested: ReviewOutcome, findings: list[ReviewFinding]
) -> ReviewOutcome:
    has_blocking = any(finding.severity == "blocking" for finding in findings)
    if has_blocking:
        return "repair_required"
    if findings:
        return "approved_with_advice"
    return "approved"


def validate_review_decision(request: DesignReviewRequest, decision: ReviewDecision) -> None:
    """Enforce the reviewer artifact's invocation-local provenance and evidence scope."""
    if decision.provenance.run_id != request.run_id:
        raise SpecialistError("The Review Decision must belong to the current handoff run.")
    consumed = decision.provenance.consumed_artifact_ids
    required = (request.plan.artifact_id, request.selection.artifact_id, request.layout.artifact_id)
    if any(artifact_id not in consumed for artifact_id in required):
        raise SpecialistError(
            "The Review Decision must record the Plan, Product Selection, and Layout it consumed."
        )
    requirements = {requirement.id: requirement for requirement in request.plan.requirements}
    for finding in decision.findings:
        if finding.severity == "blocking" and not _is_eligible_blocking_review_finding(
            finding, requirements
        ):
            raise SpecialistError(
                "A blocking Review Finding must be an evidence-bound eligible review basis."
            )

"""Deterministic targeted-repair and hard-constraint conflict routing."""

from __future__ import annotations

import hashlib
import re
import uuid
from collections.abc import Iterable
from dataclasses import dataclass

from livinit_agent.contracts.design import (
    ArtifactProvenance,
    DesignPlan,
    RepairDirective,
    RepairEvidence,
    ReviewDecision,
)
from livinit_agent.contracts.io import DecisionChoice, DecisionConflict, ValidationIssue

_OWNER_ORDER = ("architect", "asset_curator", "spatial_planner")
_GEOMETRY_RULES = {
    "numeric_transform",
    "room_bounds",
    "product_collision",
    "door_clearance",
    "completeness",
}
_CURATION_RULES = {"unknown_product", "catalog_eligibility"}
_NEGATION = re.compile(r"\b(?:no|without|never|not)\b", re.IGNORECASE)
_WORDS = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_STOP_WORDS = frozenset({"a", "an", "and", "for", "in", "of", "the", "to", "with"})


@dataclass(frozen=True)
class RepairRoute:
    """The single owner and evidence allowed to receive one semantic repair."""

    directive: RepairDirective


def route_validation_issues(
    *,
    run_id: str,
    issues: Iterable[ValidationIssue],
    attempt: int,
) -> RepairRoute | None:
    """Choose the earliest owner and include all issue evidence assigned to it."""
    issue_list = list(issues)
    by_owner: dict[str, list[ValidationIssue]] = {owner: [] for owner in _OWNER_ORDER}
    for issue in issue_list:
        owner = _owner_for_validation_issue(issue.rule)
        by_owner[owner].append(issue)
    for owner in _OWNER_ORDER:
        owned = by_owner[owner]
        if owned:
            return RepairRoute(
                directive=_directive(
                    run_id=run_id,
                    owner=owner,
                    attempt=attempt,
                    reason="Deterministic Validation found actionable evidence.",
                    evidence=[
                        RepairEvidence(
                            source="candidate_size_issue"
                            if issue.rule == "candidate_size"
                            else "validation_issue",
                            source_id=_stable_issue_id(issue),
                            summary=f"{issue.rule}: {issue.explanation}",
                        )
                        for issue in owned
                    ],
                )
            )
    return None


def route_review_decision(
    *, run_id: str, review: ReviewDecision, attempt: int
) -> RepairRoute | None:
    """Route eligible blocking Review Findings to their reviewer-specified owner."""
    by_owner: dict[str, list[RepairEvidence]] = {owner: [] for owner in _OWNER_ORDER}
    for finding in review.findings:
        if finding.severity != "blocking" or finding.repair_owner is None:
            continue
        by_owner[finding.repair_owner].append(
            RepairEvidence(
                source="review_finding",
                source_id=finding.finding_id,
                summary=finding.message,
            )
        )
    for owner in _OWNER_ORDER:
        if by_owner[owner]:
            return RepairRoute(
                directive=_directive(
                    run_id=run_id,
                    owner=owner,
                    attempt=attempt,
                    reason="Design Review requested an evidence-bound targeted repair.",
                    evidence=by_owner[owner],
                )
            )
    return None


def find_hard_constraint_conflict(plan: DesignPlan) -> DecisionConflict | None:
    """Find one explicit positive/negative pair over the same Product-like terms."""
    hard = [
        requirement
        for requirement in plan.requirements
        if requirement.strength == "hard_constraint"
    ]
    for index, first in enumerate(hard):
        for second in hard[index + 1 :]:
            if not _contradict(first.statement, second.statement):
                continue
            requirement_ids = sorted((first.id, second.id))
            conflict_id = hashlib.sha256("|".join(requirement_ids).encode()).hexdigest()[:16]
            return DecisionConflict(
                conflict_id=conflict_id,
                requirement_ids=requirement_ids,
                message=(
                    "Two Hard Constraints conflict and need an explicit trade-off before a "
                    "Design can be produced."
                ),
                choices=[
                    DecisionChoice(
                        choice_id=f"keep:{requirement_id}",
                        label=f"Prioritize {requirement_id}",
                        trade_off=(
                            "Relax the conflicting Hard Constraint in favor of "
                            f"{requirement_id}."
                        ),
                    )
                    for requirement_id in requirement_ids
                ],
            )
    return None


def apply_decision_choice(
    plan: DesignPlan, conflict: DecisionConflict, choice_id: str
) -> DesignPlan:
    """Return a new Plan retaining only the explicitly chosen conflicting requirement."""
    expected = {choice.choice_id for choice in conflict.choices}
    if choice_id not in expected:
        raise ValueError("The Decision Response choice does not belong to this conflict.")
    retained = choice_id.removeprefix("keep:")
    removed = set(conflict.requirement_ids) - {retained}
    requirements = [
        requirement for requirement in plan.requirements if requirement.id not in removed
    ]
    roles = [
        role.model_copy(
            update={"requirement_ids": [rid for rid in role.requirement_ids if rid not in removed]}
        )
        for role in plan.requested_product_roles
    ]
    roles = [role for role in roles if role.requirement_ids]
    return plan.model_copy(update={"requirements": requirements, "requested_product_roles": roles})


def _directive(
    *,
    run_id: str,
    owner: str,
    attempt: int,
    reason: str,
    evidence: list[RepairEvidence],
) -> RepairDirective:
    invalidated = {
        "architect": [
            "design_plan",
            "curation_packet",
            "product_selection",
            "layout_proposal",
            "review_decision",
        ],
        "asset_curator": [
            "curation_packet",
            "product_selection",
            "layout_proposal",
            "review_decision",
        ],
        "spatial_planner": ["layout_proposal", "review_decision"],
    }[owner]
    return RepairDirective(
        artifact_id=uuid.uuid4().hex,
        provenance=ArtifactProvenance(run_id=run_id, producer="orchestrator", attempt=attempt),
        owner=owner,
        reason=reason,
        evidence=evidence,
        invalidated_artifact_types=invalidated,
    )


def _owner_for_validation_issue(rule: str) -> str:
    if rule in _CURATION_RULES:
        return "asset_curator"
    if rule in _GEOMETRY_RULES:
        return "spatial_planner"
    return "architect"


def _stable_issue_id(issue: ValidationIssue) -> str:
    payload = "|".join((issue.rule, *issue.identities, issue.evidence, issue.explanation))
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _contradict(first: str, second: str) -> bool:
    first_negated = bool(_NEGATION.search(first))
    second_negated = bool(_NEGATION.search(second))
    if first_negated == second_negated:
        return False
    first_words = {word.lower() for word in _WORDS.findall(first)} - _STOP_WORDS
    second_words = {word.lower() for word in _WORDS.findall(second)} - _STOP_WORDS
    first_words -= {"no", "without", "never", "not"}
    second_words -= {"no", "without", "never", "not"}
    return bool(first_words & second_words)

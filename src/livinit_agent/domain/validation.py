"""Factual Validation — ordinary Python over the Candidate Design.

Checks only factual constraints (completeness, Room bounds, Product collision, door
clearance, and — for a move — preserved Product/budget facts). Studio Operation
construction and replay happen afterward and are not Validation checks. Numeric
policy follows ``docs/VALIDATION.md``.
"""

from __future__ import annotations

import math
from decimal import Decimal, InvalidOperation

from livinit_agent.contracts.io import KnownCost, ValidationIssue, ValidationReport
from livinit_agent.contracts.studio import DesignEntity, StudioDesignDocument
from livinit_agent.designer import MoveProposal, NewDesignProposal
from livinit_agent.domain.geometry import (
    AREA_EPSILON,
    Polygon,
    door_clear_zone,
    footprint,
    intersection_area,
    within_room,
)
from livinit_agent.domain.room import NormalizedRoom

SURFACE_COVERING_CATEGORIES = {"rug", "runner", "area_rug", "carpet"}


def _normalize_category(category: str | None) -> str:
    return (category or "").strip().lower().replace("-", "_").replace(" ", "_")


def is_surface_covering(entity: DesignEntity) -> bool:
    return _normalize_category(entity.asset_snapshot.category) in SURFACE_COVERING_CATEGORIES


def _entity_footprint(entity: DesignEntity) -> Polygon:
    snapshot = entity.asset_snapshot
    transform = entity.transform
    return footprint(
        transform.position,
        transform.rotation,
        transform.scale,
        width=snapshot.width,
        depth=snapshot.depth,
    )


def known_cost(document: StudioDesignDocument) -> KnownCost:
    """Decimal sum of per-instance USD prices; unknown prices stay unknown."""
    total = Decimal("0")
    incomplete = False
    for entity in document.entities.values():
        raw = entity.asset_snapshot.price_amount
        if raw is None:
            incomplete = True
            continue
        try:
            total += Decimal(raw)
        except InvalidOperation:
            incomplete = True
    return KnownCost(amount=total, currency="USD", incomplete=incomplete)


def _preserved_facts_issues(
    baseline: StudioDesignDocument, candidate: StudioDesignDocument
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    if set(candidate.entities) != set(baseline.entities):
        issues.append(
            ValidationIssue(
                rule="preserved_facts",
                evidence="A move must not add or remove Product Instances.",
                explanation="The move changed the set of Product Instances in the room.",
            )
        )
        return issues
    for entity_id, candidate_entity in candidate.entities.items():
        baseline_entity = baseline.entities[entity_id]
        if (
            candidate_entity.asset_id != baseline_entity.asset_id
            or candidate_entity.asset_snapshot != baseline_entity.asset_snapshot
            or candidate_entity.material != baseline_entity.material
        ):
            issues.append(
                ValidationIssue(
                    rule="preserved_facts",
                    identities=[entity_id],
                    evidence="A move changes only transforms.",
                    explanation=f"Product facts for {entity_id} changed during a move.",
                )
            )
    return issues


def _numeric_transform_issues(candidate: StudioDesignDocument) -> list[ValidationIssue]:
    """Reject non-finite position/rotation or non-positive scale before geometry runs.

    Footprint geometry multiplies by scale and rotates by yaw; a non-finite component
    or a non-positive scale would produce a degenerate footprint or poison the area
    math, so these are caught first and reported as a repairable Validation Issue.
    """
    issues: list[ValidationIssue] = []
    for entity_id, entity in candidate.entities.items():
        transform = entity.transform
        finite = all(math.isfinite(c) for c in (*transform.position, *transform.rotation))
        positive_scale = all(math.isfinite(c) and c > 0.0 for c in transform.scale)
        if not (finite and positive_scale):
            issues.append(
                ValidationIssue(
                    rule="numeric_transform",
                    identities=[entity_id],
                    evidence="non-finite position/rotation or non-positive scale",
                    explanation=f"{entity_id} has a non-finite transform component or "
                    "a non-positive scale.",
                )
            )
    return issues


def _geometry_issues(
    candidate: StudioDesignDocument, room: NormalizedRoom
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    footprints = {eid: _entity_footprint(e) for eid, e in candidate.entities.items()}
    solids = {
        eid: fp
        for eid, fp in footprints.items()
        if not is_surface_covering(candidate.entities[eid])
    }

    # Room bounds apply to every footprint, including surface coverings.
    for entity_id, fp in footprints.items():
        if not within_room(fp, room.width, room.depth):
            issues.append(
                ValidationIssue(
                    rule="room_bounds",
                    identities=[entity_id],
                    evidence=f"room {room.width:g}m x {room.depth:g}m",
                    explanation=f"{entity_id} extends outside the room.",
                )
            )

    # Product collision: solid vs solid only.
    solid_ids = list(solids)
    for i in range(len(solid_ids)):
        for j in range(i + 1, len(solid_ids)):
            a, b = solid_ids[i], solid_ids[j]
            if intersection_area(solids[a], solids[b]) > AREA_EPSILON:
                issues.append(
                    ValidationIssue(
                        rule="product_collision",
                        identities=[a, b],
                        evidence="overlapping solid footprints",
                        explanation=f"{a} and {b} overlap.",
                    )
                )

    # Door clearance: solid footprints vs each inward door clear zone.
    for door in candidate.room.geometry.room_doors:
        zone = door_clear_zone(door.center, room.width, room.depth, opening_width=door.width)
        for entity_id, fp in solids.items():
            if intersection_area(fp, zone) > AREA_EPSILON:
                issues.append(
                    ValidationIssue(
                        rule="door_clearance",
                        identities=[entity_id],
                        evidence=f"door {door.id}",
                        explanation=f"{entity_id} blocks the clearance of door {door.id}.",
                    )
                )
    return issues


MOVE_CHECKS = [
    "unknown_target",
    "preserved_facts",
    "budget_preserved",
    "numeric_transform",
    "room_bounds",
    "product_collision",
    "door_clearance",
]


NEW_DESIGN_CHECKS = [
    # Catalog Eligibility is enforced upstream in deterministic hydration, but it is
    # part of the new-Design factual gate, so it is disclosed here for completeness.
    "catalog_eligibility",
    "completeness",
    "numeric_transform",
    "room_bounds",
    "product_collision",
    "door_clearance",
    "budget",
]


def _completeness_issues(proposal: NewDesignProposal) -> list[ValidationIssue]:
    """Non-empty selection, and exactly one placement per selected quantity."""
    issues: list[ValidationIssue] = []
    if not proposal.selections:
        issues.append(
            ValidationIssue(
                rule="completeness",
                evidence="no products selected",
                explanation="A new design must select at least one product.",
            )
        )
    for selection in proposal.selections:
        if selection.quantity != len(selection.placements):
            issues.append(
                ValidationIssue(
                    rule="completeness",
                    identities=[selection.product_id],
                    evidence=f"quantity {selection.quantity} != "
                    f"{len(selection.placements)} placement(s)",
                    explanation=f"{selection.product_id} needs exactly one placement per "
                    "instance.",
                )
            )
    return issues


def _decimal_or_none(amount: str | None) -> Decimal | None:
    if amount is None:
        return None
    try:
        return Decimal(amount)
    except InvalidOperation:
        return None


def _budget_issues(
    candidate: StudioDesignDocument, max_budget_usd: Decimal | None
) -> list[ValidationIssue]:
    """Budget check. With no maximum, unknown cost is non-blocking incomplete evidence.

    With a maximum, every selected Product must have a known positive USD price, and
    the exact decimal Known Cost cannot exceed the maximum (no percentage allowance).
    """
    if max_budget_usd is None:
        return []
    issues: list[ValidationIssue] = []
    total = Decimal("0")
    for entity_id, entity in candidate.entities.items():
        price = _decimal_or_none(entity.asset_snapshot.price_amount)
        if price is None or price <= 0:
            issues.append(
                ValidationIssue(
                    rule="budget",
                    identities=[entity_id],
                    evidence="missing or non-positive USD price",
                    explanation=f"{entity_id} has no known positive USD price, which a "
                    "budgeted design requires.",
                )
            )
            continue
        total += price
    if total > max_budget_usd:
        issues.append(
            ValidationIssue(
                rule="budget",
                evidence=f"Known Cost {total} exceeds maximum {max_budget_usd}",
                explanation="The design's Known Cost exceeds the maximum budget.",
            )
        )
    return issues


def validate_new_design(
    baseline: StudioDesignDocument,
    candidate: StudioDesignDocument,
    proposal: NewDesignProposal,
    room: NormalizedRoom,
    max_budget_usd: Decimal | None = None,
) -> ValidationReport:
    """Factual Validation of a new-Design Candidate (Catalog Eligibility is upstream)."""
    issues: list[ValidationIssue] = []
    issues.extend(_completeness_issues(proposal))
    issues.extend(_budget_issues(candidate, max_budget_usd))

    numeric_issues = _numeric_transform_issues(candidate)
    if numeric_issues:
        issues.extend(numeric_issues)
        return ValidationReport(status="fail", checks=NEW_DESIGN_CHECKS, issues=issues)

    issues.extend(_geometry_issues(candidate, room))

    status = "fail" if issues else "pass"
    return ValidationReport(status=status, checks=NEW_DESIGN_CHECKS, issues=issues)


def validate_move(
    baseline: StudioDesignDocument,
    candidate: StudioDesignDocument,
    proposal: MoveProposal,
    room: NormalizedRoom,
) -> ValidationReport:
    issues: list[ValidationIssue] = []

    unknown = [t.entity_id for t in proposal.targets if t.entity_id not in baseline.entities]
    for entity_id in unknown:
        issues.append(
            ValidationIssue(
                rule="unknown_target",
                identities=[entity_id],
                evidence="target not present in the baseline",
                explanation=f"Cannot move unknown Product Instance {entity_id}.",
            )
        )

    issues.extend(_preserved_facts_issues(baseline, candidate))

    if known_cost(candidate) != known_cost(baseline):
        issues.append(
            ValidationIssue(
                rule="budget_preserved",
                evidence="Known Cost changed",
                explanation="A move must preserve the baseline Known Cost exactly.",
            )
        )

    # Numeric transforms are checked before geometry: a non-finite or non-positive
    # scale would poison the footprint math, so skip geometry when any is present.
    numeric_issues = _numeric_transform_issues(candidate)
    if numeric_issues:
        issues.extend(numeric_issues)
        return ValidationReport(status="fail", checks=MOVE_CHECKS, issues=issues)

    issues.extend(_geometry_issues(candidate, room))

    status = "fail" if issues else "pass"
    return ValidationReport(status=status, checks=MOVE_CHECKS, issues=issues)

"""Strict, invocation-local handoffs for the specialist design workflow.

These contracts deliberately carry decisions and evidence rather than transcripts.
Catalog identities may cross the Architect/Asset Curator boundary, but authoritative
Product Snapshots are attached only by deterministic hydration.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from livinit_agent.contracts.studio import Vec3

ArtifactProducer = Literal[
    "architect",
    "asset_curator",
    "spatial_planner",
    "design_reviewer",
    "orchestrator",
]
ArtifactType = Literal[
    "design_plan",
    "curation_packet",
    "product_selection",
    "layout_proposal",
    "review_decision",
    "repair_directive",
]
RepairOwner = Literal["architect", "asset_curator", "spatial_planner"]
RequirementSource = Literal["user_request", "baseline_design", "trusted_system_fact"]
RequirementStrength = Literal["hard_constraint", "soft_preference"]
RequirementCategory = Literal["functional", "spatial", "aesthetic", "material", "budget"]
VerificationMethod = Literal[
    "deterministic_validation",
    "design_review",
    "catalog_hydration",
    "caller_decision",
]


class ContractModel(BaseModel):
    """A public specialist boundary owned by this Module."""

    model_config = ConfigDict(extra="forbid")


class LoadedSkill(ContractModel):
    """One trusted Skill loaded while producing an artifact."""

    name: str = Field(min_length=1)
    digest: str = Field(min_length=1)


class ArtifactProvenance(ContractModel):
    """How an invocation-local Design Artifact was produced."""

    run_id: str = Field(min_length=1)
    producer: ArtifactProducer
    attempt: int = Field(ge=1)
    turn_id: str | None = None
    consumed_artifact_ids: list[str] = Field(default_factory=list)
    loaded_skills: list[LoadedSkill] = Field(default_factory=list)


class DesignArtifact(ContractModel):
    """The common identity and provenance carried by every specialist handoff."""

    artifact_id: str = Field(min_length=1)
    provenance: ArtifactProvenance


class DesignRequirement(ContractModel):
    """A stable, verifiable design statement rather than a prompt fragment."""

    id: str = Field(min_length=1)
    statement: str = Field(min_length=1)
    source: RequirementSource
    strength: RequirementStrength
    category: RequirementCategory
    verification_method: VerificationMethod


class DesignDirection(ContractModel):
    """The non-catalog, non-coordinate guidance that shapes a Design Plan."""

    summary: str = Field(min_length=1)
    style: str | None = None
    palette: list[str] = Field(default_factory=list)
    materials: list[str] = Field(default_factory=list)
    focal_point: str | None = None
    functional_zones: list[str] = Field(default_factory=list)
    priorities: list[str] = Field(default_factory=list)


class RequestedProductRole(ContractModel):
    """An Architect-owned Product role and quantity needed to satisfy requirements."""

    role: str = Field(min_length=1)
    quantity: int = Field(ge=1)
    requirement_ids: list[str] = Field(min_length=1)


class DesignPlan(DesignArtifact):
    """Architect-owned direction, requirements, assumptions, and trade-offs.

    This shape intentionally has no Product-id, Product Snapshot, placement, or
    coordinate fields. Those belong to later specialist handoffs.
    """

    direction: DesignDirection
    requirements: list[DesignRequirement] = Field(default_factory=list)
    requested_product_roles: list[RequestedProductRole] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    allowed_preference_trade_offs: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def requirements_have_unique_ids(self) -> DesignPlan:
        if self.provenance.producer != "architect":
            raise ValueError("Only the Architect may produce a Design Plan.")
        ids = [requirement.id for requirement in self.requirements]
        if len(ids) != len(set(ids)):
            raise ValueError("Design Plan requirement ids must be unique.")
        requirement_ids = set(ids)
        roles = [role.role for role in self.requested_product_roles]
        if len(roles) != len(set(roles)):
            raise ValueError("Design Plan requested Product roles must be unique.")
        if any(
            not set(role.requirement_ids).issubset(requirement_ids)
            for role in self.requested_product_roles
        ):
            raise ValueError("Requested Product roles must reference Design Plan requirements.")
        return self


class CurationCandidate(ContractModel):
    """A ranked catalog identity with evidence for an Architect decision.

    It deliberately excludes Product dimensions, price, model references, and
    eligibility. Those facts are authoritative only after deterministic hydration.
    """

    candidate_id: str = Field(min_length=1)
    requested_role: str = Field(min_length=1)
    product_id: str = Field(min_length=1)
    rank: int = Field(ge=1)
    rationale: str = Field(min_length=1)
    requirement_ids: list[str] = Field(default_factory=list)
    catalog_evidence: list[str] = Field(default_factory=list)


class CurationPacket(DesignArtifact):
    """Asset Curator's bounded, ranked catalog evidence."""

    candidates: list[CurationCandidate] = Field(default_factory=list)

    @model_validator(mode="after")
    def candidate_ids_are_unique(self) -> CurationPacket:
        if self.provenance.producer != "asset_curator":
            raise ValueError("Only the Asset Curator may produce a Curation Packet.")
        ids = [candidate.candidate_id for candidate in self.candidates]
        if len(ids) != len(set(ids)):
            raise ValueError("Curation Packet candidate ids must be unique.")
        return self


class ProductChoice(ContractModel):
    """Architect's intentional Product identity, quantity, purpose, and coverage."""

    selection_id: str = Field(min_length=1)
    product_id: str = Field(min_length=1)
    quantity: int = Field(ge=1)
    purpose: str = Field(min_length=1)
    requirement_ids: list[str] = Field(min_length=1)
    curation_candidate_id: str = Field(min_length=1)


class ProductSelection(DesignArtifact):
    """Architect's final Product identities, quantities, purposes, and coverage.

    The model may produce this artifact but cannot attach Product Snapshot facts to
    it. Deterministic catalog hydration attaches authoritative Snapshots only while
    constructing the Candidate Design.
    """

    selections: list[ProductChoice] = Field(default_factory=list)

    @model_validator(mode="after")
    def selection_ids_are_unique(self) -> ProductSelection:
        if self.provenance.producer != "architect":
            raise ValueError("Only the Architect may produce a Product Selection.")
        selection_ids = [selection.selection_id for selection in self.selections]
        if len(selection_ids) != len(set(selection_ids)):
            raise ValueError("Product Selection ids must be unique.")
        return self


class LayoutPlacement(ContractModel):
    """One proposed transform, without a newly minted Product Instance identity."""

    placement_id: str = Field(min_length=1)
    selection_id: str | None = None
    existing_instance_id: str | None = None
    instance_index: int = Field(default=0, ge=0)
    position: Vec3
    rotation: Vec3 | None = None
    scale: Vec3 | None = None

    @model_validator(mode="after")
    def identifies_selected_or_existing_instance(self) -> LayoutPlacement:
        if (self.selection_id is None) == (self.existing_instance_id is None):
            raise ValueError(
                "A Layout Placement must identify exactly one selection or existing "
                "Product Instance."
            )
        return self


class LayoutProposal(DesignArtifact):
    """Spatial Planner's exact placements or follow-up move transforms."""

    placements: list[LayoutPlacement] = Field(default_factory=list)

    @model_validator(mode="after")
    def placement_ids_are_unique(self) -> LayoutProposal:
        if self.provenance.producer != "spatial_planner":
            raise ValueError("Only the Spatial Planner may produce a Layout Proposal.")
        ids = [placement.placement_id for placement in self.placements]
        if len(ids) != len(set(ids)):
            raise ValueError("Layout Proposal placement ids must be unique.")
        return self


class ReviewEvidence(ContractModel):
    """Concrete evidence supporting a Design Review finding."""

    source: str = Field(min_length=1)
    detail: str = Field(min_length=1)


class ReviewFinding(ContractModel):
    """An advisory or eligible blocking Design Review observation."""

    finding_id: str = Field(min_length=1)
    severity: Literal["advisory", "blocking"]
    basis: Literal[
        "design_requirement",
        "hard_constraint",
        "product_purpose_mismatch",
        "aesthetic_observation",
    ]
    requirement_id: str | None = None
    evidence: list[ReviewEvidence] = Field(default_factory=list)
    repair_owner: RepairOwner | None = None
    message: str = Field(min_length=1)

    @model_validator(mode="after")
    def blocking_findings_are_evidenced_and_routable(self) -> ReviewFinding:
        if self.severity != "blocking":
            return self
        if self.basis not in {
            "design_requirement",
            "hard_constraint",
            "product_purpose_mismatch",
        }:
            raise ValueError("Only an eligible evidence-based finding may block a Design.")
        if not self.requirement_id:
            raise ValueError("A blocking Review Finding requires a Design Requirement id.")
        if not self.evidence:
            raise ValueError("A blocking Review Finding requires concrete evidence.")
        if self.repair_owner is None:
            raise ValueError("A blocking Review Finding requires a responsible repair owner.")
        return self


class ReviewDecision(DesignArtifact):
    """The Design Reviewer's decision, distinct from factual Validation."""

    outcome: Literal["not_applicable", "approved", "approved_with_advice", "repair_required"]
    findings: list[ReviewFinding] = Field(default_factory=list)

    @model_validator(mode="after")
    def outcome_matches_findings(self) -> ReviewDecision:
        if self.outcome == "not_applicable":
            if self.provenance.producer != "orchestrator":
                raise ValueError("Only the Orchestrator may record a skipped Design Review.")
            if self.findings:
                raise ValueError("A not_applicable Review Decision cannot contain findings.")
            return self
        if self.provenance.producer != "design_reviewer":
            raise ValueError("Only the Design Reviewer may produce a Review Decision.")
        has_blocking = any(finding.severity == "blocking" for finding in self.findings)
        if self.outcome == "approved" and has_blocking:
            raise ValueError("An approved Review Decision cannot contain a blocking finding.")
        if self.outcome == "approved_with_advice" and (
            has_blocking or not self.findings
        ):
            raise ValueError("approved_with_advice requires advisory findings only.")
        if self.outcome == "repair_required" and not has_blocking:
            raise ValueError("repair_required requires at least one blocking finding.")
        return self


class RepairEvidence(ContractModel):
    """Actionable deterministic or Review evidence supplied to one owner."""

    source: Literal["validation_issue", "review_finding", "candidate_size_issue"]
    source_id: str = Field(min_length=1)
    summary: str = Field(min_length=1)


class RepairDirective(DesignArtifact):
    """Orchestrator-owned, bounded instruction to rebuild downstream work."""

    owner: RepairOwner
    reason: str = Field(min_length=1)
    evidence: list[RepairEvidence] = Field(min_length=1)
    invalidated_artifact_types: list[ArtifactType] = Field(default_factory=list)

    @model_validator(mode="after")
    def is_owned_by_the_orchestrator(self) -> RepairDirective:
        if self.provenance.producer != "orchestrator":
            raise ValueError("Only the Orchestrator may produce a Repair Directive.")
        return self

    def validate_for_boundary(
        self,
        *,
        run_id: str,
        owner: RepairOwner,
        invalidated_artifact_type: ArtifactType,
    ) -> None:
        """Ensure an invocation-local directive reaches only its responsible owner."""
        if self.provenance.run_id != run_id:
            raise ValueError("A Repair Directive must belong to the current handoff run.")
        if self.owner != owner:
            raise ValueError("A Repair Directive must be supplied only to its responsible owner.")
        if invalidated_artifact_type not in self.invalidated_artifact_types:
            raise ValueError(
                "A Repair Directive must invalidate the artifact rebuilt at this boundary."
            )

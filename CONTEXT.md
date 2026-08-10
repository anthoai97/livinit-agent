# Livinit Design

Livinit Design turns a room request into a validated, visual room Design and supports later changes to that Design.

## Catalog and files

**Product**:
A furniture or decor item in the catalog that can be selected for a Design.
_Avoid_: Asset, furniture asset

**Product Instance**:
One occurrence of a selected Product in a Design.
_Avoid_: Selected asset, placed asset, entity

**Product Snapshot**:
The authoritative Product facts captured for a Candidate Design, including identity, dimensions, commercial facts, durable references, and Catalog Eligibility.
_Avoid_: Product row, RAG result

**Catalog Eligibility**:
Evidence that a Product has the identity, dimensions, and durable files required to participate in a Design. It does not mean that the Product is in stock or currently purchasable.
_Avoid_: Availability, inventory status

**File Asset**:
An image, 3D model, or generated file that represents a Product or Design.
_Avoid_: Asset when referring to a Product

## Design evidence

**Design**:
An arrangement of a Room, its Product Instances, and its design direction.
_Avoid_: Pipeline output, generated payload

**Baseline Design**:
The caller-owned Design document and revision used as the authoritative starting point for one user turn.
_Avoid_: Checkpointed Design, agent-owned Design

**Candidate Design**:
A proposed Design derived from a Baseline Design that has not yet passed factual Validation and operation replay verification.
_Avoid_: Working Design, partial commit

**Validated Candidate**:
A Candidate Design that passed factual Validation and produced a replay-verified Proposed Operation Batch. It has not necessarily been persisted by the caller.
_Avoid_: Accepted Design, committed Design

**Design Change**:
A user request that may produce a Candidate Design from a Baseline Design.
_Avoid_: Mutation, edit prompt

**Design Direction**:
The style, palette, materials, focal point, functional zones, and priorities that guide a Design.
_Avoid_: Style prompt, mood

**Product Selection**:
The Products, Product Snapshots, quantities, and purposes chosen for a Candidate Design.
_Avoid_: Selected assets, RAG result

**Layout Proposal**:
A proposed placement of exact Product Instances in a Room Model.
_Avoid_: Layout JSON, coordinates output

**Validation Report**:
The factual result of checking a Candidate Design against its spatial, Product, and budget constraints.
_Avoid_: Agent review, LLM validation

**Preview**:
A visual representation rendered from a Validated Candidate or Baseline Design.
_Avoid_: Acceptance gate, review decision

**Known Cost**:
The sum of Product costs supported by current price evidence in one configured currency, excluding costs that remain unknown.
_Avoid_: Final cost, guaranteed price

## Constraints

**Hard Constraint**:
A user requirement or physical fact that the Designer cannot relax.
_Avoid_: Preference, optimization target

**Soft Preference**:
A user priority that may be traded against another preference when the trade-off is explained.
_Avoid_: Hard Constraint, optional noise

**Room Model**:
A description of trusted room geometry, openings, and their provenance.
_Avoid_: Room state, geometry JSON

## Conversation and workflow

**Conversation Thread**:
The saved user-visible conversation for one prototype session.
_Avoid_: Design persistence, revision history

**Root Action**:
The supported user intent that selects one workflow branch.
_Avoid_: Studio Operation, graph node

**Designer**:
The single model-driven role that proposes design direction, Product identities, placements, repairs, and answers using bounded context and catalog tools.
_Avoid_: Architect, Asset Curator, Spatial Planner, Design Reviewer

**Validation Issue**:
A deterministic factual finding that explains why a Candidate Design cannot become a Validated Candidate.
_Avoid_: Reviewer opinion, warning

**Candidate Size Issue**:
A repairable finding that a Candidate Design would require more Studio Operations than one Proposed Operation Batch permits.
_Avoid_: Validation Issue, operation implementation failure

## Studio change language

**Studio Operation**:
One typed, externally visible change to a Studio Design document. Public operation names retain `asset` and `entity` for compatibility, while domain language uses Product and Product Instance.
_Avoid_: Root Action, graph transition

**Proposed Operation Batch**:
An ordered set of Studio Operations derived from a Validated Candidate against one baseline revision.
_Avoid_: Full update, persisted change

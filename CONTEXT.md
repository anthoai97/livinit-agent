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

**Design Artifact**:
A typed, invocation-local design decision or evidence item exchanged between specialist roles. It has an identity and provenance but is not Conversation Thread memory or a persisted Design.
_Avoid_: Agent message, checkpointed Design, generic state payload

**Design Plan**:
The Architect's Design Artifact containing the Design Direction, stable Design Requirements, assumptions, and allowed trade-offs. It contains no catalog Product identity or placement coordinates.
_Avoid_: Prompt, Product Selection, Layout Proposal

**Design Requirement**:
A stable, identified statement derived from the user request, Baseline Design, or trusted system facts. It records its source, strength, category, and verification method.
_Avoid_: Prompt fragment, Review Finding

**Design Direction**:
The style, palette, materials, focal point, functional zones, and priorities that guide a Design.
_Avoid_: Style prompt, mood

**Curation Packet**:
A bounded, evidence-backed set of ranked Product candidates prepared by the Asset Curator for an Architect decision.
_Avoid_: RAG result, catalog dump, Product Selection

**Product Selection**:
The exact Product identities, quantities, and purposes chosen by the Architect from a Curation Packet for a Candidate Design. Deterministic hydration attaches authoritative Product Snapshots afterward.
_Avoid_: Selected assets, RAG result

**Layout Proposal**:
A proposed placement of exact Product Instances in a Room Model.
_Avoid_: Layout JSON, coordinates output

**Validation Report**:
The factual result of checking a Candidate Design against its spatial, Product, and budget constraints.
_Avoid_: Agent review, LLM validation

**Review Decision**:
The Design Reviewer's evidenced decision to approve a factually valid Candidate Design, approve it with advice, or request a targeted repair.
_Avoid_: Validation Report, aesthetic veto

**Review Finding**:
An evidenced Design Review observation tied to a Design Requirement, Hard Constraint, or Product-purpose mismatch. It is advisory unless it identifies a permitted blocking basis and responsible owner.
_Avoid_: Validation Issue, unsupported opinion

**Repair Directive**:
A typed instruction that routes actionable evidence to the responsible specialist and identifies which downstream Design Artifacts must be rebuilt.
_Avoid_: Retry prompt, complete workflow restart

**Preview**:
A visual representation rendered from a Validated Candidate or Baseline Design.
_Avoid_: Acceptance gate, review decision

**Known Cost**:
The sum of Product costs supported by current price evidence in one configured currency, excluding costs that remain unknown.
_Avoid_: Final cost, guaranteed price

## Constraints

**Hard Constraint**:
A user requirement or physical fact that the service cannot relax.
_Avoid_: Preference, optimization target

**Soft Preference**:
A user priority that may be traded against another preference when the trade-off is explained.
_Avoid_: Hard Constraint, optional noise

**Decision Required**:
A terminal outcome used when conflicting Hard Constraints require the caller to choose an explicit trade-off before another turn can continue.
_Avoid_: Automatic relaxation, Candidate failure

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

**Orchestrator**:
The deterministic workflow role that invokes specialists, validates typed handoffs, routes bounded repairs, and assembles the terminal result. It does not make model-driven design decisions.
_Avoid_: Orchestrator Agent, fifth specialist

**Architect**:
The specialist that owns the Design Plan, makes the final Product Selection from curated evidence, resolves design-level trade-offs, and answers bounded Design questions.
_Avoid_: General agent, Orchestrator

**Asset Curator**:
The specialist that uses authorized catalog Tools to prepare a Curation Packet. It does not make the final Product Selection.
_Avoid_: RAG node, Product selector

**Spatial Planner**:
The specialist that proposes a Layout Proposal for exact Product quantities within the Room Model.
_Avoid_: Geometry validator, layout fixer

**Design Reviewer**:
The specialist that reviews evidence against identified Design Requirements and may assign a supported issue to its responsible owner. It cannot override deterministic Validation.
_Avoid_: Validator, repair agent

**Context Builder**:
The deterministic workflow component that projects the bounded evidence required by one specialist invocation.
_Avoid_: Prompt concatenator, shared agent memory

**Skill**:
A trusted, project-owned instruction package that a permitted specialist may load on demand through progressive disclosure. A Skill guides use of already-authorized Tools and cannot grant new Tool access.
_Avoid_: Tool, agent, graph node, validation rule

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

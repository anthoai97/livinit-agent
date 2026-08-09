# Livinit Design

Livinit Design turns a room request into a validated, visual room design and supports later revisions to that design.

## Catalog and files

**Product**:
A furniture or decor item in the catalog that can be selected for a Design.
_Avoid_: Asset, furniture asset

**Product Instance**:
One occurrence of a selected Product in a Design.
_Avoid_: Selected asset, placed asset

**File Asset**:
An image, 3D model, or generated file that represents a Product or Design.
_Avoid_: Asset when referring to a Product

## Design evidence

**Design**:
The current accepted arrangement of a room, its selected Products, and its design direction.
_Avoid_: Pipeline output, generated payload

**Working Design**:
The current Design saved for one prototype Conversation Thread, without production persistence or revision history.
_Avoid_: Accepted Revision, backend Design

**Design Revision**:
A version of a Design created by a new design request or a later change.
_Avoid_: Run result, iteration output

**Design Change**:
A user request that modifies an Accepted Revision.
_Avoid_: Mutation, edit prompt

**Accepted Revision**:
The current Design Revision after Validation and Design Review permit automatic acceptance.
_Avoid_: Approved Revision, final pipeline output

**Design Artifact**:
A versioned design decision or evidence item exchanged during creation of a Design.
_Avoid_: Agent output, state payload

**Design Direction**:
The style, palette, materials, focal point, functional zones, and priorities that guide a Design Revision.
_Avoid_: Style prompt, mood

**Curation Packet**:
A small, evidence-backed set of coordinated Product candidates prepared for an Architect decision.
_Avoid_: RAG result, asset list, catalog dump

**Product Selection**:
The Products, quantities, purposes, and Product identities chosen by the Architect for a Design Revision.
_Avoid_: Selected assets, final RAG result

**Layout Proposal**:
A proposed placement of the exact Product Instances in a Room Model.
_Avoid_: Layout JSON, coordinates output

**Validation Report**:
The factual result of checking a Design Revision against its physical, Product, budget, and availability constraints.
_Avoid_: Agent review, LLM validation

**Availability Evidence**:
A timestamped fact about whether a Product can currently be obtained.
_Avoid_: Availability guess, catalog status

**Preview**:
A visual representation rendered from identified versions of the Room Model, Product Selection, and Layout Proposal.
_Avoid_: Render output, image result

**Review Decision**:
The Design Reviewer's evidenced decision to pass a Design Revision, request a targeted repair, or require a user decision.
_Avoid_: Validation Report, reviewer response

**Known Cost**:
The total of Product and service costs supported by current price evidence, excluding costs that remain unknown.
_Avoid_: Final cost, guaranteed price

## Design constraints

**Hard Constraint**:
A user requirement or physical fact that the service cannot relax without a user decision.
_Avoid_: Preference, optimization target

**Soft Preference**:
A user priority that the service can trade against another preference when it explains the trade-off.
_Avoid_: Hard Constraint, optional noise

**Room Model**:
A versioned description of the room's measured and inferred physical facts, with the source of each fact.
_Avoid_: Room state, geometry JSON

## Workflow roles

**Conversation Thread**:
The saved sequence of user interactions and current working Design for one prototype session.
_Avoid_: Revision history, shared agent transcript

**Orchestrator**:
The workflow role that maps a supported user action and current Design status to the next responsible owner.
_Avoid_: Orchestrator Agent, interior-design agent

**Architect**:
The design role that owns the Design Direction, furniture requirements, Product Selection, and design-level trade-offs.
_Avoid_: General agent, Orchestrator

**Asset Curator**:
The Product research role that prepares a Curation Packet from catalog evidence.
_Avoid_: RAG node, Product selector

**Spatial Planner**:
The design role that proposes placement relationships for exact Product Instances within a Room Model.
_Avoid_: Geometry validator, layout fixer

**Design Reviewer**:
The design role that judges Design coherence and assigns each issue to its responsible owner.
_Avoid_: Validator, repair agent

**Context Builder**:
The workflow role that prepares the bounded task evidence supplied to one specialist invocation.
_Avoid_: Prompt concatenator, shared agent memory

**Skill**:
A versioned, optional specialization added to one workflow role for a relevant task.
_Avoid_: Agent, graph node, validation rule

## Validation outcomes

**Blocking Issue**:
A physical invalidity, missing required Product, or violated hard constraint that prevents acceptance of a Design.
_Avoid_: Warning, soft failure

**Decision-Required Issue**:
A feasible trade-off that requires a choice from the user before the Design can continue.
_Avoid_: Blocking Issue, automatic fallback

**Advisory Issue**:
A non-blocking quality concern that does not make the Design invalid.
_Avoid_: Error, validation failure

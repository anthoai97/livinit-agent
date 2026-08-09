# Livinit Agent Workflow Redesign Specification

Status: design specification

Validated against the current Livinit pipeline and the official LangChain documentation and API reference on 2026-08-09.

## Problem Statement

People using Livinit want to turn a room brief into a coherent, purchasable, spatially valid design and then revise that design conversationally. The current pipeline already retrieves products, selects assets, generates and repairs layouts, renders previews, routes several user intents, and persists designs. However, those capabilities are coupled through predefined node arrays, a custom execution loop, broad mutable state, large catalog prompt payloads, and validation or retry behavior distributed across several stages.

This makes it difficult to understand which component owns each decision, give an agent only the context it needs, route a failed check to the correct repair owner, pause and resume user decisions consistently, preserve unaffected design decisions during revisions, and test the workflow as one observable product behavior.

The redesign must make the workflow simpler without discarding the current pipeline's valuable room geometry, catalog retrieval, product normalization, fit checks, collision and circulation calculations, rendering, persistence, route vocabulary, or existing product-facing contracts.

## Solution

Build a Decorator Agent workflow with LangGraph as the outer, stateful orchestrator. The graph will combine bounded LangChain agents with deterministic product implementations:

- The Architect owns the Design Brief, Design Direction, Furniture Program, final Product Selection, and design-level trade-offs.
- The Asset Curator searches and compares catalog products through compact catalog tools and produces a Curation Packet.
- The Spatial Planner turns accepted products and layout intent into a Layout Proposal by working with deterministic geometry tools.
- Deterministic Validation owns dimensions, fit, boundaries, collisions, circulation, clearances, budget, price evidence, and availability evidence.
- The Renderer creates a Preview only from an eligible design revision.
- The Design Reviewer judges the coherent result and assigns any issue to exactly one repair owner.
- The Orchestrator reads workflow status and issue ownership, selects the next bounded action, manages retries, interrupts for necessary user input, and finalizes accepted revisions.

The redesign will keep four information channels separate: Decorator Graph State, each specialist's internal Agent State, invocation-scoped Runtime Context, and runnable configuration. Agents receive compact, projected messages rather than the entire workflow state or catalog. They return validated structured artifacts. The graph stores artifact references and control fields rather than duplicating large artifact bodies.

The migration will be incremental. Existing deterministic capabilities will first be wrapped behind stable ports and run inside the outer graph. Custom agent loops and large mutable state will then be replaced one bounded specialist at a time.

## User Stories

1. As a person decorating a room, I want to describe the room in my own words, so that I do not need to understand the internal design workflow.
2. As a person decorating a room, I want the system to identify my desired style, so that the result has a coherent visual direction.
3. As a person decorating a room, I want the system to understand how I live in the room, so that the design supports real activities rather than only looking attractive.
4. As a person decorating a room, I want required furniture and quantities recorded explicitly, so that must-have items are not silently omitted.
5. As a person decorating a room, I want exclusions and disliked products recorded explicitly, so that rejected ideas do not reappear in later revisions.
6. As a person decorating a room, I want hard constraints distinguished from preferences and inferred assumptions, so that the system does not trade away a requirement without telling me.
7. As a person decorating a room, I want the system to ask only when a missing fact blocks a safe decision, so that the experience remains efficient without inventing room facts.
8. As a person decorating a room, I want the room's walls, ceiling, openings, utilities, and fixed elements represented accurately, so that the design reflects the actual space.
9. As a person decorating a room, I want uncertain measurements identified with their confidence and source, so that I know when a measurement should be confirmed.
10. As a person decorating a room, I want doorways and walking paths protected, so that the proposed room remains usable.
11. As a person decorating a room, I want windows, curtains, outlets, vents, and other utilities kept usable, so that furniture does not obstruct fixed room functions.
12. As a person decorating a room, I want a clear Design Direction covering palette, materials, focal point, zones, and priorities, so that product and layout choices follow one concept.
13. As a person decorating a room, I want wall, wood, fabric, and flooring choices coordinated, so that the result feels intentional.
14. As a person decorating a room, I want furniture roles defined before products are searched, so that catalog retrieval answers the design need instead of returning arbitrary similar products.
15. As a person decorating a room, I want a small number of relevant product options, so that I can understand the trade-offs without reviewing a catalog dump.
16. As a person decorating a room, I want product recommendations backed by exact dimensions, price, availability, and match evidence, so that I can make a practical decision.
17. As a person decorating a room, I want availability evidence to include freshness, so that stale catalog information is not presented as current fact.
18. As a person decorating a room, I want candidate products coordinated as a set, so that individually attractive pieces still work together.
19. As a person decorating a room, I want the Architect to make the final composition decision, so that catalog similarity alone does not determine my room design.
20. As a person decorating a room, I want each selected product to have a purpose and rationale, so that I understand why it belongs in the room.
21. As a person decorating a room, I want exact product dimensions checked before placement or purchase, so that unsuitable pieces are replaced early.
22. As a person decorating a room, I want delivery, installation, and contingency allowances represented when those facts are available, so that the budget reflects more than product sticker prices.
23. As a person decorating a room, I want the total design checked against my budget deterministically, so that arithmetic is not left to model judgment.
24. As a person decorating a room, I want over-budget designs routed for targeted product replacement, so that the system tries to preserve the design instead of starting over.
25. As a person decorating a room, I want every selected product instance placed or explicitly reported as unplaceable, so that missing furniture cannot be hidden in a preview.
26. As a person decorating a room, I want furniture placement to honor focal relationships and functional zones, so that the layout supports the design intent.
27. As a person decorating a room, I want collision and boundary checks calculated deterministically, so that the result does not depend on a model estimating geometry from text.
28. As a person decorating a room, I want circulation and opening clearances calculated deterministically, so that a visually plausible layout is also usable.
29. As a person decorating a room, I want a spatial failure sent back to the Spatial Planner, so that only placement is repaired when the products remain suitable.
30. As a person decorating a room, I want an oversized or unavailable product sent back to the Asset Curator, so that placement logic is not asked to solve a catalog problem.
31. As a person decorating a room, I want a style or composition problem sent back to the Architect, so that design intent is repaired by its owner.
32. As a person decorating a room, I want irreconcilable requirements presented as a clear choice, so that I remain in control of real trade-offs.
33. As a person decorating a room, I want retry limits and fallback behavior, so that the system cannot loop indefinitely without explaining the obstacle.
34. As a person decorating a room, I want a mood board or 3D Preview after factual checks pass, so that I can judge the overall result visually.
35. As a person decorating a room, I want visual review to consider the brief and deterministic Validation Report together, so that appearance does not override known physical facts.
36. As a person decorating a room, I want every review issue supported by evidence and assigned to one owner, so that revisions have a specific purpose.
37. As a person decorating a room, I want to approve or reject a proposed revision, so that the accepted design remains under my control.
38. As a person decorating a room, I want an interrupted design run to resume from the same saved revision, so that I do not lose completed work while making a decision.
39. As a returning user, I want to move an existing product without reselecting all products, so that a small spatial edit stays small.
40. As a returning user, I want to replace an existing product without redesigning unrelated areas, so that accepted decisions remain stable.
41. As a returning user, I want to add or remove a product role, so that the design can evolve with my needs.
42. As a returning user, I want recommendations without automatically applying them, so that browsing and design mutation remain distinct actions.
43. As a returning user, I want multiple layout options using the same accepted products, so that I can compare arrangements without changing the composition.
44. As a returning user, I want to apply one chosen layout option, so that the selected option becomes the next design revision.
45. As a returning user, I want to change colors or materials while preserving unaffected products and placements, so that cosmetic edits do not cause unnecessary churn.
46. As a returning user, I want to ask questions about the current design without triggering a mutation, so that explanation and editing remain separate outcomes.
47. As a returning user, I want each revision to record what changed and what remained locked, so that I can trust conversational editing.
48. As a returning user, I want later revisions to reference the latest accepted artifacts, so that stale layouts or product selections are not revived accidentally.
49. As a user, I want progress updates that describe the current product phase, so that a long-running design does not appear stuck.
50. As a user, I want technical failures translated into a concrete recovery message, so that internal implementation details do not become my responsibility.
51. As a user, I want previews and final designs tied to a specific revision, so that I never approve an image produced from different products or geometry.
52. As a product operator, I want every model call, tool call, artifact version, route, retry, interrupt, and validation result traceable, so that failed runs can be diagnosed.
53. As a product operator, I want token, latency, and monetary cost recorded per specialist and workflow stage, so that quality and cost can be optimized together.
54. As a product operator, I want retrieval scores and catalog diagnostics kept in traces rather than product-domain objects, so that operational metadata does not pollute stable contracts.
55. As a product operator, I want the workflow to support the existing answer, preview, mutation, blocked, and failed outcomes, so that migration preserves established product behavior.
56. As a product operator, I want generated designs and revisions persisted idempotently, so that retries do not create conflicting design history.
57. As an engineer, I want one typed owner for each artifact, so that responsibility is clear when a contract changes.
58. As an engineer, I want the outer workflow State separate from specialist Agent State, so that agent transcripts do not become shared product state.
59. As an engineer, I want invocation dependencies supplied through Runtime Context, so that tools are testable and do not rely on global clients.
60. As an engineer, I want checkpoint configuration kept separate from model-visible messages, so that execution metadata does not consume model context.
61. As an engineer, I want specialist responses validated against one artifact schema, so that downstream nodes do not parse arbitrary model prose.
62. As an engineer, I want catalog and geometry tools to return compact decision evidence, so that context usage remains controlled.
63. As an engineer, I want large records and operational metadata kept outside model-visible tool content, so that context is not dominated by irrelevant data.
64. As an engineer, I want existing deterministic geometry and rendering logic wrapped behind stable ports, so that the migration does not rewrite proven domain behavior unnecessarily.
65. As an engineer, I want existing route behavior preserved through compatibility scenarios, so that the new graph can replace orchestration incrementally.
66. As an engineer, I want optional skills versioned and traceable, so that specialization changes can be evaluated independently from the base agent.
67. As an engineer, I want placeholder skills excluded from executable context, so that undeveloped ideas cannot silently affect production behavior.
68. As an engineer, I want deterministic skill activation initially, so that the same confirmed facts select the same specialization.
69. As an engineer, I want model providers hidden behind LangChain model abstractions, so that adopting `create_agent` does not require changing the current model provider.
70. As an engineer, I want the workflow evaluated at its compiled public boundary, so that tests assert user-visible outcomes instead of graph implementation details.

## Implementation Decisions

1. **Framework stack:** LangGraph will own the outer workflow, durable State, routing, checkpointing, streaming, interrupts, and repair loops. LangChain `create_agent` will provide the bounded model-and-tool harness inside specialist nodes. Ordinary Python will own deterministic calculations, rendering, persistence, context projection, and routing rules. LangSmith will be introduced for graph-level tracing and evaluation. Deep Agents is deferred.

2. **Orchestrator responsibility:** The Orchestrator is the graph control layer, not a general interior-design agent. It chooses the next owner from explicit workflow status, artifact availability, issue ownership, retry policy, and approval state. A constrained model classifier may assist with ambiguous new user turns, but model output must resolve into a supported route contract before execution.

3. **Product process:** The workflow covers brief interpretation, room modeling, circulation planning, design direction, furniture programming, catalog curation, product selection, spatial planning, factual validation, rendering, visual review, approval, persistence, and conversational revision.

4. **Bounded agents:** The initial specialist set is Architect, Asset Curator, Spatial Planner, and Design Reviewer. Specialists own design judgment only. Room modeling, validation, rendering, and persistence remain deterministic implementations.

5. **Agent composition:** Each specialist will be built as a separate `create_agent` harness and invoked from a LangGraph wrapper node. This follows the documented custom-workflow composition instead of creating one agent with every product capability.

6. **Three state contracts plus configuration:** Decorator Graph State, specialist Agent State, and Runtime Context are distinct interfaces. Runnable configuration remains a fourth execution channel. A thread identifier scopes checkpoint history; per-run context supplies dependencies and identity; prompt-visible messages contain the evidence the model must reason about.

7. **Decorator Graph State:** The outer State contains workflow identity, current goal and phase, artifact references and statuses, open issue references, repair owner, retry counts, pending approval, and terminal outcome. It does not contain service objects, callbacks, full catalog records, raw embeddings, image bytes, complete agent transcripts, or multiple mutable copies of artifact bodies.

8. **Specialist Agent State:** The normal specialist input is a bounded `messages` update. The internal messages and tool transcript remain private to that specialist execution and its checkpointer or trace. They are not copied wholesale into Decorator Graph State.

9. **Runtime Context:** Invocation-scoped identities, artifact-reader access, catalog and geometry dependencies, policy versions, and selected skill identifiers are passed through a typed runtime context. Runtime context is dependency injection for tools and middleware; it is not assumed to be visible to the model. Any fact required for reasoning must be deliberately projected into messages or injected through middleware.

10. **Structured handoff:** Each specialist uses one typed response format that corresponds to its owned artifact. The graph wrapper extracts the validated `structured_response`, persists it, and returns only a small State patch. Pydantic schemas or explicitly selected structured-output strategies will be used; raw schema dictionaries will not rely on ambiguous automatic strategy selection.

11. **Artifact model:** The shared domain artifacts are Design Brief, Room Model, Design Direction, Furniture Program, Curation Packet, Product Selection, Layout Proposal, Validation Report, Preview, and Review Decision. Artifacts are immutable once accepted. A new version records the artifact it supersedes, input artifact versions, provenance, creation status, and owning component.

12. **Context Builder:** Before each specialist invocation, a deterministic Context Builder projects one work order, the current user evidence, only the necessary accepted artifact summaries, ordered constraints, active skill content, new repair evidence, and observable completion criteria. The current user turn remains verbatim. Confirmed, inferred, and unknown facts remain distinguishable.

13. **Catalog and RAG boundary:** Catalog retrieval moves behind tools owned by the Asset Curator harness. Search, filter, product inspection, price lookup, availability lookup, and comparison return compact decision-relevant views and stable catalog identities. Complete catalog records remain in catalog or artifact storage.

14. **Removal of redundant RAG payloads:** The redesign has no `assets_csv` field and does not put full `assets_data` collections into Decorator Graph State. Product descriptions are normalized into one canonical description. Retrieval score, retrieval query, category discovery, exclusions, top-up behavior, and result limits belong to a retrieval trace or retrieval artifact rather than the stable product object.

15. **Product facts:** A candidate view exposes only the identity, role, name, canonical description, exact dimensions, price and currency, availability and freshness, decision-relevant colors, materials, style, product image reference, model reference when needed, and compact match evidence. Operational URLs and redundant source fields remain behind the catalog adapter unless a downstream implementation requires them.

16. **Tool result discipline:** Model-visible tool content is compact and sufficient for the assigned decision. Stable IDs, raw provider payloads, retrieval diagnostics, and other application-only data may be retained outside model-visible content. Tool output must preserve provenance for measured dimensions, prices, and availability.

17. **Architect ownership:** The Architect interprets the brief, declares assumptions and blockers, establishes the Design Direction, defines furniture roles and quantities, approves the Product Selection, defines layout relationships without calculating geometry, and resolves style or composition repair requests.

18. **Asset Curator ownership:** The Asset Curator searches and compares products, returns coordinated candidate sets, reports rejected near-matches and unsatisfied constraints, and repairs oversized, unavailable, mismatched, or over-budget selections. It proposes products but does not own the final composition.

19. **Spatial Planner ownership:** The Spatial Planner creates or repairs layout intent for exact product instances. Deterministic geometry tools own coordinate generation, intersection, boundary, clearance, attachment, and path calculations. If no feasible placement exists, the Planner produces a product-replacement issue rather than inventing a fit.

20. **Deterministic Validation:** One normalized Validation Report covers product dimensions, room fit, room boundaries, product collisions, protected circulation, door and window clearances, utilities, budget arithmetic, price evidence, availability evidence, and required-instance completeness. Validation facts cannot be rewritten by an agent.

21. **Issue ownership:** Every blocking issue has a type, severity, evidence, artifact version, exactly one repair owner, retryability, and preserved decisions. Product, price, availability, and size issues route to the Asset Curator. Spatial issues route to the Spatial Planner. Intent, palette, composition, or requirement-priority issues route to the Architect. Missing measurements or irreconcilable hard constraints route to the user through the Orchestrator. Technical failures route to the owning implementation.

22. **Repair routing:** Graph conditional edges replace node-index rewinds. Repair work orders contain only the issue, affected artifact references, locked decisions, allowed change scope, and completion criteria. Each repair creates a new artifact version and is revalidated before progressing.

23. **Retry policy:** Retries are counted per issue and owner, not as a single global layout counter. Retries must be bounded. Exhaustion produces either the best explicitly qualified alternative, a necessary user decision, or a terminal failure with a concrete reason; it never silently continues as if validation passed.

24. **Rendering eligibility:** The Renderer is an execution node, not an agent. It renders only the design revision identified by the workflow and records the exact Room Model, Product Selection, and Layout Proposal versions used. Rendering failures are technical issues and do not become design judgments.

25. **Design review:** The Design Reviewer receives the accepted brief and direction, selected products, layout summary, deterministic Validation Report, intended revision delta, and Preview. It returns pass, targeted repair, user decision, or technical failure. It cannot override deterministic failures or directly rewrite another owner's artifact.

26. **Human interaction:** LangGraph interrupts and a durable checkpointer will support approval, missing measurements, fit trade-offs, and irreconcilable constraints. Interrupt payloads are JSON-serializable product questions. Resume uses the same thread identity and must account for node re-execution by keeping pre-interrupt effects idempotent.

27. **Revisions:** A revision contains a requested change set plus locked decisions. The Context Builder supplies only affected artifacts and necessary dependencies. The Reviewer checks unnecessary-change rate, and finalization rejects mismatched artifact versions.

28. **Route compatibility:** The redesign preserves the product meanings of new design, move product, replace product, recommend product, add product, remove product, request layout options, apply layout option, change finishes, design question, general feedback, and navigation. Routes remain separate from terminal outcomes and persistence policy.

29. **Persistence:** Persistence is explicit, idempotent, and owned by deterministic code. Finalization verifies artifact lineage and validation eligibility before writing a design revision. Existing Studio design identities and public create/update contracts remain compatible during migration.

30. **Skills:** Skills are optional, versioned, prompt-driven specializations attached to an existing specialist. They do not own graph nodes, artifacts, tools, transitions, schemas, or hard validation. The initial registry contains placeholders only; no placeholder is loaded into executable context.

31. **Skill activation:** The first implementation selects active skills deterministically from confirmed brief facts and the current work order. Activation records skill identity and version in traces. Agent-selected `load_skill` behavior may be reconsidered after the registry is large and evaluation demonstrates that deterministic activation is insufficient.

32. **Model provider:** The redesign may continue using the current Gemini provider through LangChain's model integration. The framework decision does not require changing model provider. Provider-specific behavior stays behind the specialist harness and structured-output strategy.

33. **Observability:** LangSmith traces the compiled workflow, specialist agents, tool calls, structured outputs, artifact references, validation results, repair routes, interrupts, latency, token use, and cost. Existing Langfuse and usage accounting may run during migration until parity is established; tracing replacement is not a prerequisite for the domain contracts.

34. **Migration approach:** First define artifacts, ports, and the compiled graph boundary. Next wrap the current room, catalog, geometry, rendering, persistence, and route capabilities. Then run existing capabilities under LangGraph, normalize validation and issue routing, replace custom asset-selection and layout-agent loops one specialist at a time, move large bodies to artifact storage, and activate skills only after core behavior is stable.

35. **Retained current capabilities:** Existing deterministic room geometry, catalog normalization, retrieval implementation, fit and clearance calculations, collision and circulation checks, renderer, route vocabulary, persistence mapping, usage accounting, and scenario fixtures are migration assets. Their interfaces may be adapted, but their proven domain behavior is not to be rewritten blindly.

36. **Replaced current seams:** Predefined node-array execution, the custom mutable-state while-loop, node-index rewind repair, broad state access, CSV prompt injection, duplicated full catalog payloads, custom model/tool loop plumbing, scattered issue flags, and parallel mutable layout fields are replaced by explicit graph, artifact, context, and issue contracts.

37. **No autonomous subagent delegation:** The core design is a known workflow with known artifact owners. Specialist agents are graph nodes, not dynamically spawned subagents. Autonomous research or delegation may be designed later as a bounded subsystem if the product requires open-ended retailer research or multi-room planning.

## Testing Decisions

1. The primary test seam is the compiled Decorator workflow invoked through its public request and resume interface. Catalog, geometry, renderer, artifact repository, persistence, clock, and model harnesses are replaced with controlled fakes. Tests assert observable artifacts, routes, interrupts, terminal outcomes, and persisted revisions rather than internal node order or prompt wording.

2. This high-level seam should cover a complete new-design flow from brief through finalized revision, including the exact artifact lineage and a Preview tied to the validated inputs.

3. The same seam should cover conversational revisions: move, replace, recommend without apply, add, remove, layout options, apply option, finish change, design question, feedback, and navigation.

4. Repair tests should inject one deterministic validation issue at a time and assert that it routes to exactly one correct owner while unaffected artifact versions remain locked.

5. Retry tests should assert per-issue limits, idempotent repeated execution, escalation to a user decision, and terminal behavior when no repair is possible.

6. Interrupt tests should assert saved State, stable thread identity, JSON-serializable question payloads, successful resume, and absence of duplicated pre-interrupt side effects.

7. Artifact contract tests should validate ownership, immutability, supersession, input-version lineage, provenance, and rejection of incompatible or stale references.

8. Specialist harness contract tests should supply deterministic model outputs and assert that projected messages, Runtime Context, runnable configuration, and `structured_response` remain separate. They should not assert hidden model reasoning or exact prose unless prose is itself a public contract.

9. Catalog-tool contract tests should verify compact results, exact dimensions, normalized price and currency, availability freshness, stable identities, provenance, and exclusion of raw catalog dumps from model-visible content.

10. Geometry-tool and Validation Report tests should use numeric fixtures for rotated dimensions, boundaries, collisions, opening clearances, circulation paths, required instances, and budget arithmetic. These facts should be asserted exactly without an LLM judge.

11. Renderer contract tests should prove that the Preview manifest references the same Room Model, Product Selection, and Layout Proposal versions accepted by validation.

12. Revision-scope tests should assert that a targeted request changes only allowed artifacts and that the Reviewer flags unnecessary changes.

13. Skills tests are deferred until a placeholder becomes active. Each active skill will require positive activation, negative activation, conflict, version trace, and no-skill baseline evaluation cases.

14. LangSmith evaluations should measure brief compliance, hard-constraint preservation, correct repair ownership, budget correctness, spatial validity, availability freshness, unnecessary-change rate, reviewer agreement, token use, cost, and latency.

15. Existing offline Studio contract fixtures are prior art for public schema and persistence compatibility. Existing room-design scenarios are prior art for geometry, fit, circulation, product-count, and visual regression behavior. Existing multi-turn orchestrator scenarios are prior art for route and revision compatibility.

16. Migration parity tests should run equivalent controlled scenarios through the current execution path and the new graph, compare product outcomes rather than internal traces, and explicitly approve any intentional behavior change.

17. Tests should not require live retailer, model, tracing, or persistence services unless they are marked integration or evaluation runs. The default contract suite must be deterministic and runnable offline.

## Out of Scope

- Production implementation of the graph or specialist agents in this specification phase.
- Detailed prompt content for any placeholder skill.
- Activating a skill before trigger, conflict, versioning, and evaluation rules are defined.
- Replacing proven geometry, room extraction, renderer, or Studio persistence behavior solely because the orchestrator changes.
- Adopting Deep Agents for the core workflow.
- Dynamic subagent spawning, autonomous task planning, a virtual filesystem, or agent code execution.
- Open-ended research across arbitrary external retailers.
- Multi-room or whole-home coordination beyond a later bounded extension.
- Purchasing, payment, delivery booking, contractor scheduling, or installation execution.
- UI redesign beyond the request, progress, interrupt, Preview, recommendation, and approval contracts required by the workflow.
- Selecting a different model provider as part of the framework migration.
- Immediate removal of existing Langfuse traces before LangSmith parity is demonstrated.
- Storing private model reasoning as a product artifact.
- Treating retrieval cosine similarity as a product quality score.
- Guaranteeing price or availability beyond the recorded evidence timestamp.

## Further Notes

The official documentation cross-check confirms the framework choice:

- LangChain describes `create_agent` as a configurable harness for prompts, tools, middleware, Agent State, Runtime Context, checkpointers, interrupts, and structured output: https://docs.langchain.com/oss/python/langchain/agents
- The API reference confirms that `create_agent` returns a compiled StateGraph, accepts `context_schema`, checkpointer and interrupt options, runs the model/tool loop, and exposes structured output when configured: https://reference.langchain.com/python/langchain/agents/factory/create_agent
- LangChain's custom-workflow guidance explicitly supports invoking a LangChain agent inside a LangGraph node: https://docs.langchain.com/oss/python/langchain/multi-agent/custom-workflow
- LangGraph is documented as the low-level orchestration runtime for durable execution, streaming, persistence, human-in-the-loop, and workflows mixing deterministic and model-driven steps: https://docs.langchain.com/oss/python/langgraph/overview
- Runtime Context is documented as per-run dependency injection for tools and middleware and is distinct from checkpoint configuration: https://docs.langchain.com/oss/python/langchain/runtime
- Structured responses are returned under `structured_response` when `response_format` is configured: https://docs.langchain.com/oss/python/langchain/structured-output
- LangGraph interrupts save graph State and resume through a stable thread identity; node re-execution makes idempotency an explicit design requirement: https://docs.langchain.com/oss/python/langgraph/interrupts
- LangChain documents skills as lightweight, prompt-driven progressive disclosure for an existing agent, matching the decision to keep them separate from graph ownership and hard validation: https://docs.langchain.com/oss/python/langchain/multi-agent/skills

One documentation edge case is intentionally resolved conservatively: generic API prose and the dedicated structured-output guide differ on whether a raw JSON Schema dictionary is automatically wrapped. The implementation will use a typed schema or an explicit strategy instead of depending on ambiguous raw-dictionary handling.

The comparison with the current pipeline changes the migration strategy, not the target architecture. Livinit already has an intent classifier, explicit route profiles, custom node contracts, an execution and feedback loop, deterministic spatial checks, catalog retrieval, rendering, persistence, usage accounting, and scenario coverage. The redesign consolidates ownership and replaces orchestration, State, context, and repair seams while retaining those domain capabilities behind adapters.

The requested local specification is the publication target for this `to-spec` run. No external issue was created.

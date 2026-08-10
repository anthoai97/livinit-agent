# Livinit Agent First-Slice Specification

Status: implementation-ready.

## Goal

Prove the smallest valuable browser-to-agent workflow:

1. Start from a caller-owned rectangular Studio Design document.
2. Create one catalog-backed room Design from a natural-language brief.
3. Move existing Product Instances in a follow-up turn.
4. Answer a question about the current Design.
5. Reject unsupported or unsafe requests without changing the Design.
6. Preserve conversation continuity across a process restart.

The prototype proves the deep Design Conversation Module, deterministic factual checks, Product hydration, granular Studio Operations, and LangGraph thread persistence. It does not implement the complete long-term product workflow.

## First-slice flow

```text
User Turn + authoritative baseline
  -> Root Action classifier
  -> one Designer agent with Product tools
  -> deterministic Product hydration and Candidate construction
  -> deterministic Validation
  -> at most one complete Designer repair
  -> deterministic Studio Operation diff
  -> optional top-down Preview
  -> terminal result
```

Happy path: two model-driven stages, one classifier invocation and one Designer invocation. A `create_agent` invocation may require multiple provider model requests around Product tool calls, so the Designer is capped at three model requests and six Product tool calls per invocation. The one repair permits one additional bounded Designer invocation.

## Supported Root Actions

- `new_design`
- `move_product_instances`
- `design_question`
- `unsupported_or_unclear`

`new_design` requires a valid rectangular baseline with no Product Instances. `move_product_instances` requires every target Product Instance to exist. `design_question` never produces Studio Operations. `unsupported_or_unclear` returns a clear non-mutating result.

Product replacement is the next action after this slice. Recommendations, layout alternatives, Product add/remove, material and surface edits, Room changes, Studio Configuration changes, and budget changes are deferred.

## Caller contract

Each user turn supplies:

- Stable `thread_id` through Agent Server thread configuration.
- Non-empty user message, preserved verbatim.
- Complete authoritative `studio-design.v2` baseline document.
- Non-negative baseline revision.
- Optional USD maximum budget.

The baseline is the only source of truth for Room, Product, placement, appearance, and Studio facts. The Module does not maintain another accepted Design.

The Conversation Thread checkpoints only:

- User-visible conversation messages.
- Confirmed constraints and design intent not represented by the baseline.
- Last observed baseline revision and canonical digest.
- Current Root Action and compact result metadata.

A Candidate Design exists only during one run. It is not promoted to an internal Working Design.

## Results

The graph returns exactly one terminal result:

### `validated_candidate`

Contains:

- Root Action.
- Baseline revision.
- Proposed Operation Batch.
- Passing Validation Report.
- Candidate summary and Known Cost.
- Optional Preview result.
- User-facing response.

`validated_candidate` means deterministic Validation passed. It does not mean the backend persisted the operations. The caller or existing backend owns persistence and stale-revision rejection.

### `answer`

Contains a bounded answer about the Baseline Design and no operation batch.

### `no_change`

Explains that the requested mutating action is already satisfied by the Baseline Design and contains no operation batch.

### `unsupported`

Explains that the request is outside the first slice or lacks safe target information. It does not mutate the Design.

### `invalid_input`

Contains a stable code for a malformed baseline, unsupported Room, stale baseline revision, or same-revision digest conflict. Input validation happens before classification and produces no operation batch.

### `validation_failed`

Contains the final Validation Issues after one complete repair attempt. It contains no operation batch.

### `run_failed`

Contains a stable error code and safe message for model, catalog transport, checkpoint, or unexpected operation-diff failures. A model-selected Product identity that cannot be hydrated is a deterministic proposal issue, not a catalog transport failure.

Pydantic input, output, Product, and Studio Operation models become the executable Interface and JSON Schema source. Documentation describes semantics and does not duplicate every generated field.

## Designer

Use one LangChain `create_agent` with one model configuration, bounded context, Product tools, and task-specific structured output.

Apply `ModelCallLimitMiddleware(run_limit=3, exit_behavior="error")` and a global `ToolCallLimitMiddleware(run_limit=6, exit_behavior="error")`. A limit failure returns `run_failed` and never yields a partial Candidate.

For `new_design`, the Designer returns:

- Design Direction.
- Product identities, quantities, and purposes.
- One placement per proposed Product Instance.
- Assumptions and Soft Preference trade-offs.

For `move_product_instances`, it returns only target placement changes and preserved target evidence.

For `design_question`, it returns an answer and referenced baseline evidence.

For `new_design`, the model may propose Product identities returned by its tools. Deterministic code freshly hydrates every model-selected identity, rejects invented Products, attaches Product Snapshots, constructs the Candidate Design, and owns every factual check. A move preserves Product facts from the authoritative baseline and does not reselect its targets from the catalog.

## Repair

When the first proposal fails Product hydration, Candidate construction, or Validation:

1. Return all deterministic issues to the same Designer with the baseline and prior proposal.
2. Request one complete replacement Candidate proposal.
3. Hydrate and validate once more.
4. Return `validation_failed` if the replacement still fails.

There are no issue fingerprints, owner groups, targeted downstream invalidation, or per-owner retry budgets in the first slice.

## Preview and review

Preview runs after Validation and is non-blocking. A Preview failure is reported inside `validated_candidate`; it does not invalidate the Candidate.

There is no Design Reviewer model in the first slice. Review becomes a separate advisory or blocking capability only after measured evaluation demonstrates useful catches and an acceptable false-rejection rate.

## Studio Operations

Model all eight existing operation shapes for compatibility:

- `asset_add`
- `asset_remove`
- `asset_transform`
- `asset_replace`
- `asset_material_patch`
- `surface_finish_set`
- `room_geometry_patch`
- `studio_state_patch`

The deterministic diff initially needs to emit:

- `asset_add` and optional `studio_state_patch` for `new_design`.
- `asset_transform` for `move_product_instances`.

The Designer never constructs operation objects. The Proposed Operation Batch carries `base_revision`; persistence remains outside the Module. Strict acknowledgement state is deferred to web/backend integration.

## Runtime

- Python 3.11.
- One configurable model, initially Google GenAI/Gemini.
- LangGraph Agent Server and LangSmith Studio as the only prototype runtime surface.
- No custom FastAPI or SSE transport.
- Agent Server-managed persistence for local server runs.
- A graph factory that can compile with `AsyncSqliteSaver` for the explicit restart integration test.
- In-memory model and catalog fakes for deterministic tests.
- No placeholder Skills, per-role model settings, finish resolver, or future-only State fields.

Official framework references:

- [LangChain agents](https://docs.langchain.com/oss/python/langchain/agents)
- [Structured output](https://docs.langchain.com/oss/python/langchain/structured-output)
- [Model and tool call limits](https://docs.langchain.com/oss/python/langchain/middleware/built-in#model-call-limit)
- [LangGraph persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
- [LangGraph local Agent Server](https://docs.langchain.com/oss/python/langgraph/studio#set-up-local-agent-server)

## Acceptance scenarios

Executable tests, not Markdown examples, own concrete payload fixtures.

Required scenarios:

1. New Design produces a valid `asset_add` batch from an empty room baseline.
2. Every selected Product identity is freshly hydrated into an exact Product Snapshot.
3. An invented or ineligible Product identity becomes a deterministic issue and receives no more than the one allowed repair.
4. A spatially invalid first proposal receives one whole-candidate repair.
5. A second invalid proposal returns `validation_failed` with no operations.
6. Move changes only the targeted Product Instances and returns one `asset_transform` per changed target.
7. Design question returns an answer and no operations.
8. Unsupported action returns `unsupported` and no operations.
9. An already-satisfied move returns `no_change` and no operations.
10. Malformed, non-rectangular, stale, or conflicting baseline input returns `invalid_input` before classification.
11. Preview failure still returns `validated_candidate` with Preview failure evidence.
12. Reapplying the resolved operation batch to the baseline reproduces the Candidate Design.
13. A stale operation batch is rejectable by its `base_revision`; the Module performs no rebase.
14. Conversation facts and design intent restore through SQLite after process restart.
15. All eight Studio Operation Pydantic schemas match the current public contract.
16. Product retrieval exposes no credentials, raw rows, embeddings, or unsupported stock claims.
17. Classifier and Designer runs stop at their documented model and Product-tool budgets.

## Implementation order

1. **Contracts:** package scaffold, Pydantic Studio/Product/result/operation models, and operation reduction characterization tests.
2. **Facts:** Product hydration, Room normalization, deterministic Validation, and focused unit tests.
3. **Catalog:** Product tools over an in-memory catalog, then the real RAG/catalog Adapter.
4. **Designer:** one `create_agent` with scripted-model tests for new Design, move, question, and repair.
5. **Graph:** classifier and four deterministic branches with minimal thread State.
6. **Persistence:** Agent Server thread verification and direct SQLite restart integration test.
7. **Presentation:** deterministic operation diff and optional top-down Preview.
8. **Live smoke:** one new Design and one move using the configured model and real catalog.

Each step is complete only when its observable contract tests pass. Product replacement begins only after the first slice passes end to end.

## Out of Scope

- Additional Root Actions beyond the four listed above.
- Multi-specialist Architect, Curator, Planner, and Reviewer roles.
- Targeted repair scheduling and artifact invalidation graphs.
- Decision interrupts and approval workflows.
- Blocking Preview or Design Review.
- Custom FastAPI/SSE transport.
- Production backend persistence and strict acknowledgement protocol.
- Authentication, billing, production concurrency, history, undo, and redo.
- Stock Availability Evidence and currency conversion.
- Non-rectangular rooms, room scans, mesh collision, circulation, and non-floor support validation.
- Active Skills, Deep Agents, and per-role model configuration.

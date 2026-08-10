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
7. Select OpenAI, Google Gemini, or Anthropic Claude from one tracked model-profile configuration
   without changing Agent code.

The prototype proves the deep Design Conversation Module, deterministic factual checks, Product hydration, granular Studio Operations, and LangGraph thread persistence. It does not implement the complete long-term product workflow.

## First-slice flow

```text
User Turn + authoritative baseline
  -> Root Action classifier
  -> one Designer agent with Product tools
  -> deterministic Product hydration and Candidate construction
  -> Candidate evaluation: factual Validation, one operation diff, replay
  -> at most one complete repair loop for factual or batch-size issues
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
- Last observed baseline revision.
- Last observed baseline canonical digest.

Messages are appended and baseline markers are updated by deterministic graph code. Models cannot mutate thread State. Root Action, proposals, Candidates, Validation Reports, operation batches, and result metadata remain invocation-local.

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

`validated_candidate` means factual Validation passed and the exact returned operation batch reproduced the Candidate during replay verification. It does not mean the backend persisted the operations. The caller or existing backend owns persistence and stale-revision rejection.

### `answer`

Contains a bounded answer about the Baseline Design and no operation batch.

### `no_change`

Explains that the requested mutating action is already satisfied by the Baseline Design and contains no operation batch.

### `unsupported`

Explains that the request is outside the first slice or lacks safe target information. It does not mutate the Design.

### `invalid_input`

Contains a stable code for a malformed baseline, unsupported Room, stale baseline revision, or same-revision digest conflict. Input validation happens before classification and produces no operation batch.

### `candidate_failed`

Contains the final factual Validation Issues or Candidate Size Issue after one complete repair attempt. It contains no operation batch.

### `run_failed`

Contains a stable error code and safe message for model, catalog transport, checkpoint, or unexpected operation-diff failures. A model-selected Product identity that cannot be hydrated is a deterministic proposal issue, not a catalog transport failure.

Pydantic input, output, Product, and Studio Operation models become the executable Interface and JSON Schema source. Documentation describes semantics and does not duplicate every generated field.

## Designer

Use one LangChain `create_agent` with one process-wide selected model profile, bounded context,
Product tools, and task-specific structured output. The classifier and Designer use the same
selected profile.

Apply `ModelCallLimitMiddleware(run_limit=3, exit_behavior="error")` and a global `ToolCallLimitMiddleware(run_limit=6, exit_behavior="error")`. A limit failure returns `run_failed` and never yields a partial Candidate.

For `new_design`, the Designer returns:

- Design Direction.
- Product identities, quantities, and purposes.
- One placement per proposed Product Instance.
- Assumptions and Soft Preference trade-offs.

For `design_question`, it returns an answer and referenced baseline evidence.

For `move_product_instances`, `MoveProposal` contains only existing target Product Instance IDs and replacement transforms.

For `new_design`, the model may propose Product identities returned by its tools. Deterministic code freshly hydrates every model-selected identity, rejects invented Products, attaches Product Snapshots, constructs the Candidate Design, and owns every factual check. A move copies the authoritative baseline and applies only the proposed target transforms; model-provided preservation claims have no authority.

## Repair

When the first proposal fails Product hydration, Candidate construction, factual Validation, or the 50-operation batch limit:

1. Return all deterministic issues to the same Designer with the baseline and prior proposal.
2. Request one complete replacement Candidate proposal.
3. Hydrate, construct, factually validate, and diff the replacement once.
4. Return `candidate_failed` if the replacement still has a factual issue or requires more than 50 operations.

There are no issue fingerprints, owner groups, targeted downstream invalidation, or per-owner retry budgets in the first slice.

## Preview and review

Preview runs after factual Validation, operation diff, and replay verification and is non-blocking. A Preview failure is reported inside `validated_candidate`; it does not invalidate the Candidate.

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

The Designer never constructs operation objects or authoritative Product Instance, batch, or operation identities. Deterministic Candidate construction creates new Product Instance IDs; deterministic operation construction creates batch and operation IDs once after factual Validation. Replay verification and delivery retries reuse those exact IDs. The Proposed Operation Batch carries `base_revision`; persistence remains outside the Module. Strict acknowledgement state is deferred to web/backend integration.

The operation diff runs once per factually valid Candidate and its result is reused for replay verification and the returned batch. More than 50 required operations is a repairable Candidate Size Issue. An unsupported operation type, diff exception, or replay mismatch is an implementation failure that returns `run_failed` without consuming the Designer repair.

## Runtime

- Python 3.13.14 in the `livinit` Conda environment.
- One process-wide model profile selected from tracked OpenAI, Google Gemini, and Anthropic Claude
  configuration; Gemini is the default.
- LangGraph Agent Server and LangSmith Studio as the only prototype runtime surface.
- No custom FastAPI or SSE transport.
- Agent Server-managed persistence under `.langgraph_api` for local server runs.
- `InMemorySaver` only for direct graph tests; it is not a prototype runtime persistence path.
- In-memory model and catalog fakes for deterministic tests.
- No placeholder Skills, per-role model settings, finish resolver, or future-only State fields.

Official framework references:

- [LangChain agents](https://docs.langchain.com/oss/python/langchain/agents)
- [Structured output](https://docs.langchain.com/oss/python/langchain/structured-output)
- [Model and tool call limits](https://docs.langchain.com/oss/python/langchain/middleware/built-in#model-call-limit)
- [LangGraph persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
- [LangGraph local Agent Server](https://docs.langchain.com/oss/python/langgraph/studio#set-up-local-agent-server)
- [Local development-server data storage](https://docs.langchain.com/langsmith/data-storage-and-privacy#in-memory-development-server)
- [Model providers and provider-qualified names](https://docs.langchain.com/oss/python/concepts/providers-and-models)

## Acceptance scenarios

Executable tests, not Markdown examples, own concrete payload fixtures.

Required scenarios:

1. New Design produces a valid `asset_add` batch from an empty room baseline.
2. Every selected Product identity is freshly hydrated into an exact Product Snapshot.
3. An invented or ineligible Product identity becomes a deterministic issue and receives no more than the one allowed repair.
4. A spatially invalid first proposal receives one whole-candidate repair.
5. A second invalid or oversized proposal returns `candidate_failed` with no operations.
6. Move changes only the targeted Product Instances and returns one `asset_transform` per changed target.
7. Design question returns an answer and no operations.
8. Unsupported action returns `unsupported` and no operations.
9. An already-satisfied move returns `no_change` and no operations.
10. Malformed, non-rectangular, stale, or conflicting baseline input returns `invalid_input` before classification.
11. Preview failure still returns `validated_candidate` with Preview failure evidence.
12. The operation diff runs once for a factually valid Candidate, and reapplying that exact result reproduces the Candidate Design.
13. A stale operation batch is rejectable by its `base_revision`; the Module performs no rebase.
14. User-visible messages and the last baseline revision/digest restore after restarting `langgraph dev` with the same `.langgraph_api` directory.
15. All eight Studio Operation Pydantic schemas match the current public contract.
16. Product retrieval exposes no credentials, raw rows, embeddings, or unsupported stock claims.
17. Classifier and Designer runs stop at their documented model and Product-tool budgets.
18. Product Instance, batch, and operation IDs are never model-generated; replay and delivery retries reuse the created IDs.
19. An unsupported diff type, diff exception, or replay mismatch returns `run_failed` without invoking Designer repair.
20. OpenAI, Gemini, and Anthropic profiles resolve through the same model-construction seam; profile
    selection and configuration failures are covered without requiring live credentials in the
    deterministic suite.

## Implementation order

1. **Contracts:** package scaffold, Pydantic Studio/Product/result/operation models, deterministic identity ownership, and operation reduction characterization tests.
2. **Facts:** Product hydration, Room normalization, factual Validation, and focused unit tests.
3. **Operations:** one deterministic diff, batch-size classification, replay verification, and focused tests.
4. **Catalog:** Product tools over an in-memory catalog, then the real RAG/catalog Adapter.
5. **Designer:** one `create_agent` with scripted-model tests for new Design, move, question, and repair.
6. **Graph:** classifier and four deterministic branches with minimal thread State.
7. **Persistence:** Agent Server restart test using its `.langgraph_api` data; direct graph tests use `InMemorySaver`.
8. **Presentation:** optional non-blocking top-down Preview over the verified Candidate.
9. **Model configuration:** tracked OpenAI, Gemini, and Anthropic profiles through the shared model
   seam, with deterministic selection and failure tests.
10. **Live smoke:** one new Design and one move using the selected model profile and real catalog.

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

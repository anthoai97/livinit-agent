# First-Slice Architecture

## Outcome

Build one deep Design Conversation Module with a small caller Interface and one model-driven Designer. The caller supplies the authoritative Studio baseline on every turn; the Module returns an answer, no-change result, unsupported result, invalid-input result, Candidate failure, or Validated Candidate with granular Studio Operations.

```text
Caller-owned baseline + message
  |
  v
+----------------------------------------------------+
| Design Conversation Module                         |
|                                                    |
|  LangGraph                                         |
|  |- classify one of four Root Actions              |
|  |- run one Designer with Product tools            |
|  |- hydrate exact Product facts                    |
|  |- build and validate one Candidate               |
|  |- optionally repair the whole Candidate once    |
|  |- derive granular Studio Operations              |
|  `- optionally create a top-down Preview           |
+----------------------------------------------------+
  |
  v
terminal result
```

The LangGraph Agent Server is the prototype runtime surface. No custom HTTP or SSE transport is part of the first implementation.

## Source of truth

The caller's `studio-design.v2` document and revision are authoritative for Room, Product Instances, Product Snapshots, transforms, appearance, and Studio Configuration.

The Module does not checkpoint a second Working Design, Product Selection, Layout Proposal, Candidate Design, or pending acknowledgement protocol. It constructs one Candidate Design during a mutating run and discards it after producing the terminal result.

Baseline reconciliation is deliberately small:

- A lower revision than the last observed revision is stale.
- The same revision with different canonical document content is a conflict.
- A newer revision replaces prior baseline assumptions for the current run.
- A Validated Candidate does not become authoritative until the caller persists its operation batch and supplies that later document as a baseline.

The canonical digest is SHA-256 over the validated Pydantic document serialized as UTF-8 JSON with sorted object keys, compact separators, explicit nulls, and preserved array order. The same shared function computes every stored and compared digest.

## Graph

```text
START
  -> prepare_turn
       |- invalid baseline -------> invalid_input -> END
       `- valid baseline ---------> classify
            |- new_design -------------> design_turn -> END
            |- move_product_instances --> design_turn -> END
            |- design_question ---------> answer_question -> END
            `- unsupported_or_unclear --> unsupported -> END
```

The graph has a small number of nodes because each node is deep. `design_turn` owns one complete proposal/evaluation cycle:

```text
Designer proposal
  -> resolve Product facts
  -> Candidate construction
  -> factual Validation
       |- fail -------------------------> repair Candidate once
       `- pass -> operation diff once
                    |- 0 operations ----> no_change
                    |- >50 operations --> repair Candidate once
                    |- unsupported type -> run_failed
                    `- 1-50 operations -> replay exact diff
                                             |- mismatch -> run_failed
                                             `- match -> optional Preview -> validated_candidate
```

The repair path repeats Product resolution, Candidate construction, factual Validation, and—only after Validation passes—one new diff for the replacement Candidate. A second factual failure or Candidate Size Issue returns `candidate_failed`. An invented, deleted, dead-linked, or otherwise ineligible Product identity uses this same repair budget. Catalog transport failures, unsupported diff types, diff exceptions, and replay mismatches return `run_failed` without invoking or consuming repair.

The Candidate, factual report, diff result, and hydrated Product facts remain local to `design_turn`. Custom progress events may report `designing`, `hydrating`, `validating`, `repairing`, `building_operations`, and `creating_preview` without turning those steps into persistent application State.

## Model-request budget

| Path | Model-driven stages | Maximum provider model requests |
|---|---:|---:|
| Unsupported request | 1 | 1 |
| Design question | 2 | 4 |
| Valid new Design or move | 2 | 4 |
| Repaired new Design or move | 3 | 7 |

Each Designer invocation uses at most three model requests and six Product tool calls, enforced with LangChain model- and tool-call limit middleware. The maximum is a safety bound; a question or move that needs no tool can finish with one Designer model request. There is no Design Reviewer call in the first slice.

## Designer

The Designer is one LangChain `create_agent` using the process-wide selected model profile, bounded
context, Product tools, and task-specific structured output. The classifier uses that same profile.

### Prompt-visible context

The Context Builder projects only:

- Current user message and a bounded projection of earlier user-visible messages.
- A compact Room summary.
- Relevant Product Instance and Product Snapshot facts for a question or move, including transforms
  for a move.
- Product tool results requested during this invocation.
- Complete deterministic repair issues, including any Candidate Size Issue, during the one repair invocation.

The complete Studio document, raw Product rows, retrieval scores, credentials, and earlier model/tool transcripts are not sent as one model payload.

### Product tools

`search_products`:

1. Retrieves a bounded semantic identity pool.
2. Hydrates current catalog rows.
3. Reapplies Catalog Eligibility.
4. Applies exact dimension and USD price filters.
5. Returns compact Product facts.

`get_product_details` freshly hydrates durable Product identities independent of retrieval score.

After the Designer returns for `new_design`, deterministic code hydrates every model-selected identity again. Model-provided dimensions, price, eligibility, or durable references are ignored. A move preserves Product Snapshots from the authoritative baseline and changes only requested transforms.

### Structured outputs

Use one Designer role with action-specific Pydantic response models:

- `NewDesignProposal`: Design Direction, selected Product identities and purposes, and one placement per proposed Product Instance.
- `MoveProposal`: existing target Product Instance IDs and replacement transforms only.
- `DesignAnswer`: answer and referenced baseline evidence.

The response models are the executable schema source. Their generated JSON Schema replaces hand-maintained payload examples.

## Deterministic ownership

| Concern | Owner |
|---|---|
| Root Action classification | Small constrained model call |
| Design proposal and one repair | Designer agent |
| Product identity and Product Snapshot facts | Product catalog Adapter |
| Room normalization | Deterministic Python |
| Candidate construction and new Product Instance IDs | Deterministic Python |
| Physical, Product, and budget checks | Deterministic Python |
| Studio Operation diff, batch/operation IDs, and replay verification | Deterministic Python |
| Top-down Preview | Deterministic Python, non-blocking |
| Thread persistence under Agent Server | Agent Server |
| Production operation persistence | Caller/backend, out of scope |

## Minimal thread State

Application-owned thread State contains:

```text
Conversation Thread
|- messages required for user-visible continuity
|- last_baseline_revision
`- last_baseline_digest
```

Deterministic reducers append user-visible messages and update the baseline markers. No model writes thread State. Root Action, proposals, factual reports, Candidates, diff results, and terminal result metadata are invocation-local. The invocation baseline is input evidence, not another application-owned Design. Agent Server may retain invocation checkpoints as framework history; application code must not project the baseline into duplicate Product, layout, Room, or Candidate channels.

Structured constraint or design-intent memory is deferred. If evaluation later shows it is necessary, add one explicit typed Designer memory update rather than ad hoc State mutations.

## Result semantics

Factual Validation is the only model-independent design-quality gate. After it passes, deterministic operation construction and replay verification must also succeed before the Module can return `validated_candidate` against the input revision.

If the single diff contains no operations, the Module returns `no_change`. A mutating result never contains an empty Proposed Operation Batch.

Preview runs afterward. A Preview failure is included as non-blocking result evidence. Design Review is deferred.

The Module does not wait for operation persistence acknowledgement and does not rebase. The current backend can reject a stale `base_revision`; strict acknowledgement becomes part of the later web/backend integration.

## Studio Operations

The implementation defines Pydantic models for all eight current operation shapes because they are real compatibility constraints. The first-slice diff only emits:

- `asset_add` and optional `studio_state_patch` for a new Design.
- `asset_transform` for a move.

Operation construction is deterministic. Reapplying resolved operations to the baseline must reproduce the Candidate Design used by Validation.

The diff runs exactly once for each factually valid Candidate. Its operation objects are reused unchanged for replay verification and, after a match, as the returned Proposed Operation Batch. More than 50 operations is a repairable Candidate Size Issue. An unsupported operation type or replay mismatch is an implementation failure and never consumes Designer repair.

The model may reference an existing baseline Product Instance ID or a catalog-owned Product ID, but it never creates authoritative Product Instance, batch, or operation IDs. Candidate construction creates new Product Instance IDs; operation construction creates batch and operation IDs. Each is created once, and replay plus delivery retries reuse it.

## Internal seams

Only behavior with two real implementations receives a seam:

| Seam | Runtime | Test |
|---|---|---|
| Model | Selected OpenAI, Google Gemini, Anthropic Claude, or CLIProxyAPI chat model | Scripted model |
| Product catalog | Supplied RAG/catalog source | In-memory catalog |

The tracked provider-profile configuration supplies one provider-qualified model identifier to the
shared model-construction seam. One profile is active process-wide, Gemini is the default, and
credentials remain in provider environment variables. Room normalization, factual Validation,
operation diff, and Preview are ordinary functions. There is no placeholder Skill, finish resolver,
Preview writer, per-role model configuration, or automatic provider fallback.

## Persistence

The graph exported to `langgraph.json` is compiled without an application checkpointer because Agent Server supplies persistence automatically. During `langgraph dev`, checkpoint and memory data survive process restart in the local `.langgraph_api` directory. The restart integration test exercises this actual server path.

Direct graph tests may compile the graph builder with `InMemorySaver` for isolated assertions. That test utility is not a second runtime persistence implementation and is never used to claim restart durability.

## Failure behavior

- Unsupported or ambiguous intent returns `unsupported`.
- Invalid input, unsupported Room geometry, stale baseline, or same-revision digest conflict returns `invalid_input` before classification.
- Catalog or model exceptions return `run_failed`.
- Final Product hydration, Candidate construction, factual Validation, or Candidate Size Issues return `candidate_failed` after at most one repair.
- An already-satisfied move returns `no_change`.
- Unsupported operation types and diff exceptions return `run_failed` without Designer repair.
- Operation replay mismatch returns `run_failed` and no operation batch.
- Preview failure remains non-blocking.

No failed run changes the caller-owned baseline.

# First-Slice Architecture

## Outcome

Build one deep Design Conversation Module with a small caller Interface and one model-driven Designer. The caller supplies the authoritative Studio baseline on every turn; the Module returns an answer, no-change result, unsupported result, invalid-input result, Validation failure, or Validated Candidate with granular Studio Operations.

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

The graph has a small number of nodes because each node is deep. `design_turn` owns one complete proposal/Validation cycle:

```text
Designer proposal
  -> resolve Product facts
  -> Candidate construction
       |- equals baseline -> no_change
       `- changed -> deterministic Validation, including operation feasibility
                      |- pass -> verified operation diff -> optional Preview -> validated_candidate
                      `- deterministic issue -> one Designer repair
                           -> resolve Product facts and validate
                                |- pass -> verified operation diff -> optional Preview -> validated_candidate
                                `- fail -> validation_failed
```

An invented, deleted, dead-linked, or otherwise ineligible Product identity becomes a deterministic issue and uses this same repair budget. Catalog transport failures return `run_failed` instead. The Candidate and hydrated Product facts remain local to `design_turn`. Custom progress events may report `designing`, `hydrating`, `validating`, `repairing`, `building_operations`, and `creating_preview` without turning those steps into separate persistent graph State.

## Model-request budget

| Path | Model-driven stages | Maximum provider model requests |
|---|---:|---:|
| Unsupported request | 1 | 1 |
| Design question | 2 | 4 |
| Valid new Design or move | 2 | 4 |
| Repaired new Design or move | 3 | 7 |

Each Designer invocation uses at most three model requests and six Product tool calls, enforced with LangChain model- and tool-call limit middleware. The maximum is a safety bound; a question or move that needs no tool can finish with one Designer model request. There is no Design Reviewer call in the first slice.

## Designer

The Designer is one LangChain `create_agent` using one configured model, bounded context, Product tools, and task-specific structured output.

### Prompt-visible context

The Context Builder projects only:

- Current user message and relevant confirmed conversation facts.
- A compact Room summary.
- Relevant Product Instance and transform facts for a move.
- Hard Constraints and ordered Soft Preferences.
- Product tool results requested during this invocation.
- Complete Validation Issues during the one repair invocation.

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
- `MoveProposal`: target Product Instance transforms and preservation evidence for every requested target.
- `DesignAnswer`: answer and referenced baseline evidence.

The response models are the executable schema source. Their generated JSON Schema replaces hand-maintained payload examples.

## Deterministic ownership

| Concern | Owner |
|---|---|
| Root Action classification | Small constrained model call |
| Design proposal and one repair | Designer agent |
| Product identity and Product Snapshot facts | Product catalog Adapter |
| Room normalization | Deterministic Python |
| Candidate construction | Deterministic Python |
| Physical, Product, and budget checks | Deterministic Python |
| Studio Operation diff and replay verification | Deterministic Python |
| Top-down Preview | Deterministic Python, non-blocking |
| Thread persistence under Agent Server | Agent Server |
| Direct restart integration test | Graph factory with `AsyncSqliteSaver` |
| Production operation persistence | Caller/backend, out of scope |

## Minimal thread State

Application-owned thread State contains:

```text
Conversation Thread
|- messages required for user-visible continuity
|- confirmed_constraints
|- design_intent not represented by the baseline
|- last_baseline_revision
|- last_baseline_digest
|- current_root_action
`- compact_last_result
```

The invocation baseline is input evidence, not another application-owned Design. Agent Server may retain invocation checkpoints as framework history; application code must not project the baseline into duplicate Product, layout, Room, or Candidate channels.

## Result semantics

Deterministic Validation is the only blocking acceptance gate. When it passes, the Module returns a `validated_candidate` result and operation batch against the input revision.

If a requested move is already exactly represented by the baseline, the Module returns `no_change` before Candidate Validation. A mutating result never contains an empty Proposed Operation Batch.

Preview runs afterward. A Preview failure is included as non-blocking result evidence. Design Review is deferred.

The Module does not wait for operation persistence acknowledgement and does not rebase. The current backend can reject a stale `base_revision`; strict acknowledgement becomes part of the later web/backend integration.

## Studio Operations

The implementation defines Pydantic models for all eight current operation shapes because they are real compatibility constraints. The first-slice diff only emits:

- `asset_add` and optional `studio_state_patch` for a new Design.
- `asset_transform` for a move.

Operation construction is deterministic. Reapplying resolved operations to the baseline must reproduce the Candidate Design used by Validation.

## Internal seams

Only behavior with two real implementations receives a seam:

| Seam | Runtime | Test |
|---|---|---|
| Model | Configured Gemini chat model | Scripted model |
| Product catalog | Supplied RAG/catalog source | In-memory catalog |
| Checkpoint for direct graph use | `AsyncSqliteSaver` | In-memory saver |

Room normalization, Validation, operation diff, and Preview are ordinary functions. There is one model configuration and no placeholder Skill, finish resolver, Preview writer, or per-role configuration.

## Persistence

The graph exported to `langgraph.json` is compiled without an application checkpointer because Agent Server supplies persistence automatically. The graph builder also supports explicit compilation with `AsyncSqliteSaver` for the restart integration test required by the prototype.

SQLite proves portable thread continuity; it is not Product Design persistence.

## Failure behavior

- Unsupported or ambiguous intent returns `unsupported`.
- Invalid input, unsupported Room geometry, stale baseline, or same-revision digest conflict returns `invalid_input` before classification.
- Catalog or model exceptions return `run_failed`.
- Final Product hydration, Candidate construction, or Validation issues return `validation_failed` after at most one repair.
- An already-satisfied move returns `no_change`.
- Operation replay mismatch returns `run_failed` and no operation batch.
- Preview failure remains non-blocking.

No failed run changes the caller-owned baseline.

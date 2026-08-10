---
status: accepted
---

# Use LangGraph memory without product persistence

The prototype uses only Agent Server-managed persistence. During `langgraph dev`, the server stores checkpoint and memory data under `.langgraph_api`; a restart integration test exercises that actual runtime path. A Conversation Thread preserves only user-visible messages and the last observed baseline revision and digest, while the caller's Studio document remains the only authoritative Design.

This supersedes ADR-0009 and ADR-0014 for the prototype.

## Consequences

The graph exported to Agent Server is compiled without an application checkpointer because the server supplies persistence. Direct graph tests may use `InMemorySaver` but make no restart claim. Baseline documents, Root Actions, Candidate Designs, Product Selections, Layout Proposals, Validation Reports, operation batches, result metadata, model transcripts, and full retrieval results are not application-owned checkpoint channels.

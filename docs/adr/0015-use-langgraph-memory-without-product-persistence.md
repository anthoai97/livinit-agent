---
status: accepted
---

# Use LangGraph memory without product persistence

The prototype uses Agent Server-managed persistence for local server runs and a graph compiled with `AsyncSqliteSaver` for the explicit restart integration test. A Conversation Thread preserves user-visible messages, confirmed constraints, non-duplicated design intent, and the last observed baseline revision and digest; the caller's Studio document remains the only authoritative Design.

This supersedes ADR-0009 and ADR-0014 for the prototype.

## Consequences

The graph exported to Agent Server is compiled without an application checkpointer because the server supplies persistence. SQLite proves restart continuity for direct graph use; it is not Product or Design persistence. Baseline documents, Candidate Designs, Product Selections, Layout Proposals, pending operation batches, model transcripts, and full retrieval results are not application-owned checkpoint channels.

---
status: accepted
---

# Use LangGraph memory without product persistence

The prototype uses a SQLite-backed LangGraph checkpointer to preserve each Conversation Thread and its Working Design across front-end messages and service restarts. This is workflow memory, not production Design persistence or strict revision history; backend integration, authentication, billing, and production concurrency remain outside the prototype.

This supersedes ADR-0009 and ADR-0014 for the prototype.

## Consequences

The outer graph can recover conversation messages, bounded Design Artifacts, Preview reference, and workflow status by a random browser-provided thread identity. Specialist model and tool transcripts and full RAG results remain local to each invocation and are not used as shared memory. The thread identity contains no email address or authentication identity.

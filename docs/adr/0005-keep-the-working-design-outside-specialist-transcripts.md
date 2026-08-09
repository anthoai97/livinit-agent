---
status: accepted
---

# Keep the Working Design outside specialist transcripts

The LangGraph checkpoint and bounded Design Artifacts are the source of continuity for the Working Design. Each specialist receives fresh, bounded context for one task and keeps its model and tool transcript local to that invocation; specialists do not share a growing conversation.

## Consequences

The Context Builder must project every fact a specialist needs. A specialist cannot rely on a fact that exists only in another specialist's transcript.

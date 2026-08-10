---
status: accepted
---

# Keep Design evidence outside model transcripts

The caller's Baseline Design and deterministic Candidate construction own Design facts. Each classifier or Designer invocation receives fresh, bounded context for its task; model and Product-tool transcripts stay local to that invocation and never become a competing source of Design truth.

## Consequences

The Context Builder must project every fact an invocation needs from the current baseline and a bounded view of user-visible messages. No model extracts or mutates structured conversation memory in the first slice.

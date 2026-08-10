---
status: accepted
---

# Return granular Studio Operations for AI Design changes

The existing product persists an AI change as one complete `ai_full_update`, but retransmitting and reloading the full Studio Design document hides which facts changed. The prototype instead builds and factually validates a complete Candidate Design privately, then deterministically derives and replay-verifies one ordered batch of the eight ordinary Studio Operation types against the exact baseline revision.

## Consequences

The Designer never constructs Studio Operations or authoritative Product Instance, batch, or operation IDs. Deterministic Candidate construction owns new Product Instance IDs; deterministic operation construction runs once after factual Validation and owns batch and operation IDs. The same 1-50 operation objects are replay-verified, returned, and reused for delivery retries. More than 50 operations may trigger the single Candidate repair; unsupported operation types, diff exceptions, and replay mismatches are implementation failures and never consume it. AI batches fail closed on a stale revision and are never automatically rebased. Production persistence, AI provenance, atomic backend append, and browser adoption require a post-implementation web/backend handoff.

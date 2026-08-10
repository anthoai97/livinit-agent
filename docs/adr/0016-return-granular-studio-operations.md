---
status: accepted
---

# Return granular Studio Operations for AI Design changes

The existing product persists an AI change as one complete `ai_full_update`, but retransmitting and reloading the full Studio Design document hides which facts changed. The prototype instead builds and validates a complete Candidate Design privately, then deterministically derives an ordered batch of the eight ordinary Studio Operation types against the exact baseline revision.

## Consequences

The Designer never constructs Studio Operations. A mutating result contains 1-50 minimal operations with stable identities; resolved reapplication must reproduce the Candidate Design exactly. AI batches fail closed on a stale revision and are never automatically rebased. Production persistence, AI provenance, atomic backend append, and browser adoption require a post-implementation web/backend handoff.

---
status: accepted
---

# Return a Validated Candidate without claiming persistence

After factual Validation passes and one deterministic operation diff replay-verifies, return a Validated Candidate and that exact Proposed Operation Batch against the caller's baseline revision. Do not promote it to an agent-owned Working Design or require an acknowledgement before the next turn; the caller or backend owns persistence and stale-write rejection, and a later persisted document becomes authoritative only when supplied as a new Baseline Design.

This supersedes ADR-0003 for the prototype.

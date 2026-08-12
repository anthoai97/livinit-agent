---
status: superseded by ADR-0022
---

# Repair the complete Candidate once

When Product hydration, Candidate construction, factual Validation, or the 50-operation batch limit rejects the first Candidate Design, return the complete deterministic issues to the same Designer and permit one complete replacement proposal. Unsupported operation types, diff exceptions, and replay mismatches are implementation failures and never consume repair. Targeted owner scheduling, issue fingerprints, locked artifacts, downstream invalidation, and per-owner retry budgets are deferred until measured cost or latency justifies their complexity.

This superseded ADR-0010 for the first slice.

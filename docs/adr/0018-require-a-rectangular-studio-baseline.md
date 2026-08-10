---
status: accepted
---

# Require a rectangular Studio baseline for prototype turns

Every prototype user turn starts from the caller's latest room-backed Studio Design document and revision. The Room Model Builder accepts one trusted axis-aligned rectangle and rejects missing, inconsistent, or non-rectangular geometry instead of generating partial inspiration or inventing measurements.

## Consequences

This supersedes ADR-0012 for the implementation-ready prototype. Manual Studio edits enter through a newer baseline before classification. Non-rectangular rooms, room scans, and inferred geometry remain later capabilities.

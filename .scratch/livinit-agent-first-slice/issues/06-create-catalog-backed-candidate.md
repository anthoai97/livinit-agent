# 06 — Create a catalog-backed Candidate Design

**What to build:** Starting from an empty rectangular Baseline Design, a caller can describe a room and receive a replay-verified Validated Candidate built from eligible Products supplied by an in-memory catalog, together with Known Cost and granular Studio Operations.

**Blocked by:** 05 — Repair one rejected Candidate.

**Status:** ready-for-agent

- [ ] The Designer can search and inspect bounded Product results through the Product tools and return a typed new-Design proposal.
- [ ] Deterministic code freshly hydrates every selected Product identity and ignores model-provided Product dimensions, price, eligibility, and durable references.
- [ ] Catalog Eligibility, USD budget, completeness, Room bounds, collision, and door-clearance rules are enforced factually.
- [ ] Deterministic Candidate construction creates authoritative Product Instance identities and one placement for every selected quantity.
- [ ] The single diff emits only `asset_add` and an optional `studio_state_patch`, then replays the same objects before returning them.
- [ ] Invented, ineligible, or oversized proposals use the one Candidate repair and never produce partial operations.

---
status: accepted
---

# Use specialists with typed artifacts and targeted repair

The Design Conversation Module uses one deterministic Orchestrator and four focused model-driven specialists:

1. The Architect produces the Design Plan, makes the final Product Selection from curated evidence, and answers bounded Design questions.
2. The Asset Curator uses catalog Tools to produce a Curation Packet.
3. The Spatial Planner produces the Layout Proposal.
4. The Design Reviewer reviews only factually valid changes that materially affect Product Selection, Design Direction, or multiple functional relationships.

Specialists exchange strict typed Design Artifacts. Deterministic code continues to own Room normalization, Product hydration, Candidate construction, factual Validation, identities, Studio Operations, operation replay, and terminal serialization. A Design Reviewer finding can block only when it is supported by evidence tied to a Design Requirement, Hard Constraint, or Product-purpose mismatch; it cannot override deterministic Validation.

When repair is possible, the Orchestrator routes evidence to the earliest responsible owner and invalidates that artifact's downstream dependents. One turn permits at most two Repair Directives and at most one repair per owner. Conflicting Hard Constraints return `decision_required` rather than being silently relaxed.

Skills are trusted, project-owned instruction packages loaded on demand through progressive disclosure. Each specialist sees only allowed Skill metadata; `load_skill` returns the full instructions. Skills guide already-authorized Tools and never grant Tool access. Catalog search, Product hydration, and spatial helpers remain Tools. The implementation stays on `langchain.agents.create_agent` with small custom middleware rather than adopting a second agent framework.

Design Artifacts remain invocation-local. The caller continues to own the Baseline Design and persistence. A successful result contains the complete replay-verified `studio-design.v2` document plus the exact Proposed Operation Batch; development chat mirrors that canonical FE JSON.

Keep this architecture direct: no event bus, persistent artifact store, generic workflow engine, dynamic Tool authorization, remote Skills, or exhaustive test matrix. Essential contract, routing, replay-safety, and end-to-end tests are sufficient.

This supersedes ADR-0020 and ADR-0021. It retains ADR-0005, ADR-0015, ADR-0019, and the existing deterministic validation and replay decisions.

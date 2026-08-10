# 02 — Classify and safely reject unsupported requests

**What to build:** A caller can submit natural language and have it classified into the four supported Root Actions. Requests outside the first slice, or requests that lack safe target information, return a user-facing `unsupported` result without changing the Baseline Design.

**Blocked by:** 01 — Reject invalid Baseline Designs through the Module.

**Status:** done — ce1490c (branch feat/first-slice-deterministic-core)

- [x] The constrained classifier can return only `new_design`, `move_product_instances`, `design_question`, or `unsupported_or_unclear`.
- [x] Unsupported or ambiguous requests terminate as `unsupported` with no Proposed Operation Batch.
- [x] LangGraph, rather than model output, deterministically selects the next branch.
- [x] The classifier performs no Product selection, placement, Validation, or Studio Operation construction.
- [x] Scripted-model tests prove the unsupported path uses at most one provider model request.

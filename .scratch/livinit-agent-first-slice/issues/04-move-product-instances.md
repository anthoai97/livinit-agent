# 04 — Move Product Instances with replay-verified operations

**What to build:** A caller can request new transforms for existing Product Instances and receive a Validated Candidate containing only the necessary `asset_transform` operations. Deterministic code preserves every unrelated Baseline Design fact, checks the resulting layout, and proves the returned operations reproduce the Candidate Design.

**Blocked by:** 03 — Answer Design questions with bounded conversation context.

**Status:** ready-for-agent

- [ ] `MoveProposal` accepts only existing target Product Instance identities and replacement transforms.
- [ ] Candidate construction copies the Baseline Design and changes only requested existing targets.
- [ ] Factual Validation checks completeness, Room bounds, Product collision, door clearance, and preserved Product and budget facts.
- [ ] One deterministic diff produces only enabled `asset_transform` operations and code owns all batch and operation identities.
- [ ] Replaying the exact diff result reproduces the Candidate Design before `validated_candidate` is returned.
- [ ] A zero-operation diff returns `no_change`, while an unsupported operation, diff exception, or replay mismatch returns `run_failed` without operations.

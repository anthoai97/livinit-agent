# 05 — Repair one rejected Candidate

**What to build:** When the Designer's first proposal cannot become a Validated Candidate because of Product hydration, Candidate construction, factual Validation, or batch size, the caller receives either one repaired, replay-verified Candidate or a terminal `candidate_failed` result after exactly one replacement attempt.

**Blocked by:** 04 — Move Product Instances with replay-verified operations.

**Status:** ready-for-agent

- [ ] All deterministic issues and the prior proposal are returned to the same Designer for one complete replacement proposal.
- [ ] The replacement is freshly constructed, factually validated, diffed once, and replay-verified when eligible.
- [ ] A second factual failure or Candidate Size Issue returns `candidate_failed` with the final issues and no Proposed Operation Batch.
- [ ] More than 50 operations is represented as a Candidate Size Issue rather than a Validation Issue.
- [ ] Unsupported operation types, diff exceptions, replay mismatches, and infrastructure failures never invoke or consume Designer repair.
- [ ] Scripted-model tests prove the complete run remains within the documented model- and Product-tool budgets.

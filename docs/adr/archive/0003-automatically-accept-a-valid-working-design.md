---
status: superseded by ADR-0019
---

# Automatically accept a valid Working Design

The Working Design was proposed to become current automatically after deterministic Validation and Design Review both passed. ADR-0019 replaces this with a Validated Candidate that remains unpersisted until the caller accepts its operation batch.

## Consequences

A user-provided maximum budget is a Hard Constraint. A Product without Catalog Eligibility or required price evidence cannot enter a budget-constrained Candidate Design. Advisory Issues do not prevent automatic acceptance, but a Blocking Issue, Decision-Required Issue, or evidenced blocking Review Decision does.

The Asset Curator may relax a Soft Preference and report the trade-off, but it may not relax a Hard Constraint. Soft per-role budget targets can move between roles, while the user's total maximum budget remains a Hard Constraint.

Stock availability is not part of this decision. ADR-0017 records the supplied catalog's evidence limits and defers Availability Evidence.

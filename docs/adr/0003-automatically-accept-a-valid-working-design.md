---
status: accepted
---

# Automatically accept a valid Working Design

The Working Design becomes current automatically after deterministic Validation and Design Review both pass; it does not wait for a separate approval action. A Decision-Required Issue still pauses for the user because the system cannot choose that trade-off safely on the user's behalf.

## Consequences

A user-provided maximum budget is a Hard Constraint. An unavailable required Product is a Blocking Issue, while stale or unknown Availability Evidence is a Decision-Required Issue. Advisory Issues do not prevent automatic acceptance, but a Blocking Issue, Decision-Required Issue, or evidenced blocking Review Decision does.

The Asset Curator may relax a Soft Preference and report the trade-off, but it may not relax a Hard Constraint. Soft per-role budget targets can move between roles, while the user's total maximum budget remains a Hard Constraint.

---
status: superseded by ADR-0021
---

# Rerun only affected downstream work

When a Design Artifact changed, the graph was designed to rerun only affected owners and downstream checks. ADR-0021 replaces targeted repair scheduling with one complete Candidate regeneration in the first slice.

## Consequences

Moving a Product Instance reruns spatial planning and its downstream work. Replacing a Product reruns curation, Product selection, spatial planning, and downstream work. Unaffected room and design-direction facts remain in the Working Design.

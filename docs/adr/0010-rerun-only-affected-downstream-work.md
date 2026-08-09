---
status: accepted
---

# Rerun only affected downstream work

When a Design Artifact in the Working Design changes, the graph reruns only its affected owners and the downstream checks required to produce a valid result. The prototype does not require strict artifact revision numbers or a production dependency registry.

## Consequences

Moving a Product Instance reruns spatial planning and its downstream work. Replacing a Product reruns curation, Product selection, spatial planning, and downstream work. Unaffected room and design-direction facts remain in the Working Design.

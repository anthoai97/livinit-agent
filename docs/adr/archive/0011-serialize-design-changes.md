---
status: proposed
---

# Serialize Design Changes

Only one Design Change can actively produce a revision for a Design. A later request waits and starts from the Accepted Revision produced by the active request, preventing concurrent agent runs from overwriting each other's Product or placement decisions.

Production concurrency is outside the prototype. Reconsider this decision when concurrent Design Changes enter scope.

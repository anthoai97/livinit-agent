---
status: proposed
---

# Keep the backend as the Design system of record

The independent Livinit Agent service owns workflow checkpoints and versioned Design Artifacts, while the backend remains the official owner of the current accepted Design. After automatic acceptance, the agent service sends the Accepted Revision to the backend instead of writing the product's Design record directly.

This is a possible production integration decision. The prototype has no backend Design persistence.

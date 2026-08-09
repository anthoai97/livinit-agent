---
status: proposed
---

# Preserve product contracts, not legacy internals

The independent service will remain compatible with public product operations and streaming behavior required by existing clients, while defining new internal State, Design Artifacts, nodes, and routing. Copying legacy node names or payload fields would reduce migration work initially but would make the new service inherit the coupling it is intended to remove.

This is a possible production integration decision, not a requirement of the agent-focused prototype.

---
status: superseded by ADR-0016
---

# Preserve product contracts, not legacy internals

The independent service was proposed to remain compatible with public product operations and streaming behavior required by existing clients while defining new internal State, Design Artifacts, nodes, and routing. Copying legacy node names or payload fields would reduce migration work initially but would make the new service inherit the coupling it is intended to remove.

ADR-0016 preserves the eight Studio Operation shapes while deliberately replacing full-state AI output and leaving web/backend migration to a later handoff.

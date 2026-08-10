---
status: superseded by ADR-0015
---

# Use one durable workflow thread per Design

All new requests and Design Revisions for one Design continue one LangGraph thread, with each user request represented by a separate run inside that thread. This keeps checkpoint continuity aligned with Design identity instead of fragmenting it by HTTP request or sharing it across unrelated Designs.

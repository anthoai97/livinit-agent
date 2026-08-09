---
status: accepted
---

# Make catalog retrieval an Asset Curator tool

Catalog retrieval, filtering, inspection, and comparison are tools inside the Asset Curator's bounded research loop rather than a standalone RAG workflow stage. The tool adapter connects to the provided RAG database. This lets the Curator refine searches from evidence while keeping full catalog records, CSV payloads, embeddings, and retrieval diagnostics out of shared workflow State.

The prototype starts with one compact search tool and one Product-detail tool. Graph State stores accepted Product facts, not full retrieval results.

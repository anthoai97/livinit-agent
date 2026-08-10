# 07 — Connect the supplied Product catalog and RAG source

**What to build:** The same catalog-backed new-Design journey works through the supplied Product catalog and RAG source without changing the Designer or Module interfaces. Retrieval remains bounded, factual filtering remains deterministic, and private catalog implementation details never reach model-visible or caller-visible results.

**Blocked by:** 06 — Create a catalog-backed Candidate Design.

**Status:** ready-for-agent

- [ ] The runtime Product catalog Adapter satisfies the same search and detail behavior exercised by the in-memory catalog.
- [ ] Search retrieves a bounded semantic identity pool, freshly hydrates records, reapplies Catalog Eligibility, and applies exact dimension and USD price filters.
- [ ] Final selected Product identities are hydrated independently of retrieval score before Candidate construction.
- [ ] Product-tool results remain compact and expose no credentials, raw rows, embeddings, retrieval diagnostics, or unsupported stock claims.
- [ ] Adapter contract tests cover success, no eligible results, invalid Product facts, and catalog transport failure.
- [ ] An opt-in integration scenario creates a catalog-backed Validated Candidate through the runtime Adapter.

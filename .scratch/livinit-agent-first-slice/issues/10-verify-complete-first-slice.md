# 10 — Verify the complete first slice

**What to build:** Demonstrate the complete browser-to-agent contract through Agent Server with the configured live model and Product catalog: create a catalog-backed Design, apply its returned operations as the caller, continue the Conversation Thread, move a Product Instance, answer a Design question, and observe safe failure behavior.

**Blocked by:** 07 — Connect the supplied Product catalog and RAG source; 08 — Restore a Conversation Thread after Agent Server restart; 09 — Return a non-blocking top-down Preview.

**Status:** ready-for-agent

- [ ] One live run creates a replay-verified Validated Candidate from an empty rectangular Baseline Design.
- [ ] A later turn uses the caller-applied document as the new Baseline Design and changes only the requested Product Instance.
- [ ] The same Conversation Thread can answer a Design question and reject an unsupported request without operations.
- [ ] The full executable contract suite covers invalid input, no change, one repair, Candidate failure, implementation failure, Preview failure, and stale batches.
- [ ] All eight Studio Operation schemas remain compatible with the current public contract even though the first slice emits only its enabled subset.
- [ ] Agent Server restart persistence, model/tool limits, catalog privacy, identity ownership, operation replay, formatting, and static checks all pass.
- [ ] Runtime code has no dependency on sibling repository orchestration or mutable pipeline State.

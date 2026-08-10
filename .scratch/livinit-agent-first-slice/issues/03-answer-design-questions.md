# 03 — Answer Design questions with bounded conversation context

**What to build:** A caller can ask a question about the current Baseline Design and receive a bounded, evidence-backed answer from the single Designer without changing the Design or producing Studio Operations.

**Blocked by:** 02 — Classify and safely reject unsupported requests.

**Status:** ready-for-agent

- [ ] One Designer harness returns a typed `DesignAnswer` for `design_question`.
- [ ] The Designer sees the current request, relevant Baseline Design evidence, and an explicitly bounded projection of earlier user-visible messages.
- [ ] The result references the evidence used and contains no Proposed Operation Batch.
- [ ] Model and Product-tool transcripts do not become authoritative Design evidence or application-owned thread State.
- [ ] Model- and tool-call limits terminate safely as `run_failed` without a partial answer or Candidate Design.

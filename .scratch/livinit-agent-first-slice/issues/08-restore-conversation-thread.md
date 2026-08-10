# 08 — Restore a Conversation Thread after Agent Server restart

**What to build:** A caller can continue the same Conversation Thread after the local Agent Server process restarts, while the caller's Studio document remains the only authoritative Design and stale or conflicting Baseline Designs fail before model invocation.

**Blocked by:** 03 — Answer Design questions with bounded conversation context.

**Status:** ready-for-agent

- [ ] Application-owned thread State contains only user-visible messages, the last Baseline Design revision, and its canonical digest.
- [ ] Deterministic reducers append messages and update baseline markers; models cannot mutate thread State.
- [ ] A lower revision or same-revision digest conflict returns `invalid_input` before classification.
- [ ] A newer authoritative Baseline Design is accepted without checkpointing a duplicate Design, Candidate, report, operation batch, or result.
- [ ] Restarting Agent Server with the same local checkpoint data restores the thread and permits another turn.
- [ ] Direct graph tests use an in-memory saver and make no restart-durability claim.

# 01 — Reject invalid Baseline Designs through the Module

**What to build:** A caller can invoke the Design Conversation Module through Agent Server with a Studio Design document and receive a typed `invalid_input` result before any model runs when the Baseline Design is malformed or its Room is unsupported. This slice establishes the executable caller/result contracts and public Studio Operation compatibility shapes needed by later tickets.

**Blocked by:** None — can start immediately.

**Status:** ready-for-agent

- [ ] The project installs and exposes a registered Design Conversation graph through Agent Server.
- [ ] Pydantic models validate the caller input, terminal-result union, Product facts, and all eight public Studio Operation shapes.
- [ ] A malformed document or non-rectangular Room returns `invalid_input` without invoking a model or producing Studio Operations.
- [ ] Room normalization and the canonical Baseline Design digest are deterministic and covered by focused tests.
- [ ] Local credentials and Agent Server checkpoint data are ignored by version control.

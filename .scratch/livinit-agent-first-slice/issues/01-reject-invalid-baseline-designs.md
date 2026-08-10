# 01 — Reject invalid Baseline Designs through the Module

**What to build:** A caller can invoke the Design Conversation Module through Agent Server with a Studio Design document and receive a typed `invalid_input` result before any model runs when the Baseline Design is malformed or its Room is unsupported. This slice establishes the executable caller/result contracts and public Studio Operation compatibility shapes needed by later tickets.

**Blocked by:** None — can start immediately.

**Status:** done — 56ce02c, 532332e (branch feat/first-slice-deterministic-core)

- [x] The project installs and exposes a registered Design Conversation graph through Agent Server.
- [x] Pydantic models validate the caller input, terminal-result union, Product facts, and all eight public Studio Operation shapes.
- [x] A malformed document or non-rectangular Room returns `invalid_input` without invoking a model or producing Studio Operations.
- [x] Room normalization and the canonical Baseline Design digest are deterministic and covered by focused tests.
- [x] Local credentials and Agent Server checkpoint data are ignored by version control.

---
status: superseded by ADR-0015
---

# Keep the prototype in memory and agent-focused

The first `livinit-agent` prototype proves the end-to-end interaction between a front end and the agent workflow. It keeps working State and Design Artifacts in memory and excludes backend persistence, authentication, billing, durable revision history, production concurrency, and storage integration; production-oriented decisions already recorded remain later design targets rather than prototype requirements.

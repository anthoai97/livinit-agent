---
status: accepted
---

# Use LLM classification with LangGraph control

An LLM interprets an ambiguous user request and maps it to a supported action, while LangGraph deterministically controls agent order, validation gates, repair ownership, retries, rendering, and completion. This preserves natural-language flexibility without giving a model authority to invent workflow steps, bypass factual checks, or create unbounded routing loops.

## Considered Options

- A full LLM Orchestrator was rejected because its workflow choices would be harder to constrain, reproduce, and test.
- Fully deterministic request classification was rejected because conversational design requests can be ambiguous.

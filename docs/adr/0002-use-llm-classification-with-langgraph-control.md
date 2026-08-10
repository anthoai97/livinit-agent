---
status: accepted
---

# Use LLM classification with LangGraph control

An LLM interprets an ambiguous user request and maps it to one of the four first-slice Root Actions, while LangGraph deterministically selects the branch and bounds proposal, factual Validation, operation construction, one complete repair, and completion. This preserves natural-language flexibility without giving a model authority to invent workflow steps, bypass factual checks, or create unbounded routing loops.

## Considered Options

- A full LLM Orchestrator was rejected because its workflow choices would be harder to constrain, reproduce, and test.
- Fully deterministic request classification was rejected because conversational design requests can be ambiguous.

# Active Architecture Decisions

These ADRs are implementation requirements for the first slice:

- [ADR-0001](0001-build-an-independent-livinit-agent-service.md) — own the new runtime while allowing characterized extraction of pure deterministic behavior.
- [ADR-0002](0002-use-llm-classification-with-langgraph-control.md) — use model classification with bounded LangGraph control.
- [ADR-0005](0005-keep-design-evidence-outside-model-transcripts.md) — keep authoritative Design evidence outside model transcripts.
- [ADR-0007](0007-build-the-room-model-deterministically.md) — normalize trusted Room facts deterministically.
- [ADR-0015](0015-use-langgraph-memory-without-product-persistence.md) — use Agent Server persistence for minimal conversation memory, not another Design.
- [ADR-0016](0016-return-granular-studio-operations.md) — return granular public Studio Operations.
- [ADR-0017](0017-use-catalog-eligibility-without-stock-claims.md) — distinguish Catalog Eligibility from stock availability.
- [ADR-0018](0018-require-a-rectangular-studio-baseline.md) — require a rectangular room-backed baseline.
- [ADR-0019](0019-return-validated-candidate-without-persistence.md) — distinguish Validation from caller persistence.
- [ADR-0020](0020-use-one-designer-with-catalog-tools.md) — start with one Designer and Product tools.
- [ADR-0021](0021-repair-the-complete-candidate-once.md) — permit one whole-Candidate repair.

Superseded, proposed production, and historical decisions are listed in [archive/README.md](archive/README.md). They are context only and do not define the first implementation.

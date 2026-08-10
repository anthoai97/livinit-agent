# Legacy Reference and Reuse Rule

## Purpose

Sibling `livinit_pipeline` and `web-pipeline` contain observable business behavior, public Studio contracts, and proven deterministic logic. The new repository owns its runtime and orchestration, but it does not need to rediscover correct geometry or document-reduction behavior.

The active specification, architecture, validation rules, and ADRs in this repository remain authoritative when legacy behavior conflicts.

## Learn from `livinit_pipeline`

Use it to understand:

- Product, Room, budget, and placement behavior.
- Catalog and RAG fields and limitations.
- Geometry, collision, opening, and tolerance edge cases.
- Failure and repair scenarios worth characterizing.

Useful evidence:

- [Current routes](../../livinit_pipeline/src/nodes/orchestrator_routes.py)
- [RAG scoping](../../livinit_pipeline/src/nodes/rag_scope_assets.py)
- [Product selection](../../livinit_pipeline/src/nodes/asset_selection)
- [Layout geometry](../../livinit_pipeline/src/core/geometry)
- [Layout Validation](../../livinit_pipeline/src/core/layout)
- [Studio V2 mapping](../../livinit_pipeline/src/api/design_v2_mapper.py)

## Learn from `web-pipeline`

Use it for public compatibility facts:

- [Studio V2 document and operation types](../../web-pipeline/types/design-v2.ts)
- [Operation reduction](../../web-pipeline/features/design-session/designV2Reducer.ts)
- [Operation batching and revisions](../../web-pipeline/features/design-session/pendingOperations.ts)
- [Scene-to-operation mapping](../../web-pipeline/features/design-session/sceneOperations.ts)

The eight Studio Operation shapes, 1-50 batch limit, ordered application, per-operation revisions, and authoritative Product resolution are real constraints.

## Allowed extraction

Pure deterministic logic may be extracted or adapted into `livinit-agent` when all conditions hold:

1. The behavior is required by the active first-slice docs.
2. The extracted code has no runtime dependency on a sibling repository.
3. Its inputs and outputs are narrowed to the new Pydantic/domain models.
4. Characterization tests capture the legacy behavior before adaptation.
5. The new copy is owned, named, and simplified for this repository.
6. The source path is noted in the characterization test or commit context.

Good candidates include geometry primitives, Studio document reduction, operation diff behavior, and pure mapping functions.

## Prohibited reuse

Do not import or copy:

- Legacy orchestration, node arrays, route profiles, or retry loops.
- Broad mutable pipeline State and callback fields.
- Agent prompts, model loops, or CSV catalog payloads.
- Backend persistence and production integration code.

When behavior matters, map it to [CONTEXT.md](../CONTEXT.md), keep the first-slice scope in [SPEC.md](SPEC.md), and test it through the Module described in [ARCHITECTURE.md](ARCHITECTURE.md).


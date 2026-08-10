# Factual Validation

Validation is ordinary Python and checks only factual Candidate Design constraints. Studio Operation construction and replay verification happen afterward and are not Validation checks.

## Proposal prerequisites

Before geometric checks, deterministic code verifies that the proposal can become a complete Candidate Design. It must have:

- A usable rectangular Room Model.
- A freshly hydrated Product Snapshot for every newly selected Product identity.
- A usable baseline Product Snapshot for every preserved Product Instance.
- One stable Product Instance for every selected quantity.
- One placement per Product Instance.
- No placement referencing an unknown Product or Product Instance.
- Every explicitly requested first-slice Product type (sofa, coffee table, or rug)
  represented by an eligible Product Instance.

An unknown, invented, deleted, dead-linked, or otherwise ineligible Product identity is a Validation Issue. Catalog transport failure is a `run_failed` infrastructure error. All prerequisite issues follow the same one-repair budget as geometric issues. Missing numbers are never interpreted as zero.

## Coordinates

- Distances are metres.
- Origin is the bottom-left finished-floor corner.
- +X points right, +Y points up in the floor plane, and +Z is height.
- Product position is its center.
- `rotation[2]` is yaw in radians: `0=+X`, `pi/2=+Y`, `pi=-X`, `3pi/2=-Y`.
- Product depth follows its front direction; width is perpendicular.
- Validation uses full precision.

## Room

The first slice accepts one axis-aligned rectangle:

```text
room_area = [width, depth]
room_vertices = [[0, 0], [width, 0], [width, depth], [0, depth]]
```

Equivalent cyclic ordering is normalized. Width, depth, and wall height must be positive and finite. Other polygons are unsupported rather than silently converted.

Every door or window must reference a valid wall, have positive finite dimensions, lie on that wall within 1 mm, and fit within the wall interval. Invalid trusted geometry fails before the Designer runs.

## Product facts

A newly selected Product is Catalog Eligible only when its fresh Product Snapshot contains:

- Durable UUID Product identity.
- Usable durable model reference.
- Positive finite width, depth, and height.
- Evidence that it is not deleted, model-missing, or dead-linked.

Catalog Eligibility is not stock availability. The first slice makes no stock or procurement claim.

For a budget-constrained new Design, every newly selected Product must have a positive USD catalog price. Unknown price stays unknown and never becomes zero. Known Cost is the decimal sum of `price x quantity`; the user's maximum has no percentage allowance.

A move preserves the caller-owned Product Snapshots already present in the baseline; it does not require current catalog rehydration because it introduces no Product. Baseline Product dimensions still must be usable for spatial checks, or the baseline is `invalid_input`.

## Footprints

Validation uses two-dimensional oriented rectangles derived from Product width, Product depth, positive Instance scale, and yaw.

Internal footprint behavior is deterministic:

- `solid` participates in Product collision and door-clearance checks.
- `surface_covering` may overlap solid Products and door zones but must remain inside the Room.

The initial surface-covering category set is `rug`, `runner`, `area_rug`, and `carpet` after category normalization.

The first slice validates floor-plan placement only. Products requiring wall, ceiling, or tabletop support are ineligible.

## Numeric policy

- Room-bound tolerance: 0.001 m.
- Positive-area threshold: `1e-6 m²`.
- Touching edges are valid.
- Collision or door failure requires intersection area greater than `1e-6 m²`.

The same policy applies to initial proposals, repair proposals, and final Validation.

## Enabled checks

### Completeness

Every selected quantity has exactly one Product Instance and placement. Every Product Instance references its selected Product Snapshot.

For the first-slice demo vocabulary, an explicit request for a sofa/couch, coffee
table, or rug/carpet/runner must include a hydrated Product in the corresponding
catalog category. A partial proposal is repaired rather than reported as a validated
success. Broader semantic brief interpretation remains model-owned and deferred.

For `new_design`, Product Selection is non-empty. For `move_product_instances`, deterministic Candidate construction copies the baseline and changes only requested existing targets. Whether the resulting Candidate needs any operations is decided by the later diff.

### Room bounds

Every footprint, including a surface covering, lies inside the Room within tolerance.

### Product collision

Two solid footprints fail when their intersection area exceeds the threshold. Surface coverings are excluded.

### Door clearance

Each door has an inward rectangular clear zone equal to the opening width by 0.60 m depth. This is doorway clearance, not a hinge or swing simulation. A solid footprint fails when overlap exceeds the threshold.

### Budget

For `new_design`, Known Cost cannot exceed the optional USD maximum. When no maximum exists, unknown cost produces non-blocking incomplete-cost evidence. A move must preserve baseline Product identities, quantities, prices, and Known Cost exactly; it cannot introduce or repair a budget violation because Product and budget changes are deferred.

### Catalog Eligibility

Every Product newly selected by the proposal must remain eligible after fresh post-proposal hydration. Existing baseline Products are not converted into unsupported stock or procurement claims.

## Validation Report

The report contains:

```text
Validation Report
|- status: pass | fail
|- checks
`- issues
```

Each issue contains the failed rule, affected identities, factual evidence, and a user-safe explanation. Stable issue registries, fingerprints, owner assignment, and retry counters are deferred.

## Repair

When hydration, Candidate construction, or factual Validation fails, all deterministic issues are returned to the Designer once. The replacement proposal is freshly hydrated and all factual checks rerun. A second failure returns `candidate_failed` with no operation batch.

## Validated Candidate

A Candidate becomes a Validated Candidate when:

1. Every factual Validation check passes.
2. One deterministic diff produces 1-50 enabled first-slice operations.
3. Reapplying that exact diff result to the baseline reproduces the Candidate exactly.

The diff is not rerun to create the response. Its verified operation objects become the Proposed Operation Batch. More than 50 required operations is a repairable Candidate Size Issue, not a Validation Issue. An unsupported operation type, diff exception, or replay mismatch is an implementation failure and returns `run_failed` without Designer repair.

Preview is generated afterward and is non-blocking. No Design Reviewer participates in first-slice acceptance.

## Deferred checks

- Stock or procurement availability.
- Door swing arcs.
- Through-room circulation.
- Window access and daylight.
- Wall, ceiling, and tabletop support.
- Mesh-level collision.
- Shipping, installation, and service costs.
- Currency conversion.

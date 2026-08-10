---
status: accepted
---

# Use Catalog Eligibility without stock claims

The supplied catalog provides Product identity, model references, dimensions, normalized price, and descriptive facts, but no stock status, availability timestamp, source currency, or price provenance. The prototype checks Catalog Eligibility, configures the supplied catalog as USD, rejects missing or invalid commercial facts for budget-constrained selection, and makes no claim that an eligible Product is in stock or currently purchasable.

## Consequences

This supersedes stock-availability assumptions in earlier prototype drafts and ADR-0003. Availability Evidence and procurement validation remain deferred until a real Adapter can provide them. Unknown prices never become zero, and the user's maximum budget has no legacy percentage allowance.

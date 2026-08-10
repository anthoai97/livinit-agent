# 09 — Return a non-blocking top-down Preview

**What to build:** A caller receiving a replay-verified Validated Candidate also receives a deterministic top-down Preview when generation succeeds, while Preview failure remains visible but never invalidates the Candidate Design.

**Blocked by:** 06 — Create a catalog-backed Candidate Design.

**Status:** ready-for-agent

- [ ] Preview generation runs only after factual Validation, operation diff, and replay verification succeed.
- [ ] The Preview depicts the verified Candidate Design rather than an earlier proposal or model output.
- [ ] Successful generation returns a caller-usable Preview result with `validated_candidate`.
- [ ] Preview failure returns safe failure evidence inside `validated_candidate` and does not change its operation batch.
- [ ] Preview bytes and implementation paths do not enter application-owned thread State or model-visible context.

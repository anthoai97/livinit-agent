# Livinit Agent First Slice

Status: approved

Implement the smallest valuable browser-to-agent workflow: accept a caller-owned rectangular Baseline Design, create one catalog-backed Candidate Design, move existing Product Instances, answer Design questions, reject unsupported requests safely, and preserve user-visible conversation continuity across an Agent Server restart.

The first slice uses one bounded Designer, factual Validation, one deterministic Studio Operation diff with replay verification, at most one whole-Candidate repair, caller-owned Design persistence, and an optional non-blocking Preview.

Product replacement and all other Root Actions remain outside this effort.

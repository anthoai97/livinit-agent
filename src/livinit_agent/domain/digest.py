"""The canonical Baseline Design digest.

SHA-256 over the validated Pydantic document serialized as UTF-8 JSON with sorted
object keys, compact separators, explicit nulls, and preserved array order (see
``docs/ARCHITECTURE.md``). This one shared function computes every stored and
compared digest.
"""

from __future__ import annotations

import hashlib
import json

from livinit_agent.contracts.studio import StudioDesignDocument


def canonical_json(document: StudioDesignDocument) -> str:
    """The exact byte-stable string the digest is taken over (utf-8 on encode)."""
    payload = document.model_dump(mode="json")
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def baseline_digest(document: StudioDesignDocument) -> str:
    return hashlib.sha256(canonical_json(document).encode("utf-8")).hexdigest()

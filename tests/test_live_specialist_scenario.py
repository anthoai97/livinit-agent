"""Opt-in configured-provider + PostgreSQL RAG specialist smoke scenario.

It is deliberately excluded from ordinary CI: set ``LIVINIT_LIVE_TESTS=1``, a
configured model-provider credential, and ``RAG_CONNECTION_STRING`` to exercise
the deployed seams against real catalog evidence.
"""

from __future__ import annotations

import os
from typing import Any, cast

import pytest

from livinit_agent.graph import build_design_conversation

from .factories import studio_document

_REQUIRED_ENV = ("LIVINIT_LIVE_TESTS", "RAG_CONNECTION_STRING")


@pytest.mark.live
def test_configured_model_and_postgres_rag_complete_specialist_living_room() -> None:
    missing = [name for name in _REQUIRED_ENV if not os.environ.get(name)]
    if os.environ.get("LIVINIT_LIVE_TESTS") != "1" or missing:
        pytest.skip(
            "opt in with LIVINIT_LIVE_TESTS=1, RAG_CONNECTION_STRING, and the configured "
            "model provider credential"
        )

    result = cast(
        dict[str, Any],
        build_design_conversation().compile().invoke(
            {
                "message": "Design a living room with a sofa, small coffee table, and rug.",
                "baseline": studio_document(),
                "baseline_revision": 0,
            },
            config={"configurable": {"thread_id": "live-specialist-scenario"}},
        )["result"],
    )

    assert result["result"] == "validated_candidate"
    categories = {
        entity["asset_snapshot"]["category"] for entity in result["design"]["entities"].values()
    }
    assert {"sofa", "coffee_table", "rug"}.issubset(categories)
    assert result["replay_verified"] is True

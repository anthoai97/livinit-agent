"""Seam 2: the caller input contract and the terminal-result union."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import pytest
from pydantic import TypeAdapter, ValidationError

from livinit_agent.contracts.io import (
    CallerInput,
    InvalidInput,
    TerminalResult,
    Unsupported,
)

from .factories import studio_document

_RESULTS: TypeAdapter[Any] = TypeAdapter(TerminalResult)


def test_caller_input_parses_a_valid_turn() -> None:
    turn = CallerInput.model_validate(
        {
            "message": "Design a cosy reading corner",
            "baseline": studio_document(),
            "baseline_revision": 3,
            "max_budget_usd": "1500.00",
        }
    )
    assert turn.baseline_revision == 3
    assert turn.max_budget_usd == Decimal("1500.00")
    assert turn.message == "Design a cosy reading corner"


def test_caller_input_defaults_budget_to_none() -> None:
    turn = CallerInput.model_validate(
        {"message": "hi", "baseline": studio_document(), "baseline_revision": 0}
    )
    assert turn.max_budget_usd is None


def test_empty_message_is_rejected() -> None:
    with pytest.raises(ValidationError):
        CallerInput.model_validate(
            {"message": "", "baseline": studio_document(), "baseline_revision": 0}
        )


def test_negative_revision_is_rejected() -> None:
    with pytest.raises(ValidationError):
        CallerInput.model_validate(
            {"message": "hi", "baseline": studio_document(), "baseline_revision": -1}
        )


def test_negative_budget_is_rejected() -> None:
    with pytest.raises(ValidationError):
        CallerInput.model_validate(
            {
                "message": "hi",
                "baseline": studio_document(),
                "baseline_revision": 0,
                "max_budget_usd": "-5",
            }
        )


def test_invalid_input_round_trips_through_the_result_union() -> None:
    result = InvalidInput(code="unsupported_room", message="Room is not a rectangle.")
    reparsed = _RESULTS.validate_python(_RESULTS.dump_python(result, mode="json"))
    assert isinstance(reparsed, InvalidInput)
    assert reparsed.code == "unsupported_room"


def test_result_union_discriminates_by_result_field() -> None:
    parsed = _RESULTS.validate_python({"result": "unsupported", "message": "Out of scope."})
    assert isinstance(parsed, Unsupported)

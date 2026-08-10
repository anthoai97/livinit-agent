"""A scripted StructuredModel for deterministic tests (no credentials, no network).

It returns queued responses in order and records every call so tests can assert
model-request budgets (e.g. the classifier's at-most-one-request rule).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

from langchain_core.messages import BaseMessage
from pydantic import BaseModel

from livinit_agent.designer import AnswerRequest, DesignAnswer, DesignerError

OutputT = TypeVar("OutputT", bound=BaseModel)


class ScriptedStructuredModel:
    def __init__(self, responses: Sequence[BaseModel]) -> None:
        self._responses = list(responses)
        self.calls: list[type[BaseModel]] = []

    @property
    def request_count(self) -> int:
        return len(self.calls)

    def parse(self, messages: Sequence[BaseMessage], schema: type[OutputT]) -> OutputT:
        self.calls.append(schema)
        if not self._responses:
            raise AssertionError("ScriptedStructuredModel ran out of scripted responses")
        response = self._responses.pop(0)
        if not isinstance(response, schema):
            raise AssertionError(
                f"scripted response {type(response).__name__} is not a {schema.__name__}"
            )
        return response


class ScriptedDesigner:
    """A scripted Designer that returns a canned answer or raises a DesignerError."""

    def __init__(
        self,
        *,
        answer: DesignAnswer | None = None,
        raises: DesignerError | None = None,
    ) -> None:
        self._answer = answer
        self._raises = raises
        self.requests: list[AnswerRequest] = []

    def answer(self, request: AnswerRequest) -> DesignAnswer:
        self.requests.append(request)
        if self._raises is not None:
            raise self._raises
        if self._answer is None:
            raise AssertionError("ScriptedDesigner has no scripted answer")
        return self._answer

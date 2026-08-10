"""A scripted StructuredModel for deterministic tests (no credentials, no network).

It returns queued responses in order and records every call so tests can assert
model-request budgets (e.g. the classifier's at-most-one-request rule).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

from langchain_core.messages import BaseMessage
from pydantic import BaseModel

from livinit_agent.designer import (
    AnswerRequest,
    DesignAnswer,
    DesignerError,
    MoveProposal,
    MoveRequest,
    NewDesignProposal,
    NewDesignRequest,
)

OutputT = TypeVar("OutputT", bound=BaseModel)


class ScriptedStructuredModel:
    def __init__(
        self, responses: Sequence[BaseModel], *, raises: Exception | None = None
    ) -> None:
        self._responses = list(responses)
        self._raises = raises
        self.calls: list[type[BaseModel]] = []

    @property
    def request_count(self) -> int:
        return len(self.calls)

    def parse(self, messages: Sequence[BaseMessage], schema: type[OutputT]) -> OutputT:
        self.calls.append(schema)
        if self._raises is not None:
            raise self._raises
        if not self._responses:
            raise AssertionError("ScriptedStructuredModel ran out of scripted responses")
        response = self._responses.pop(0)
        if not isinstance(response, schema):
            raise AssertionError(
                f"scripted response {type(response).__name__} is not a {schema.__name__}"
            )
        return response


class ScriptedDesigner:
    """A scripted Designer returning canned outputs, or raising a DesignerError.

    ``move`` may be a single MoveProposal or a sequence consumed one per call (so the
    repair loop in ticket 05 can script a first and a replacement proposal).
    """

    def __init__(
        self,
        *,
        answer: DesignAnswer | None = None,
        move: MoveProposal | Sequence[MoveProposal] | None = None,
        new_design: NewDesignProposal | Sequence[NewDesignProposal] | None = None,
        raises: DesignerError | None = None,
    ) -> None:
        self._answer = answer
        if move is None:
            self._moves: list[MoveProposal] = []
        elif isinstance(move, MoveProposal):
            self._moves = [move]
        else:
            self._moves = list(move)
        if new_design is None:
            self._new_designs: list[NewDesignProposal] = []
        elif isinstance(new_design, NewDesignProposal):
            self._new_designs = [new_design]
        else:
            self._new_designs = list(new_design)
        self._raises = raises
        self.requests: list[AnswerRequest] = []
        self.move_requests: list[MoveRequest] = []
        self.new_design_requests: list[NewDesignRequest] = []

    def answer(self, request: AnswerRequest) -> DesignAnswer:
        self.requests.append(request)
        if self._raises is not None:
            raise self._raises
        if self._answer is None:
            raise AssertionError("ScriptedDesigner has no scripted answer")
        return self._answer

    def propose_move(self, request: MoveRequest) -> MoveProposal:
        self.move_requests.append(request)
        if self._raises is not None:
            raise self._raises
        if not self._moves:
            raise AssertionError("ScriptedDesigner ran out of scripted move proposals")
        return self._moves.pop(0)

    def propose_new_design(self, request: NewDesignRequest) -> NewDesignProposal:
        self.new_design_requests.append(request)
        if self._raises is not None:
            raise self._raises
        if not self._new_designs:
            raise AssertionError("ScriptedDesigner ran out of scripted new-design proposals")
        return self._new_designs.pop(0)

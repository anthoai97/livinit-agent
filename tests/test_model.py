"""Seam 1 (runtime side): the model seam translates provider failures to ModelError.

The scripted model covers graph behaviour elsewhere; this proves the *runtime*
``LangChainModel`` never lets a raw provider/invocation/structured-output exception
escape — it always surfaces the single ``ModelError`` domain error.
"""

from __future__ import annotations

from typing import cast

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from pydantic import BaseModel

from livinit_agent.model import LangChainModel, ModelError


class _Schema(BaseModel):
    value: str


class _RaisingStructured:
    def invoke(self, messages: list[BaseMessage]) -> object:
        raise RuntimeError("provider unavailable")


class _RaisingChatModel:
    """A chat-model stand-in whose structured runnable fails on invoke."""

    def with_structured_output(
        self, schema: type[BaseModel], **kwargs: object
    ) -> _RaisingStructured:
        return _RaisingStructured()


def test_parse_translates_a_provider_exception_into_model_error() -> None:
    model = LangChainModel(cast(BaseChatModel, _RaisingChatModel()))

    with pytest.raises(ModelError):
        model.parse([HumanMessage(content="hi")], _Schema)

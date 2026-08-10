"""The Model seam.

One of the two seams with two real implementations (see ``docs/ARCHITECTURE.md``):
a configured Gemini chat model at runtime, and a scripted model in tests. Everything
model-driven in the Module goes through ``StructuredModel.parse`` — one constrained
call returning a validated schema instance.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Protocol, TypeVar, cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from pydantic import BaseModel

OutputT = TypeVar("OutputT", bound=BaseModel)

DEFAULT_MODEL = "google_genai:gemini-3.5-flash-lite"


class ModelError(Exception):
    """A model request failed (provider, invocation, or structured-output failure).

    The seam translates any framework/provider exception into this one domain error
    so callers map every model failure to a single stable ``run_failed`` result
    rather than letting a raw provider exception escape the graph.
    """


class StructuredModel(Protocol):
    def parse(self, messages: Sequence[BaseMessage], schema: type[OutputT]) -> OutputT:
        """Run one model request and return an instance of ``schema``."""
        ...


class LangChainModel:
    """Runtime ``StructuredModel`` backed by a LangChain chat model."""

    def __init__(self, model: BaseChatModel) -> None:
        self._model = model

    def parse(self, messages: Sequence[BaseMessage], schema: type[OutputT]) -> OutputT:
        try:
            structured = self._model.with_structured_output(schema)
            return cast(OutputT, structured.invoke(list(messages)))
        except Exception as exc:  # provider, invocation, or structured-output failure
            raise ModelError(str(exc)) from exc


def build_chat_model() -> BaseChatModel:
    """Build the configured runtime chat model (Gemini by default).

    Imported lazily so that importing the graph never requires model credentials or
    the provider package; only a live model-driven run does.
    """
    from langchain.chat_models import init_chat_model

    model_id = os.environ.get("LIVINIT_MODEL", DEFAULT_MODEL)
    return init_chat_model(model_id)


def build_model() -> StructuredModel:
    """Build the configured runtime ``StructuredModel`` (used by the classifier)."""
    return LangChainModel(build_chat_model())

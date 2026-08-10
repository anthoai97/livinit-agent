"""The Model seam.

One of the two seams with two real implementations (see ``docs/ARCHITECTURE.md``):
a configured provider chat model at runtime, and a scripted model in tests.
Everything model-driven in the Module goes through ``StructuredModel.parse`` — one
constrained call returning a validated schema instance.

The active provider comes from the tracked ``config/llm-providers.toml`` file, which
is the single source of truth for profile names, providers, model identifiers, and
the default profile. ``LIVINIT_LLM_PROFILE`` selects a profile; an unset value uses
the file's default (Gemini). API keys are never read from the file — they stay in the
standard provider environment variables. Provider packages import lazily, so
importing the graph and running the deterministic tests need no credentials and never
initialize an unselected provider.
"""

from __future__ import annotations

import os
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TypeVar, cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from pydantic import BaseModel

OutputT = TypeVar("OutputT", bound=BaseModel)

DEFAULT_PROFILE = "gemini"
_PROFILE_ENV = "LIVINIT_LLM_PROFILE"
_CONFIG_PATH_ENV = "LIVINIT_LLM_PROVIDERS_PATH"


class ModelError(Exception):
    """A model request failed (provider, invocation, or structured-output failure).

    The seam translates any framework/provider exception into this one domain error
    so callers map every model failure to a single stable ``run_failed`` result
    rather than letting a raw provider exception escape the graph.
    """


class ModelConfigError(ModelError):
    """The model profile configuration or provider initialization failed.

    Carries an actionable, secret-free operator message (profile, provider, model).
    """


@dataclass(frozen=True)
class ModelProfile:
    name: str
    provider: str
    model: str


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


def _config_path() -> Path:
    override = os.environ.get(_CONFIG_PATH_ENV)
    if override:
        return Path(override)
    # Repo layout: src/livinit_agent/model.py -> parents[2] is the repo root.
    return Path(__file__).resolve().parents[2] / "config" / "llm-providers.toml"


def load_profile(name: str | None = None) -> ModelProfile:
    """Resolve the active model profile from the tracked configuration.

    Selection order: explicit ``name`` argument, then ``LIVINIT_LLM_PROFILE``, then the
    file's ``default``, then ``gemini``. Raises :class:`ModelConfigError` (actionable,
    secret-free) for an unreadable/malformed file or an unknown profile.
    """
    path = _config_path()
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ModelConfigError(f"could not read model config at {path}: {exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ModelConfigError(f"model config {path} is malformed: {exc}") from exc

    profiles = data.get("profiles")
    if not isinstance(profiles, dict) or not profiles:
        raise ModelConfigError(f"model config {path} defines no [profiles]")

    default = data.get("default")
    selected = name or os.environ.get(_PROFILE_ENV) or default or DEFAULT_PROFILE
    profile = profiles.get(selected)
    if not isinstance(profile, dict):
        raise ModelConfigError(
            f"unknown model profile '{selected}'; configured profiles: {sorted(profiles)}"
        )

    provider = profile.get("provider")
    model = profile.get("model")
    if not isinstance(provider, str) or not provider:
        raise ModelConfigError(f"model profile '{selected}' must set a string 'provider'")
    if not isinstance(model, str) or not model:
        raise ModelConfigError(f"model profile '{selected}' must set a string 'model'")
    return ModelProfile(name=str(selected), provider=provider, model=model)


def build_chat_model() -> BaseChatModel:
    """Build the selected provider chat model.

    Imported lazily so importing the graph never requires a provider package or
    credentials; only a live model-driven run does, and only for the selected
    provider. Configuration and provider-initialization failures raise
    :class:`ModelConfigError`.
    """
    from langchain.chat_models import init_chat_model

    profile = load_profile()
    try:
        return init_chat_model(profile.model, model_provider=profile.provider)
    except Exception as exc:
        raise ModelConfigError(
            f"could not initialize model profile '{profile.name}' "
            f"({profile.provider}:{profile.model}): {exc}"
        ) from exc


def build_model() -> StructuredModel:
    """Build the configured runtime ``StructuredModel`` (used by the classifier)."""
    return LangChainModel(build_chat_model())

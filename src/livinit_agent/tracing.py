"""Small, redacted custom-stream events for one Design Conversation invocation."""

from __future__ import annotations

import os
from contextlib import suppress
from typing import Any, Literal

from langgraph.config import get_stream_writer
from pydantic import BaseModel, ConfigDict, Field

from livinit_agent.contracts.design import LoadedSkill
from livinit_agent.runtime_limits import elapsed_turn_ms

TraceEventName = Literal[
    "turn_started",
    "classification_started",
    "classification_completed",
    "specialist_started",
    "specialist_completed",
    "artifact_created",
    "artifact_retained",
    "artifact_invalidated",
    "skill_loaded",
    "catalog_started",
    "catalog_completed",
    "hydration_started",
    "hydration_completed",
    "validation_completed",
    "review_started",
    "review_completed",
    "repair_routed",
    "diff_started",
    "diff_completed",
    "replay_completed",
    "preview_completed",
    "terminal_result",
]

_TRACE_FULL_PAYLOADS_ENV = "LIVINIT_TRACE_FULL_PAYLOADS"


class TraceEvent(BaseModel):
    """A compact, public-safe observability event emitted on LangGraph's custom stream."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["livinit-trace.v1"] = "livinit-trace.v1"
    event: TraceEventName
    turn_id: str = Field(min_length=1)
    run_id: str | None = None
    specialist: str | None = None
    attempt: int | None = Field(default=None, ge=1)
    artifact_ids: list[str] = Field(default_factory=list)
    consumed_artifact_ids: list[str] = Field(default_factory=list)
    loaded_skills: list[LoadedSkill] = Field(default_factory=list)
    elapsed_ms: int = Field(ge=0)
    result: str | None = None
    failure_code: str | None = None
    retryable: bool | None = None
    details: dict[str, str | int | float | bool] = Field(default_factory=dict)
    debug_payload: dict[str, Any] | None = None


def emit_trace(
    event: TraceEventName,
    *,
    turn_id: str,
    run_id: str | None = None,
    specialist: str | None = None,
    attempt: int | None = None,
    artifact_ids: list[str] | None = None,
    consumed_artifact_ids: list[str] | None = None,
    loaded_skills: list[LoadedSkill] | None = None,
    result: str | None = None,
    failure_code: str | None = None,
    retryable: bool | None = None,
    details: dict[str, str | int | float | bool] | None = None,
    debug_payload: dict[str, Any] | None = None,
) -> TraceEvent:
    """Emit one event through LangGraph custom streaming, or no-op outside a run.

    The regular event shape deliberately excludes prompts, provider payloads, raw
    catalog rows, credentials, and connection strings. A caller can attach an
    explicit debug payload only when a local operator enabled the opt-in flag.
    """
    trace = TraceEvent(
        event=event,
        turn_id=turn_id,
        run_id=run_id,
        specialist=specialist,
        attempt=attempt,
        artifact_ids=artifact_ids or [],
        consumed_artifact_ids=consumed_artifact_ids or [],
        loaded_skills=loaded_skills or [],
        elapsed_ms=elapsed_turn_ms(),
        result=result,
        failure_code=failure_code,
        retryable=retryable,
        details=details or {},
        debug_payload=debug_payload if _full_payloads_enabled() else None,
    )
    # Direct unit tests and ordinary ``invoke`` calls have no custom writer.
    with suppress(RuntimeError):
        get_stream_writer()(trace.model_dump(mode="json"))
    return trace


def _full_payloads_enabled() -> bool:
    return os.environ.get(_TRACE_FULL_PAYLOADS_ENV, "").lower() in {"1", "true", "yes", "on"}

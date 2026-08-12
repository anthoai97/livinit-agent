"""Small, process-local limits for one Design Conversation invocation.

These limits cap external model and Tool work without introducing a second workflow
or observability system. Values are intentionally environment-configurable for local
operations; unset values use the ADR-0022 defaults.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextvars import ContextVar, copy_context
from dataclasses import dataclass
from typing import Any, TypeVar

from langchain.agents.middleware import AgentMiddleware

_T = TypeVar("_T")

TOOL_TIMEOUT_SECONDS = 20.0
MODEL_TIMEOUT_SECONDS = 45.0
TURN_TIMEOUT_SECONDS = 180.0


class RuntimeLimitConfigurationError(ValueError):
    """A configured limit is not a finite positive number of seconds."""


class RuntimeLimitExceeded(TimeoutError):
    """An external stage exceeded its configured Tool, model, or turn budget."""

    def __init__(self, stage: str, timeout_seconds: float) -> None:
        super().__init__(f"{stage} exceeded its {timeout_seconds:g}-second time limit")
        self.stage = stage
        self.timeout_seconds = timeout_seconds


class RuntimeTurnTimeoutError(RuntimeLimitExceeded):
    """The graph-level invocation budget expired before a new node began."""


@dataclass(frozen=True)
class RuntimeLimits:
    """The effective bounded-work limits for one invocation."""

    tool_timeout_seconds: float = TOOL_TIMEOUT_SECONDS
    model_timeout_seconds: float = MODEL_TIMEOUT_SECONDS
    turn_timeout_seconds: float = TURN_TIMEOUT_SECONDS

    @classmethod
    def from_environment(cls) -> RuntimeLimits:
        return cls(
            tool_timeout_seconds=_seconds("LIVINIT_TOOL_TIMEOUT_SECONDS", TOOL_TIMEOUT_SECONDS),
            model_timeout_seconds=_seconds("LIVINIT_MODEL_TIMEOUT_SECONDS", MODEL_TIMEOUT_SECONDS),
            turn_timeout_seconds=_seconds("LIVINIT_TURN_TIMEOUT_SECONDS", TURN_TIMEOUT_SECONDS),
        )


@dataclass(frozen=True)
class _TurnBudget:
    started_at: float
    deadline: float


_TURN_BUDGET: ContextVar[_TurnBudget | None] = ContextVar("livinit_turn_budget", default=None)


def start_turn_budget(limits: RuntimeLimits | None = None) -> None:
    """Start the current invocation's wall-clock budget in its execution context."""
    effective = limits or RuntimeLimits.from_environment()
    started_at = time.monotonic()
    _TURN_BUDGET.set(
        _TurnBudget(started_at=started_at, deadline=started_at + effective.turn_timeout_seconds)
    )


def elapsed_turn_ms() -> int:
    """Return elapsed invocation time for a trace event, or zero outside a turn."""
    budget = _TURN_BUDGET.get()
    if budget is None:
        return 0
    return max(0, round((time.monotonic() - budget.started_at) * 1000))


def remaining_turn_seconds() -> float | None:
    """Return the remaining turn budget, when currently inside a graph invocation."""
    budget = _TURN_BUDGET.get()
    return None if budget is None else budget.deadline - time.monotonic()


def ensure_turn_budget() -> None:
    """Fail before starting a new external stage after the total turn budget expires."""
    remaining = remaining_turn_seconds()
    if remaining is not None and remaining <= 0:
        raise RuntimeTurnTimeoutError("turn", 0.0)


def call_with_timeout(
    call: Callable[[], _T],
    *,
    stage: str,
    timeout_seconds: float,
) -> _T:
    """Run one blocking external call within its stage and remaining-turn budget.

    A copied context preserves LangGraph's run context for agent and Tool callbacks.
    Python cannot forcibly kill a synchronous provider thread, but the caller receives
    a safe timeout result and no subsequent work is scheduled for that invocation.
    """
    remaining = remaining_turn_seconds()
    allowed = timeout_seconds if remaining is None else min(timeout_seconds, remaining)
    if allowed <= 0:
        raise RuntimeLimitExceeded("turn", 0.0)

    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="livinit-bounded")
    context = copy_context()
    future = executor.submit(context.run, call)
    try:
        return future.result(timeout=allowed)
    except FutureTimeoutError as exc:
        raise RuntimeLimitExceeded(stage, allowed) from exc
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


class ToolTimeoutMiddleware(AgentMiddleware):
    """Bound a static LangChain Tool call without altering its authorization."""

    def __init__(self, timeout_seconds: float | None = None) -> None:
        self._timeout_seconds = (
            timeout_seconds or RuntimeLimits.from_environment().tool_timeout_seconds
        )

    def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        return call_with_timeout(
            lambda: handler(request), stage="tool", timeout_seconds=self._timeout_seconds
        )


def _seconds(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise RuntimeLimitConfigurationError(
            f"{name} must be a positive number of seconds"
        ) from exc
    if value <= 0 or value == float("inf") or value != value:
        raise RuntimeLimitConfigurationError(f"{name} must be a positive finite number of seconds")
    return value

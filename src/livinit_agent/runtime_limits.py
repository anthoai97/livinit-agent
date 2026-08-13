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
from threading import Lock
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
_ACTIVE_TURN_BUDGETS: dict[str, _TurnBudget] = {}
_ACTIVE_TURN_BUDGETS_LOCK = Lock()


def start_turn_budget(turn_id: str = "direct", limits: RuntimeLimits | None = None) -> None:
    """Start one invocation's wall-clock budget without writing graph State.

    Synchronous LangGraph nodes execute in separate Python contexts, so a ContextVar
    alone cannot carry a deadline from ``prepare_turn`` to later nodes. The bounded,
    process-local ledger is keyed by the invocation's redacted correlation id; every
    graph-node entry activates that same budget and the terminal node removes it.
    """
    effective = limits or RuntimeLimits.from_environment()
    started_at = time.monotonic()
    budget = _TurnBudget(
        started_at=started_at,
        deadline=started_at + effective.turn_timeout_seconds,
    )
    with _ACTIVE_TURN_BUDGETS_LOCK:
        _ACTIVE_TURN_BUDGETS[turn_id] = budget
        _discard_expired_turns_locked(started_at)
    _TURN_BUDGET.set(budget)


def activate_turn_budget(turn_id: str) -> None:
    """Make a previously started invocation budget available in this graph node."""
    with _ACTIVE_TURN_BUDGETS_LOCK:
        budget = _ACTIVE_TURN_BUDGETS.get(turn_id)
    _TURN_BUDGET.set(budget)


def finish_turn_budget(turn_id: str) -> None:
    """Forget an invocation budget after its terminal result has been emitted."""
    with _ACTIVE_TURN_BUDGETS_LOCK:
        _ACTIVE_TURN_BUDGETS.pop(turn_id, None)
    _TURN_BUDGET.set(None)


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


def call_catalog(call: Callable[[], _T]) -> _T:
    """Bound one direct catalog seam operation as a Tool stage.

    Catalog work can be invoked from deterministic hydration as well as through a
    LangChain Tool. Keeping this helper at the seam makes both paths obey the same
    per-call and total-turn limits.
    """
    return call_with_timeout(
        call,
        stage="tool",
        timeout_seconds=RuntimeLimits.from_environment().tool_timeout_seconds,
    )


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
        raise RuntimeTurnTimeoutError("turn", 0.0)

    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="livinit-bounded")
    context = copy_context()
    future = executor.submit(context.run, call)
    try:
        return future.result(timeout=allowed)
    except RuntimeLimitExceeded:
        # ``RuntimeLimitExceeded`` deliberately derives from ``TimeoutError``.  Do
        # not mistake a bounded inner Tool/catalog stage for this outer call timing
        # out, or callers lose the stage needed for a safe terminal response.
        raise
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


def _discard_expired_turns_locked(now: float) -> None:
    """Bound ledger growth when an interrupted synchronous invocation never terminates."""
    expired = [
        turn_id for turn_id, budget in _ACTIVE_TURN_BUDGETS.items() if budget.deadline <= now
    ]
    for turn_id in expired:
        _ACTIVE_TURN_BUDGETS.pop(turn_id, None)

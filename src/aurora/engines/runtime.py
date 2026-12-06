"""Cooperative simulation cancellation and deterministic resource budgets.

Memory accounting is an estimate of solver-owned NumPy buffers, not total process
RSS. Time limits are checked at cooperative checkpoints and cannot preempt a
blocked native-library call.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass


class SimulationCancelled(RuntimeError):
    """Raised when a caller requests cooperative cancellation."""


class ResourceLimitExceeded(RuntimeError):
    """Raised when a declared step, wall-time, or estimated-memory budget is hit."""


class CancellationToken:
    """Thread-safe cancellation signal that can be shared with a running solver."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()


@dataclass(frozen=True)
class ExecutionUsage:
    """Observed cooperative usage counters for one solver run."""

    steps_completed: int
    elapsed_seconds: float
    estimated_peak_memory_bytes: int


class ExecutionBudget:
    """Cooperative limits checked by solver loops and before large allocations."""

    def __init__(
        self,
        *,
        max_steps: int | None = None,
        max_runtime_seconds: float | None = None,
        max_memory_bytes: int | None = None,
        cancellation_token: CancellationToken | None = None,
    ) -> None:
        if max_steps is not None and max_steps < 0:
            raise ValueError("max_steps must be non-negative")
        if max_runtime_seconds is not None and (
            max_runtime_seconds <= 0 or not float(max_runtime_seconds) < float("inf")
        ):
            raise ValueError("max_runtime_seconds must be finite and positive")
        if max_memory_bytes is not None and max_memory_bytes < 1:
            raise ValueError("max_memory_bytes must be positive")
        self.max_steps = max_steps
        self.max_runtime_seconds = max_runtime_seconds
        self.max_memory_bytes = max_memory_bytes
        self.cancellation_token = cancellation_token or CancellationToken()
        self._started = time.monotonic()
        self._steps = 0
        self._estimated_peak = 0

    def check(self, *, estimated_memory_bytes: int = 0) -> None:
        """Check cancellation, elapsed time, and current estimated allocation."""
        if self.cancellation_token.cancelled:
            raise SimulationCancelled("simulation cancelled by caller")
        elapsed = time.monotonic() - self._started
        if self.max_runtime_seconds is not None and elapsed > self.max_runtime_seconds:
            raise ResourceLimitExceeded("simulation wall-time budget exceeded")
        if estimated_memory_bytes < 0:
            raise ValueError("estimated_memory_bytes must be non-negative")
        self._estimated_peak = max(self._estimated_peak, estimated_memory_bytes)
        if (
            self.max_memory_bytes is not None
            and estimated_memory_bytes > self.max_memory_bytes
        ):
            raise ResourceLimitExceeded("estimated solver memory budget exceeded")
        if self.max_steps is not None and self._steps > self.max_steps:
            raise ResourceLimitExceeded("simulation step budget exceeded")

    def check_step_available(self) -> None:
        """Check whether another iteration may start under the current budget."""
        self.check()
        if self.max_steps is not None and self._steps >= self.max_steps:
            raise ResourceLimitExceeded("simulation step budget exceeded")

    def consume_step(self) -> None:
        """Record one completed solver iteration and recheck cooperative limits."""
        self._steps += 1
        self.check()

    def usage(self) -> ExecutionUsage:
        """Return a snapshot of cooperative resource counters."""
        return ExecutionUsage(
            steps_completed=self._steps,
            elapsed_seconds=time.monotonic() - self._started,
            estimated_peak_memory_bytes=self._estimated_peak,
        )

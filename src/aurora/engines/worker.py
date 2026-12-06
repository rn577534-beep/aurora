"""JSON-only subprocess worker for an allowlisted set of AURORA solvers.

This provides process separation, timeout handling, and optional OS memory
limits. It is NOT a hardened security sandbox: it does not isolate filesystem,
network, kernel, or all operating-system resources.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from typing import Any


class WorkerExecutionError(RuntimeError):
    """Raised when an isolated solver worker fails or returns invalid output."""


@dataclass(frozen=True)
class WorkerResult:
    """Small JSON-safe summary returned by an isolated solver process."""

    task: str
    summary: dict[str, Any]
    return_code: int


def _set_memory_limit(memory_limit_bytes: int) -> None:
    """Apply a POSIX address-space ceiling in the child process."""
    import resource

    resource.setrlimit(resource.RLIMIT_AS, (memory_limit_bytes, memory_limit_bytes))


def run_isolated_solver(
    task: str,
    configuration: dict[str, Any],
    *,
    timeout_seconds: float = 30.0,
    memory_limit_bytes: int | None = 1_000_000_000,
) -> WorkerResult:
    """Run one allowlisted solver in a child process using a JSON-only protocol.

    No user-supplied Python code, module path, shell command, or pickle is accepted.
    On platforms without POSIX resource limits, timeout remains available but the
    memory limit is not enforced by this helper.
    """
    if task not in {"fdtd1d_summary", "fdtd2d_tmz_summary"}:
        raise ValueError(f"worker task is not allowlisted: {task}")
    if not isinstance(configuration, dict):
        raise ValueError("configuration must be a JSON object")
    if not 0 < timeout_seconds < float("inf"):
        raise ValueError("timeout_seconds must be finite and positive")
    if memory_limit_bytes is not None and memory_limit_bytes < 64_000_000:
        raise ValueError("memory_limit_bytes must be at least 64 MB")
    try:
        request = json.dumps(
            {"task": task, "configuration": configuration},
            allow_nan=False,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("worker configuration must contain finite JSON values") from exc
    if len(request.encode("utf-8")) > 1_000_000:
        raise ValueError("worker request exceeds the 1 MB protocol limit")

    kwargs: dict[str, Any] = {}
    if memory_limit_bytes is not None and os.name == "posix":
        kwargs["preexec_fn"] = lambda: _set_memory_limit(memory_limit_bytes)

    try:
        completed = subprocess.run(
            [sys.executable, "-m", "aurora.engines.worker"],
            input=request,
            text=True,
            capture_output=True,
            timeout=timeout_seconds,
            check=False,
            shell=False,
            **kwargs,
        )
    except subprocess.TimeoutExpired as exc:
        raise WorkerExecutionError("solver worker exceeded its wall-time limit") from exc
    if completed.returncode != 0:
        detail = completed.stderr.strip()[-2000:]
        try:
            failure = json.loads(completed.stdout)
            detail = str(failure.get("error", detail))[-2000:]
        except json.JSONDecodeError:
            pass
        raise WorkerExecutionError(
            f"solver worker failed with exit code {completed.returncode}: {detail}"
        )
    try:
        response = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise WorkerExecutionError("solver worker returned invalid JSON") from exc
    if not isinstance(response, dict) or response.get("ok") is not True:
        raise WorkerExecutionError(str(response.get("error", "solver worker failed")))
    summary = response.get("summary")
    if not isinstance(summary, dict):
        raise WorkerExecutionError("solver worker response is missing its summary")
    return WorkerResult(task, summary, completed.returncode)


def _dispatch(request: dict[str, Any]) -> dict[str, Any]:
    """Dispatch only fixed, explicitly allowlisted solver tasks."""
    task = request.get("task")
    config = request.get("configuration")
    if not isinstance(config, dict):
        raise ValueError("configuration must be an object")
    if task == "fdtd1d_summary":
        from aurora.electromagnetics.fdtd1d import FDTD1DConfig, simulate_fdtd_1d

        result = simulate_fdtd_1d(FDTD1DConfig(**config))
        return {
            "electric_shape": list(result.electric_field.shape),
            "magnetic_shape": list(result.magnetic_field.shape),
            "maximum_abs_electric": float(abs(result.electric_field).max()),
            "maximum_abs_magnetic": float(abs(result.magnetic_field).max()),
            "courant_number": result.courant_number,
            "final_energy": float(result.discrete_energy[-1]),
        }
    if task == "fdtd2d_tmz_summary":
        from aurora.electromagnetics.fdtd2d import FDTD2DTMzConfig, simulate_fdtd_2d_tmz

        result = simulate_fdtd_2d_tmz(FDTD2DTMzConfig(**config))
        return {
            "electric_shape": list(result.electric_z.shape),
            "magnetic_x_shape": list(result.magnetic_x.shape),
            "magnetic_y_shape": list(result.magnetic_y.shape),
            "maximum_abs_electric": float(abs(result.electric_z).max()),
            "courant_number": result.courant_number,
            "final_energy": float(result.discrete_energy[-1]),
        }
    raise ValueError(f"worker task is not allowlisted: {task}")


def main() -> int:
    """Read one JSON request from stdin and emit one JSON response."""
    try:
        request = json.load(sys.stdin)
        if not isinstance(request, dict):
            raise ValueError("request must be a JSON object")
        response = {"ok": True, "summary": _dispatch(request)}
    except Exception as exc:  # worker boundary: return a structured failure to parent
        response = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    sys.stdout.write(json.dumps(response, allow_nan=False, separators=(",", ":")))
    sys.stdout.flush()
    return 0 if response["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

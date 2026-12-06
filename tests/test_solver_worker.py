import pytest

from aurora.engines.worker import WorkerExecutionError, run_isolated_solver


def _fdtd_config():
    return {
        "cells": 21, "steps": 5, "dx": 1e-3, "dt": 1e-12,
        "source_index": 10, "source_amplitude": 1.0,
        "source_center_time": 2e-12, "source_width": 1e-12,
    }


def test_isolated_worker_runs_allowlisted_fdtd_summary():
    result = run_isolated_solver(
        "fdtd1d_summary", _fdtd_config(), timeout_seconds=20,
        memory_limit_bytes=2_000_000_000,
    )
    assert result.return_code == 0
    assert result.summary["electric_shape"] == [6, 21]
    assert result.summary["courant_number"] <= 1


def test_worker_rejects_unlisted_tasks_and_invalid_configuration():
    with pytest.raises(ValueError, match="allowlisted"):
        run_isolated_solver("arbitrary_python", {})
    with pytest.raises(ValueError, match="JSON"):
        run_isolated_solver("fdtd1d_summary", {"bad": object()})


def test_worker_returns_solver_validation_errors():
    with pytest.raises(WorkerExecutionError, match="worker failed"):
        run_isolated_solver("fdtd1d_summary", {"cells": 1}, timeout_seconds=20)

def test_isolated_worker_runs_allowlisted_2d_tmz_summary():
    config = {
        "nx": 9, "ny": 9, "steps": 3, "dx": 1e-3, "dy": 1e-3,
        "dt": 1e-12, "source_i": 4, "source_j": 4,
        "source_amplitude": 1.0, "source_center_time": 1e-12,
        "source_width": 1e-12,
    }
    result = run_isolated_solver(
        "fdtd2d_tmz_summary", config, timeout_seconds=20,
        memory_limit_bytes=2_000_000_000,
    )
    assert result.summary["electric_shape"] == [4, 9, 9]
    assert result.summary["courant_number"] <= 1

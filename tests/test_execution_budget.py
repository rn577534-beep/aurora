import pytest

from aurora.engines.runtime import (
    CancellationToken,
    ExecutionBudget,
    ResourceLimitExceeded,
    SimulationCancelled,
)


def test_execution_budget_tracks_steps_time_and_estimated_memory():
    budget = ExecutionBudget(max_steps=2, max_memory_bytes=1024)
    budget.check(estimated_memory_bytes=512)
    budget.consume_step()
    budget.consume_step()
    assert budget.usage().steps_completed == 2
    assert budget.usage().estimated_peak_memory_bytes == 512
    with pytest.raises(ResourceLimitExceeded, match="step budget"):
        budget.consume_step()


def test_execution_budget_rejects_estimated_memory_over_limit():
    budget = ExecutionBudget(max_memory_bytes=100)
    with pytest.raises(ResourceLimitExceeded, match="memory"):
        budget.check(estimated_memory_bytes=101)


def test_cancellation_token_stops_cooperative_work():
    token = CancellationToken()
    budget = ExecutionBudget(cancellation_token=token)
    budget.check()
    token.cancel()
    with pytest.raises(SimulationCancelled, match="cancelled"):
        budget.check()


def test_invalid_budgets_are_rejected():
    with pytest.raises(ValueError, match="max_steps"):
        ExecutionBudget(max_steps=-1)
    with pytest.raises(ValueError, match="max_runtime"):
        ExecutionBudget(max_runtime_seconds=0)
    with pytest.raises(ValueError, match="max_memory"):
        ExecutionBudget(max_memory_bytes=0)

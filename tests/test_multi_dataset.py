import pytest

from aurora.multi_dataset import DatasetEvaluation, evaluate_across_datasets


def test_evaluation_keeps_datasets_separate_and_reports_worst_case():
    report = evaluate_across_datasets([
        DatasetEvaluation("lab-a", [1, 2, 3], [1, 2, 3], "study-a"),
        DatasetEvaluation("lab-b", [1, 2, 3], [2, 2, 4], "study-b"),
    ])
    assert report.dataset_count == 2
    assert report.declared_independence_groups == ("study-a", "study-b")
    assert report.macro_rmse == pytest.approx((0 + (2 / 3) ** 0.5) / 2)
    assert report.worst_dataset_id == "lab-b"
    assert [item["count"] for item in report.dataset_metrics] == [3, 3]


def test_evaluation_does_not_assume_ungrouped_datasets_are_independent():
    report = evaluate_across_datasets([
        DatasetEvaluation("dataset-a", [1, 2, 3], [1, 2, 3]),
    ])
    assert report.declared_independence_groups == ()
    assert report.datasets_without_declared_group == ("dataset-a",)
    assert any("no declared" in warning for warning in report.warnings)


def test_evaluation_rejects_duplicate_ids_and_empty_input():
    with pytest.raises(ValueError, match="at least one"):
        evaluate_across_datasets([])
    with pytest.raises(ValueError, match="unique"):
        evaluate_across_datasets([
            DatasetEvaluation("same", [1, 2, 3], [1, 2, 3]),
            DatasetEvaluation("same", [1, 2, 3], [1, 2, 3]),
        ])

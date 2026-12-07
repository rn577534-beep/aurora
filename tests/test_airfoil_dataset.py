import hashlib

import numpy as np
import pytest

from aurora.datasets.airfoil import parse_airfoil_self_noise


def test_airfoil_parser_validates_schema_and_fingerprints_exact_source_bytes():
    raw = (
        b"1000 5 0.1 40 0.001 120.5\n"
        b"2000 7 0.2 50 0.002 121.5\n"
    )
    result = parse_airfoil_self_noise(raw, expected_rows=2)
    assert result.values.shape == (2, 6)
    assert result.row_count == 2
    assert result.source_sha256 == hashlib.sha256(raw).hexdigest()
    assert np.isfinite(result.values).all()


@pytest.mark.parametrize(
    "raw, expected, message",
    [
        (b"", 1, "non-empty"),
        (b"1 2 3 4 5", 1, "six numeric"),
        (b"1 2 3 4 5 6\n", 2, "expected 2 rows"),
        (b"1 2 3 4 5 nope\n", 1, "non-numeric"),
        (b"1 2 3 4 5 nan\n", 1, "non-finite"),
        (b"0 2 3 4 5 6\n", 1, "must be positive"),
    ],
)
def test_airfoil_parser_rejects_bad_data(raw, expected, message):
    with pytest.raises(ValueError, match=message):
        parse_airfoil_self_noise(raw, expected_rows=expected)


def test_group_holdout_keeps_complete_experimental_conditions_together():
    from aurora.datasets.airfoil import make_group_holdout_indices

    groups = np.repeat(np.array([[0.0, 0.1], [5.0, 0.1], [10.0, 0.2], [15.0, 0.2]]), 4, axis=0)
    train, test, group_count = make_group_holdout_indices(
        groups, test_fraction=0.25, random_state=8
    )
    assert group_count == 4
    assert set(train).isdisjoint(set(test))
    assert len(train) + len(test) == len(groups)
    for key in np.unique(groups, axis=0):
        indices = np.flatnonzero(np.all(groups == key, axis=1))
        assert np.all(np.isin(indices, train)) or np.all(np.isin(indices, test))


def test_concrete_parser_reads_validated_xls_schema_with_mocked_reader(monkeypatch):
    import sys
    import types

    from aurora.datasets.concrete import parse_concrete_compressive_strength

    headers = [
        "Cement (component 1)", "Blast Furnace Slag", "Fly Ash", "Water",
        "Superplasticizer", "Coarse Aggregate", "Fine Aggregate", "Age (day)",
        "Concrete compressive strength",
    ]
    rows = [
        [100, 20, 0, 180, 2, 900, 800, 28, 35],
        [120, 10, 5, 175, 3, 890, 810, 56, 42],
    ]

    class FakeSheet:
        nrows = 3
        ncols = 9

        def row_values(self, index):
            return headers if index == 0 else rows[index - 1]

    class FakeWorkbook:
        def sheet_by_index(self, index):
            assert index == 0
            return FakeSheet()

        def release_resources(self):
            pass

    monkeypatch.setitem(
        sys.modules,
        "xlrd",
        types.SimpleNamespace(open_workbook=lambda **kwargs: FakeWorkbook()),
    )
    result = parse_concrete_compressive_strength(b"fake-xls", expected_rows=2)
    assert result.values.shape == (2, 9)
    assert result.row_count == 2
    assert result.values[1, -1] == 42.0
    assert len(result.source_sha256) == 64


def test_concrete_parser_rejects_empty_workbook():
    from aurora.datasets.concrete import parse_concrete_compressive_strength

    with pytest.raises(ValueError, match="non-empty"):
        parse_concrete_compressive_strength(b"")

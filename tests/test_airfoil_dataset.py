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

import numpy as np
import pytest

from aurora.validation import make_split


@pytest.mark.parametrize("strategy", ["random", "forward"])
def test_three_way_split_is_disjoint_and_complete(strategy):
    split = make_split(100, strategy=strategy, random_state=9)
    all_indices = np.concatenate((split.train, split.validation, split.test))
    assert sorted(all_indices.tolist()) == list(range(100))
    assert len(np.unique(all_indices)) == 100


def test_random_split_is_reproducible():
    first = make_split(80, random_state=17)
    second = make_split(80, random_state=17)
    np.testing.assert_array_equal(first.train, second.train)
    np.testing.assert_array_equal(first.validation, second.validation)
    np.testing.assert_array_equal(first.test, second.test)


def test_forward_split_respects_order():
    split = make_split(50, strategy="forward")
    assert split.train.max() < split.validation.min()
    assert split.validation.max() < split.test.min()


@pytest.mark.parametrize("kwargs", [
    {"sample_count": 5},
    {"sample_count": 20, "strategy": "group"},
    {"sample_count": 20, "test_fraction": 0.8},
])
def test_invalid_split_configuration_rejected(kwargs):
    with pytest.raises(ValueError):
        make_split(**kwargs)

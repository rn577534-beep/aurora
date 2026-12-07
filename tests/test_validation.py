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


def test_grouped_three_way_split_keeps_groups_disjoint():
    import numpy as np

    from aurora.validation import make_grouped_split_indices

    groups = np.repeat(np.arange(12), 3).reshape(-1, 1)
    split = make_grouped_split_indices(groups, random_state=19)
    train_groups = set(groups[split.train, 0])
    validation_groups = set(groups[split.validation, 0])
    test_groups = set(groups[split.test, 0])
    assert train_groups.isdisjoint(validation_groups)
    assert train_groups.isdisjoint(test_groups)
    assert validation_groups.isdisjoint(test_groups)
    assert split.strategy == "grouped"


def test_grouped_three_way_split_is_reproducible_and_rejects_too_few_groups():
    import numpy as np

    from aurora.validation import make_grouped_split_indices

    groups = np.repeat(np.arange(10), 2).reshape(-1, 1)
    first = make_grouped_split_indices(groups, random_state=23)
    second = make_grouped_split_indices(groups, random_state=23)
    assert np.array_equal(first.train, second.train)
    assert np.array_equal(first.validation, second.validation)
    assert np.array_equal(first.test, second.test)
    with pytest.raises(ValueError, match="three distinct"):
        make_grouped_split_indices(np.repeat(np.arange(2), 4).reshape(-1, 1))

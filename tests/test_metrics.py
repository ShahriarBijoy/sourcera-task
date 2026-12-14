import pytest

from newsroom.metrics import accuracy, bootstrap_interval, macro_f1, smallest_within_one_se, wilson_interval


def test_macro_f1_counts_every_topic_the_same():
    # Topic a: F1 = 6/7. Topic b is never found: F1 = 0. Accuracy hides that, macro-F1 does not.
    truth, predicted = ["a", "a", "a", "b"], ["a", "a", "a", "a"]
    assert accuracy(truth, predicted) == 0.75
    assert macro_f1(truth, predicted) == pytest.approx((6 / 7 + 0) / 2)


def test_bootstrap_interval_contains_the_value_and_repeats():
    truth, predicted = ["a", "b"] * 50, ["a"] * 50 + ["b"] * 50
    low, high = bootstrap_interval(accuracy, truth, predicted)
    assert low < 0.5 < high
    assert [low, high] == bootstrap_interval(accuracy, truth, predicted)


def test_paired_difference_of_equal_answers_is_zero():
    truth = ["a", "b"] * 20
    assert bootstrap_interval(accuracy, truth, truth, other=truth) == [0.0, 0.0]


def test_smallest_c_within_one_standard_error():
    scores = {1.0: [0.70, 0.72, 0.71], 10.0: [0.84, 0.86, 0.85], 100.0: [0.83, 0.88, 0.85]}
    assert smallest_within_one_se(scores) == 10.0


def test_wilson_interval():
    low, high = wilson_interval(5, 8)
    assert low == pytest.approx(0.306, abs=0.001) and high == pytest.approx(0.863, abs=0.001)

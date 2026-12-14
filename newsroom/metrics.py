"""Small statistics helpers, shared by Part 1 and the checker evaluation."""
import math

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

RESAMPLES = 2000
SEED = 42


def macro_f1(truth, predicted) -> float:
    """The F1 of every class, averaged, so a small topic counts as much as a big one."""
    return float(f1_score(truth, predicted, average="macro", zero_division=0))


def accuracy(truth, predicted) -> float:
    return float(accuracy_score(truth, predicted))


def smallest_within_one_se(scores: dict[float, list[float]]) -> float:
    """Pick the smallest C whose mean score is within one standard error of the best mean."""
    means = {c: float(np.mean(folds)) for c, folds in scores.items()}
    best = max(means, key=means.get)
    standard_error = float(np.std(scores[best], ddof=1) / math.sqrt(len(scores[best])))
    return min(c for c, mean in means.items() if mean >= means[best] - standard_error)


def bootstrap_interval(metric, truth, predicted, other=None) -> list[float]:
    """95% interval from resampling the articles with replacement.

    With `other`, the interval is for metric(predicted) - metric(other) on the same resamples.
    """
    truth, predicted = np.asarray(truth), np.asarray(predicted)
    other = None if other is None else np.asarray(other)
    generator = np.random.default_rng(SEED)
    values = []
    for _ in range(RESAMPLES):
        rows = generator.integers(0, len(truth), len(truth))
        value = metric(truth[rows], predicted[rows])
        if other is not None:
            value -= metric(truth[rows], other[rows])
        values.append(value)
    return [float(value) for value in np.percentile(values, [2.5, 97.5])]


def wilson_interval(hits: int, total: int) -> list[float]:
    """95% interval for a share. It stays sensible for small samples, unlike the normal one."""
    if total == 0:
        return [0.0, 1.0]
    z = 1.96
    share = hits / total
    centre = share + z**2 / (2 * total)
    spread = z * math.sqrt(share * (1 - share) / total + z**2 / (4 * total**2))
    scale = 1 + z**2 / total
    return [max(0.0, (centre - spread) / scale), min(1.0, (centre + spread) / scale)]

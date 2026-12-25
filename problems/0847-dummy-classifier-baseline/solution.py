import numpy as np
from collections import Counter


def dummy_classifier(y_train, n_test, strategy, constant=None):
    """
    Produce baseline predictions of length n_test using the given strategy.
    Returns a Python list of predicted labels.
    """

    if n_test < 0:
        raise ValueError("n_test must be non-negative")

    if strategy == "constant":
        return [constant] * n_test

    if strategy not in ("most_frequent", "uniform", "stratified"):
        raise ValueError("Invalid strategy")

    if not y_train:
        if n_test == 0:
            return []
        raise ValueError("y_train must not be empty")

    counts = Counter(y_train)
    classes = sorted(counts.keys())

    if strategy == "most_frequent":
        max_count = max(counts.values())
        prediction = min(c for c in classes if counts[c] == max_count)
        return [prediction] * n_test

    if strategy == "uniform":
        k = len(classes)
        return [classes[i % k] for i in range(n_test)]

    if strategy == "stratified":
        n_train = len(y_train)

        allocations = {
            c: (n_test * counts[c]) // n_train
            for c in classes
        }

        remainders = {
            c: (n_test * counts[c]) % n_train
            for c in classes
        }

        remaining = n_test - sum(allocations.values())

        priority = sorted(
            classes,
            key=lambda c: (-remainders[c], c)
        )

        for c in priority[:remaining]:
            allocations[c] += 1

        predictions = []

        for c in classes:
            predictions.extend([c] * allocations[c])

        return predictions
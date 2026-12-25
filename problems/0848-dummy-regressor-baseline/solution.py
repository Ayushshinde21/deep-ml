import numpy as np


def dummy_regressor(y_train, n_test, strategy='mean', constant=None, quantile=None):
    """
    Baseline regressor that predicts a constant value derived from y_train.
    Returns a Python list of floats.
    """

    if n_test < 0:
        raise ValueError("n_test must be non-negative")

    if strategy == 'mean':
        prediction = np.mean(y_train)

    elif strategy == 'median':
        prediction = np.median(y_train)

    elif strategy == 'quantile':
        if quantile is None or not 0 <= quantile <= 1:
            raise ValueError("quantile must be between 0 and 1")
        prediction = np.quantile(y_train, quantile)

    elif strategy == 'constant':
        if constant is None:
            raise ValueError("constant must be provided")
        prediction = constant

    else:
        raise ValueError("Invalid strategy")

    prediction = float(prediction)

    return [prediction] * n_test
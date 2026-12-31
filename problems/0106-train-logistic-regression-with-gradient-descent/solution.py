import numpy as np

def train_logreg(X: np.ndarray, y: np.ndarray, learning_rate: float, iterations: int) -> tuple[list[float], ...]:
    """
    Gradient-descent training algorithm for logistic regression.
    """

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    N, D = X.shape

    X_bias = np.c_[np.ones(N), X]

    theta = np.zeros(D + 1)
    losses = []

    for _ in range(iterations):
        z = X_bias @ theta
        y_pred = 1 / (1 + np.exp(-z))

        y_pred_clipped = np.clip(y_pred, 1e-15, 1 - 1e-15)

        loss = -np.sum(
            y * np.log(y_pred_clipped)
            + (1 - y) * np.log(1 - y_pred_clipped)
        )

        losses.append(round(float(loss), 4))

        gradient = X_bias.T @ (y_pred - y)

        theta -= learning_rate * gradient

    coefficients = [round(float(value), 4) for value in theta]

    return coefficients, losses
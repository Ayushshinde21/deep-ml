import numpy as np

def recall(y_true, y_pred):
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))

    denominator = tp + fn

    if denominator == 0:
        return 0.0

    return float(tp / denominator)
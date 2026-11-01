import numpy as np

def impute_missing_data(data: np.ndarray, strategy: str = 'mean') -> np.ndarray:
    data = np.asarray(data, dtype=float).copy()

    if strategy not in ('mean', 'median', 'mode'):
        raise ValueError("Invalid imputation strategy")

    for j in range(data.shape[1]):
        valid = data[~np.isnan(data[:, j]), j]

        if len(valid) == 0:
            continue

        if strategy == 'mean':
            fill_value = np.mean(valid)

        elif strategy == 'median':
            fill_value = np.median(valid)

        else:
            values, counts = np.unique(valid, return_counts=True)
            fill_value = values[counts == np.max(counts)][0]

        data[np.isnan(data[:, j]), j] = fill_value

    return data
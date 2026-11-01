import numpy as np

def detect_outliers_iqr(data: list[float], k: float = 1.5) -> dict:
    data = np.asarray(data, dtype=float)

    q1 = np.percentile(data, 25)
    q3 = np.percentile(data, 75)

    iqr = q3 - q1

    lower_bound = q1 - k * iqr
    upper_bound = q3 + k * iqr

    outlier_mask = (data < lower_bound) | (data > upper_bound)

    cleaned_data = data[~outlier_mask].tolist()
    outlier_indices = np.where(outlier_mask)[0].tolist()

    return {
        'cleaned_data': [round(float(x), 4) for x in cleaned_data],
        'outlier_indices': outlier_indices,
        'lower_bound': round(float(lower_bound), 4),
        'upper_bound': round(float(upper_bound), 4)
    }
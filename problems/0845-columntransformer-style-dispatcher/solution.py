import numpy as np

def column_transformer(X, transformers):
    X = np.asarray(X, dtype=float)
    blocks = []

    for name, kind, columns in transformers:
        if kind == "drop":
            continue

        selected = X[:, columns]

        if kind == "standard":
            mean = np.mean(selected, axis=0)
            std = np.std(selected, axis=0)

            transformed = np.divide(
                selected - mean,
                std,
                out=np.zeros_like(selected),
                where=std != 0
            )

        elif kind == "minmax":
            minimum = np.min(selected, axis=0)
            maximum = np.max(selected, axis=0)
            diff = maximum - minimum

            transformed = np.divide(
                selected - minimum,
                diff,
                out=np.zeros_like(selected),
                where=diff != 0
            )

        elif kind == "passthrough":
            transformed = selected.copy()

        else:
            raise ValueError("Invalid transformer type")

        blocks.append(transformed)

    if not blocks:
        return []

    return np.hstack(blocks).tolist()
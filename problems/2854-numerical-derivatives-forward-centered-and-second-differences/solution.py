import math


def _validate(dx, method):
    if dx <= 0:
        raise ValueError("dx must be positive")

    if method not in ("forward", "centered"):
        raise ValueError("method must be 'forward' or 'centered'")


def first_derivative(f, x, dx, method="centered"):
    """Forward or centered difference estimate of f'(x)."""
    _validate(dx, method)

    if method == "forward":
        result = (f(x + dx) - f(x)) / dx
    else:
        result = (f(x + dx) - f(x - dx)) / (2 * dx)

    return float(result)


def second_derivative(f, x, dx, method="centered"):
    """Forward or centered estimate of f''(x)."""
    _validate(dx, method)

    if method == "forward":
        result = (
            f(x + 2 * dx) - 2 * f(x + dx) + f(x)
        ) / (dx ** 2)
    else:
        result = (
            f(x + dx) - 2 * f(x) + f(x - dx)
        ) / (dx ** 2)

    return float(result)


def observed_order(f, x, exact, dx, method="centered", derivative=1):
    """Estimate the convergence order using errors at dx and dx/2."""

    _validate(dx, method)

    if derivative == 1:
        estimate = first_derivative
    elif derivative == 2:
        estimate = second_derivative
    else:
        raise ValueError("derivative must be 1 or 2")

    e1 = abs(estimate(f, x, dx, method) - exact)
    e2 = abs(estimate(f, x, dx / 2, method) - exact)

    if e1 < 1e-9 or e2 < 1e-9:
        return None

    return round(math.log2(e1 / e2), 2)
import math


def path_derivative(grad_f, x, dx, y, dy, t):
    """[f_x * x'(t), f_y * y'(t), their sum] at (x(t), y(t))."""

    xt = x(t)
    yt = y(t)

    fx, fy = grad_f(xt, yt)

    term_x = fx * dx(t)
    term_y = fy * dy(t)
    total = term_x + term_y

    return [
        float(round(term_x, 4)),
        float(round(term_y, 4)),
        float(round(total, 4))
    ]


def numeric_path_derivative(f, x, y, t, h=1e-5):
    """Centered finite-difference estimate of the path derivative."""

    if h <= 0:
        raise ValueError("h must be positive")

    g_plus = f(x(t + h), y(t + h))
    g_minus = f(x(t - h), y(t - h))

    result = (g_plus - g_minus) / (2 * h)

    return float(round(result, 4))


def chain_rule_check(f, grad_f, x, dx, y, dy, ts, h=1e-5, tol=1e-3):
    """Compare chain-rule derivatives with numerical estimates."""

    times = list(ts)

    if not times:
        raise ValueError("ts must not be empty")

    gaps = []

    for t in times:
        analytical = path_derivative(grad_f, x, dx, y, dy, t)[2]
        numerical = numeric_path_derivative(f, x, y, t, h)

        gaps.append(abs(analytical - numerical))

    max_gap = float(round(max(gaps), 4))
    passed = max_gap <= tol

    return max_gap, passed
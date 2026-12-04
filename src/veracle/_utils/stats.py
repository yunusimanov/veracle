"""Small numerical routines: normal, binomial and chi-square distributions."""

from __future__ import annotations

import math
from collections.abc import Callable
from statistics import NormalDist

__all__ = [
    "binomial_cdf",
    "chi2_sf",
    "clopper_pearson",
    "normal_cdf",
    "normal_quantile",
    "wilson",
]

_STANDARD_NORMAL = NormalDist()


def normal_quantile(p: float) -> float:
    """Quantile function of the standard normal distribution."""
    return _STANDARD_NORMAL.inv_cdf(p)


def normal_cdf(x: float) -> float:
    """Distribution function of the standard normal distribution."""
    return _STANDARD_NORMAL.cdf(x)


def binomial_cdf(k: int, n: int, p: float) -> float:
    """``P(X <= k)`` for ``X ~ Binomial(n, p)``, summed in log space."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    log_p, log_q = math.log(p), math.log1p(-p)
    log_terms = [
        math.lgamma(n + 1)
        - math.lgamma(i + 1)
        - math.lgamma(n - i + 1)
        + i * log_p
        + (n - i) * log_q
        for i in range(k + 1)
    ]
    top = max(log_terms)
    return min(1.0, math.exp(top) * sum(math.exp(t - top) for t in log_terms))


def _bisect(func: Callable[[float], float], target: float, increasing: bool) -> float:
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        value = func(mid)
        if (value < target) == increasing:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def clopper_pearson(x: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact (Clopper-Pearson) confidence interval for a binomial proportion.

    Examples
    --------
    >>> lo, hi = clopper_pearson(0, 20)
    >>> lo, round(hi, 4)
    (0.0, 0.1684)
    """
    if n <= 0 or not 0 <= x <= n:
        raise ValueError("Need 0 <= x <= n and n > 0.")
    half = alpha / 2.0
    lower = 0.0 if x == 0 else _bisect(lambda p: 1.0 - binomial_cdf(x - 1, n, p), half, True)
    upper = 1.0 if x == n else _bisect(lambda p: binomial_cdf(x, n, p), half, False)
    return lower, upper


def wilson(x: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Examples
    --------
    >>> [round(v, 3) for v in wilson(8, 10)]
    [0.49, 0.943]
    """
    if n <= 0 or not 0 <= x <= n:
        raise ValueError("Need 0 <= x <= n and n > 0.")
    z = normal_quantile(1.0 - alpha / 2.0)
    p = x / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    lower = 0.0 if x == 0 else max(0.0, centre - half)
    upper = 1.0 if x == n else min(1.0, centre + half)
    return lower, upper


def _upper_gamma_regularized(a: float, x: float) -> float:
    """Regularised upper incomplete gamma function ``Q(a, x)``."""
    if x <= 0:
        return 1.0
    log_prefix = -x + a * math.log(x) - math.lgamma(a)
    if x < a + 1.0:
        term = 1.0 / a
        total = term
        ap = a
        for _ in range(1000):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        return max(0.0, 1.0 - total * math.exp(log_prefix))
    b = x + 1.0 - a
    c = 1.0 / 1e-300
    d = 1.0 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return min(1.0, math.exp(log_prefix) * h)


def chi2_sf(x: float, df: int) -> float:
    """Survival function of the chi-square distribution.

    Examples
    --------
    >>> round(chi2_sf(3.841458820694124, 1), 4)
    0.05
    """
    if df <= 0:
        raise ValueError("df must be positive.")
    return _upper_gamma_regularized(df / 2.0, x / 2.0)

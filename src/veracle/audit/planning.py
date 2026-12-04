"""How many human labels the audit needs."""

from __future__ import annotations

import math
from typing import Literal

from veracle._utils.stats import normal_quantile
from veracle._utils.validation import check_alpha, check_rate
from veracle.exceptions import ValidationError

__all__ = ["audit_size", "corrected_std_error", "naive_bias"]

Design = Literal["random", "balanced"]


def naive_bias(true_rate: float, sensitivity: float, specificity: float) -> float:
    """Bias of the uncorrected judge rate: ``q - theta``.

    Examples
    --------
    >>> round(naive_bias(0.7, 0.95, 0.80), 3)
    0.025
    """
    theta = check_rate(true_rate, "true_rate")
    se = check_rate(sensitivity, "sensitivity")
    sp = check_rate(specificity, "specificity")
    return theta * (se - 1.0) + (1.0 - theta) * (1.0 - sp)


def corrected_std_error(
    true_rate: float,
    sensitivity: float,
    specificity: float,
    n_items: float,
    n_audit: float,
    design: Design = "random",
) -> float:
    """Return the expected standard error of the Rogan-Gladen corrected rate.

    Parameters
    ----------
    true_rate, sensitivity, specificity:
        Planning values.
    n_items:
        Number of judged items; ``math.inf`` for a very large set.
    n_audit:
        Total number of human-labelled audit items.
    design:
        ``"random"``: audit items are drawn at random, so the share of truly
        passing items equals ``true_rate``. ``"balanced"``: half of the
        audit are truly passing and half truly failing items, which is
        possible when the audit comes from a curated set with known answers.
        A random audit is usually at least as efficient, because the
        corrected rate depends on the sensitivity with weight
        ``true_rate**2`` and on the specificity with weight
        ``(1 - true_rate)**2``.

    Examples
    --------
    >>> round(corrected_std_error(0.7, 0.9, 0.8, 2000, 200), 4)
    0.0368
    """
    theta = check_rate(true_rate, "true_rate")
    se = check_rate(sensitivity, "sensitivity")
    sp = check_rate(specificity, "specificity")
    youden = se + sp - 1.0
    if youden <= 0:
        raise ValidationError("sensitivity + specificity must exceed 1.")
    if n_audit < 2 or n_items < 1:
        raise ValidationError("Need n_audit >= 2 and n_items >= 1.")
    share = theta if design == "random" else 0.5
    if design not in ("random", "balanced"):
        raise ValidationError("design must be 'random' or 'balanced'.")
    m1 = max(n_audit * share, 1e-9)
    m0 = max(n_audit * (1.0 - share), 1e-9)
    q = theta * se + (1 - theta) * (1 - sp)
    var_q = 0.0 if math.isinf(n_items) else q * (1 - q) / n_items
    var = (
        var_q + theta**2 * se * (1 - se) / m1 + (1 - theta) ** 2 * sp * (1 - sp) / m0
    ) / youden**2
    return math.sqrt(var)


def audit_size(
    target_half_width: float,
    true_rate: float,
    sensitivity: float,
    specificity: float,
    n_items: float = math.inf,
    alpha: float = 0.05,
    design: Design = "random",
) -> int:
    """Smallest audit that reaches a target margin of error for the corrected rate.

    Examples
    --------
    >>> audit_size(0.03, 0.7, 0.9, 0.8, n_items=5000)
    1542
    >>> audit_size(0.05, 0.7, 0.9, 0.8, n_items=5000)
    403
    """
    if not target_half_width > 0:
        raise ValidationError("target_half_width must be positive.")
    z = normal_quantile(1.0 - check_alpha(alpha) / 2.0)

    def ok(m: int) -> bool:
        return z * corrected_std_error(true_rate, sensitivity, specificity, n_items, m, design) <= (
            target_half_width
        )

    if not math.isinf(n_items):
        floor = corrected_std_error(true_rate, sensitivity, specificity, n_items, 1e12, design)
        if z * floor > target_half_width:
            raise ValidationError(
                "Even a perfect audit cannot reach this precision with so few judged items."
            )
    lo, hi = 2, 4
    while not ok(hi):
        lo, hi = hi, hi * 2
        if hi > 10**9:
            raise ValidationError("The target cannot be reached with a realistic audit.")
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if ok(mid):
            hi = mid
        else:
            lo = mid
    return hi

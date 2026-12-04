"""Result object shared by all corrected estimates."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from veracle._utils.stats import normal_cdf, normal_quantile
from veracle._utils.validation import check_alpha

__all__ = ["CorrectedRate"]


@dataclass(frozen=True)
class CorrectedRate:
    """A judge-based rate corrected for the judge's measurement error.

    Attributes
    ----------
    estimate:
        Corrected estimate of the true rate (or of a difference of rates).
    naive:
        The uncorrected judge-based rate, for comparison.
    std_error:
        Standard error of the corrected estimate.
    ci_lower, ci_upper:
        Two-sided confidence interval at level ``1 - alpha``.
    alpha:
        Error level of the interval.
    method:
        ``"rogan-gladen (delta)"``, ``"rogan-gladen (bootstrap)"``,
        ``"ppi"``, ``"ppi (bootstrap)"`` or a difference method.
    n_items:
        Number of judged items (per model for a difference).
    n_audit:
        Number of human-labelled audit items.
    lower_limit, upper_limit:
        Range of the estimand, used to clip intervals: ``(0, 1)`` for a rate
        and ``(-1, 1)`` for a difference.
    draws:
        Bootstrap draws of the estimate, if the bootstrap was used.
    """

    estimate: float
    naive: float
    std_error: float
    ci_lower: float
    ci_upper: float
    alpha: float
    method: str
    n_items: int
    n_audit: int
    lower_limit: float = 0.0
    upper_limit: float = 1.0
    draws: npt.NDArray[np.float64] | None = field(default=None, repr=False, compare=False)

    @property
    def ci(self) -> tuple[float, float]:
        """The confidence interval as a tuple."""
        return (self.ci_lower, self.ci_upper)

    @property
    def bias(self) -> float:
        """Naive minus corrected estimate: how much the judge distorts the rate."""
        return self.naive - self.estimate

    @property
    def uses_bootstrap(self) -> bool:
        """Whether bounds and p-values come from bootstrap draws."""
        return self.draws is not None and self.draws.size > 0

    def _clip(self, value: float) -> float:
        return min(max(value, self.lower_limit), self.upper_limit)

    def lower_bound(self, alpha: float = 0.05) -> float:
        """One-sided lower confidence bound at level ``1 - alpha``."""
        level = check_alpha(alpha)
        if self.uses_bootstrap:
            assert self.draws is not None
            return self._clip(float(np.quantile(self.draws, level)))
        return self._clip(self.estimate - normal_quantile(1 - level) * self.std_error)

    def upper_bound(self, alpha: float = 0.05) -> float:
        """One-sided upper confidence bound at level ``1 - alpha``."""
        level = check_alpha(alpha)
        if self.uses_bootstrap:
            assert self.draws is not None
            return self._clip(float(np.quantile(self.draws, 1 - level)))
        return self._clip(self.estimate + normal_quantile(1 - level) * self.std_error)

    def pvalue_above(self, threshold: float) -> float:
        """P-value for the claim that the true value exceeds ``threshold``.

        The null hypothesis is ``value <= threshold``. With bootstrap draws the
        p-value is ``(1 + #{draws <= threshold}) / (B + 1)``.
        """
        if self.uses_bootstrap:
            assert self.draws is not None
            return float((1 + np.sum(self.draws <= threshold)) / (self.draws.size + 1))
        if self.std_error == 0:
            return 0.0 if self.estimate > threshold else 1.0
        return 1.0 - normal_cdf((self.estimate - threshold) / self.std_error)

    def pvalue_below(self, threshold: float) -> float:
        """P-value for the claim that the true value is below ``threshold``."""
        if self.uses_bootstrap:
            assert self.draws is not None
            return float((1 + np.sum(self.draws >= threshold)) / (self.draws.size + 1))
        if self.std_error == 0:
            return 0.0 if self.estimate < threshold else 1.0
        return normal_cdf((self.estimate - threshold) / self.std_error)

    def to_dict(self) -> dict[str, Any]:
        """Return the result as a dictionary (without bootstrap draws)."""
        return {
            "estimate": self.estimate,
            "naive": self.naive,
            "bias": self.bias,
            "std_error": self.std_error,
            "ci_lower": self.ci_lower,
            "ci_upper": self.ci_upper,
            "alpha": self.alpha,
            "method": self.method,
            "n_items": self.n_items,
            "n_audit": self.n_audit,
        }

    def summary(self) -> str:
        """One line summary."""
        level = round(100 * (1 - self.alpha))
        return (
            f"corrected {self.estimate:.4f} ({level}% CI {self.ci_lower:.4f} to "
            f"{self.ci_upper:.4f}); naive judge rate {self.naive:.4f}; {self.method}"
        )


def _finish(
    estimate: float,
    naive: float,
    std_error: float,
    alpha: float,
    method: str,
    n_items: int,
    n_audit: int,
    draws: npt.NDArray[np.float64] | None = None,
    limits: tuple[float, float] = (0.0, 1.0),
) -> CorrectedRate:
    lo_lim, hi_lim = limits
    if draws is not None and draws.size:
        lower = float(np.quantile(draws, alpha / 2))
        upper = float(np.quantile(draws, 1 - alpha / 2))
    else:
        z = normal_quantile(1 - alpha / 2)
        lower, upper = estimate - z * std_error, estimate + z * std_error
    return CorrectedRate(
        estimate=estimate,
        naive=naive,
        std_error=std_error if math.isfinite(std_error) else math.nan,
        ci_lower=min(max(lower, lo_lim), hi_lim),
        ci_upper=min(max(upper, lo_lim), hi_lim),
        alpha=alpha,
        method=method,
        n_items=n_items,
        n_audit=n_audit,
        lower_limit=lo_lim,
        upper_limit=hi_lim,
        draws=draws,
    )

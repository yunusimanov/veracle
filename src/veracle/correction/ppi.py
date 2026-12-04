r"""Correction when the audit is a random subsample of the evaluated items.

If the human-labelled items are a uniform random subsample of the items the
judge scored, the true pass rate can be estimated without modelling the
judge's error rates at all:

.. math::

    \hat\theta = \lambda \bar J_N + \overline{(Y - \lambda J)}_n ,

the judge's rate on all :math:`N` items plus the average human-minus-judge
correction on the :math:`n` audited items. This is prediction-powered
inference (equivalently, the survey regression estimator). With the optimal
:math:`\lambda = \operatorname{Cov}(Y, J) / \operatorname{Var}(J)` the
variance is

.. math::

    \frac{\sigma_Y^2 (1 - \rho^2)}{n} + \frac{\rho^2 \sigma_Y^2}{N},

where :math:`\rho` is the correlation between judge and human verdicts. It
does not require the judge to be better than chance and is usually more
precise than the Rogan-Gladen correction in this design.

References
----------
Angelopoulos, A. N., Bates, S., Fannjiang, C., Jordan, M. I. and Zrnic, T.
(2023). Prediction-powered inference. *Science*, 382(6671), 669-674.

Cochran, W. G. (1977). *Sampling Techniques*, 3rd edition, chapter 7. Wiley.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import numpy.typing as npt

from veracle._utils.validation import as_binary, check_alpha, encode_clusters
from veracle.correction._resample import cluster_resample
from veracle.correction.result import CorrectedRate, _finish
from veracle.exceptions import ValidationError

__all__ = ["ppi_rate"]


def _estimate(
    j: npt.NDArray[np.float64], y: npt.NDArray[np.float64], mask: npt.NDArray[np.bool_]
) -> tuple[float, float, float]:
    """Return estimate, lambda and analytic variance for one data set."""
    n_total = j.shape[0]
    ya, ja = y[mask], j[mask]
    n = ya.shape[0]
    var_j = float(np.var(ja, ddof=1))
    var_y = float(np.var(ya, ddof=1))
    cov = float(np.cov(ya, ja, ddof=1)[0, 1])
    lam = cov / var_j if var_j > 0 else 0.0
    estimate = lam * float(j.mean()) + float(np.mean(ya - lam * ja))
    variance = var_y / n - (lam * lam * var_j) * (1.0 / n - 1.0 / n_total)
    return estimate, lam, max(variance, 0.0)


def ppi_rate(
    judge: npt.ArrayLike,
    human: npt.ArrayLike,
    *,
    alpha: float = 0.05,
    method: Literal["analytic", "bootstrap"] = "analytic",
    clusters: npt.ArrayLike | None = None,
    n_boot: int = 2000,
    seed: int | np.random.Generator | None = None,
) -> CorrectedRate:
    """Prediction-powered estimate of the true pass rate.

    Parameters
    ----------
    judge:
        Judge verdicts for all ``N`` evaluated items.
    human:
        Human labels for the same items, with ``NaN`` for items that were not
        audited. The audited items must be a uniform random subsample.
    alpha:
        Error level of the two-sided interval.
    method:
        ``"analytic"`` (normal approximation) or ``"bootstrap"``.
    clusters:
        Cluster labels of the ``N`` items. Clusters require the bootstrap,
        which then resamples whole clusters.
    n_boot, seed:
        Bootstrap settings.

    Returns
    -------
    CorrectedRate

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> y = rng.binomial(1, 0.6, 5000)
    >>> j = np.where(rng.uniform(size=5000) < 0.85, y, 1 - y)
    >>> audited = rng.uniform(size=5000) < 0.05
    >>> result = ppi_rate(j, np.where(audited, y, np.nan))
    >>> bool(result.ci_lower < 0.6 < result.ci_upper)
    True
    """
    level = check_alpha(alpha)
    j = as_binary(judge, "judge").astype(np.float64)
    h = np.atleast_1d(np.asarray(human, dtype=np.float64))
    if h.shape != j.shape:
        raise ValidationError("human must have one entry (or NaN) per judged item.")
    mask = ~np.isnan(h)
    if mask.sum() < 3:
        raise ValidationError("At least three audited items are needed.")
    if not np.all(np.isin(h[mask], (0.0, 1.0))):
        raise ValidationError("Human labels must be 0, 1 or NaN.")
    y = np.where(mask, h, 0.0)
    cl = encode_clusters(clusters, j.shape[0], "clusters")
    estimate, _, variance = _estimate(j, y, mask)
    clipped = min(max(estimate, 0.0), 1.0)
    naive = float(j.mean())
    n_total, n_audit = int(j.shape[0]), int(mask.sum())
    if method == "analytic":
        if cl is not None:
            raise ValidationError("With clusters use method='bootstrap'.")
        return _finish(clipped, naive, math.sqrt(variance), level, "ppi", n_total, n_audit)
    if method != "bootstrap":
        raise ValidationError("method must be 'analytic' or 'bootstrap'.")
    if n_boot < 200:
        raise ValidationError("n_boot must be at least 200.")
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for b in range(n_boot):
        idx = cluster_resample(rng, n_total, cl)
        mb = mask[idx]
        if mb.sum() < 3:
            draws[b] = np.nan
            continue
        draws[b] = min(max(_estimate(j[idx], y[idx], mb)[0], 0.0), 1.0)
    draws = draws[np.isfinite(draws)]
    return _finish(
        clipped,
        naive,
        float(np.std(draws, ddof=1)),
        level,
        "ppi (bootstrap)",
        n_total,
        n_audit,
        draws=draws,
    )

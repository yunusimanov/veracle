r"""Correcting a judge-based rate for the judge's misclassification.

If the judge passes a truly passing item with probability :math:`s_e`
(sensitivity) and fails a truly failing item with probability :math:`s_p`
(specificity), the share of items the judge passes is

.. math::

    q = \theta s_e + (1 - \theta)(1 - s_p),

where :math:`\theta` is the true pass rate. Solving for :math:`\theta`
gives the Rogan-Gladen estimator

.. math::

    \hat\theta = \frac{\hat q + \hat s_p - 1}{\hat s_e + \hat s_p - 1},

truncated to [0, 1]. Its uncertainty has three sources: the finite number
of judged items, and the finite audit used to estimate :math:`s_e` and
:math:`s_p`. Ignoring the last two, as is common, gives intervals that are
far too narrow.

The correction assumes that the judge's error rates are the same on the
audited items and on the evaluated items (transportability), which holds
when the audit is drawn from the same population of answers.

References
----------
Rogan, W. J. and Gladen, B. (1978). Estimating prevalence from the results
of a screening test. *American Journal of Epidemiology*, 107(1), 71-76.

Lang, Z. and Reiczigel, J. (2014). Confidence limits for prevalence of
disease adjusted for estimated sensitivity and specificity. *Preventive
Veterinary Medicine*, 113(1), 13-22.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import numpy.typing as npt

from veracle._utils.validation import as_binary, check_alpha, encode_clusters
from veracle.audit.calibration import JudgeAudit, _check_informative
from veracle.correction._resample import cluster_resample, mean_variance
from veracle.correction.result import CorrectedRate, _finish
from veracle.exceptions import ValidationError

__all__ = ["compare_rates", "correct_rate", "rogan_gladen"]

Method = Literal["delta", "bootstrap"]


def rogan_gladen(observed: float, sensitivity: float, specificity: float) -> float:
    """Rogan-Gladen corrected rate, truncated to [0, 1].

    Examples
    --------
    >>> round(rogan_gladen(0.70, 0.95, 0.80), 4)
    0.6667
    """
    youden = sensitivity + specificity - 1.0
    if youden <= 0:
        raise ValidationError("sensitivity + specificity must exceed 1.")
    return min(max((observed + specificity - 1.0) / youden, 0.0), 1.0)


def _judge_rate(
    judge: npt.ArrayLike | None, n_items: int | None, n_pass: int | None
) -> tuple[npt.NDArray[np.int8] | None, float, int]:
    if judge is not None:
        j = as_binary(judge, "judge")
        return j, float(j.mean()), int(j.shape[0])
    if n_items is None or n_pass is None:
        raise ValidationError("Give either judge verdicts or both n_items and n_pass.")
    if n_items < 1 or not 0 <= n_pass <= n_items:
        raise ValidationError("Need n_items >= 1 and 0 <= n_pass <= n_items.")
    return None, n_pass / n_items, int(n_items)


def _audit_draw(audit: JudgeAudit, rng: np.random.Generator) -> tuple[float, float]:
    """One bootstrap draw of sensitivity and specificity."""
    if audit.clusters is not None and audit.human is not None and audit.judge is not None:
        while True:
            idx = cluster_resample(rng, audit.n, audit.clusters)
            y, j = audit.human[idx], audit.judge[idx]
            n_pos, n_neg = int(y.sum()), int((1 - y).sum())
            if n_pos and n_neg:
                return (
                    float(np.sum((y == 1) & (j == 1)) / n_pos),
                    float(np.sum((y == 0) & (j == 0)) / n_neg),
                )

    def prob(x: int, m: int) -> float:
        return (x + 1.0) / (m + 2.0) if x in (0, m) else x / m

    se = rng.binomial(audit.n_positive, prob(audit.true_positive, audit.n_positive))
    sp = rng.binomial(audit.n_negative, prob(audit.true_negative, audit.n_negative))
    return se / audit.n_positive, sp / audit.n_negative


def _rate_draw(
    judge: npt.NDArray[np.int8] | None,
    q: float,
    n: int,
    clusters: npt.NDArray[np.intp] | None,
    rng: np.random.Generator,
) -> float:
    if clusters is not None and judge is not None:
        return float(judge[cluster_resample(rng, n, clusters)].mean())
    return float(rng.binomial(n, q) / n)


def correct_rate(
    audit: JudgeAudit,
    judge: npt.ArrayLike | None = None,
    *,
    n_items: int | None = None,
    n_pass: int | None = None,
    alpha: float = 0.05,
    method: Method = "delta",
    clusters: npt.ArrayLike | None = None,
    n_boot: int = 2000,
    seed: int | np.random.Generator | None = None,
) -> CorrectedRate:
    r"""Correct a judge-based pass rate for the judge's errors.

    Parameters
    ----------
    audit:
        Human audit of the judge, see :class:`~veracle.audit.JudgeAudit`.
    judge:
        Judge verdicts (0 or 1) on the evaluated items. Alternatively give
        ``n_items`` and ``n_pass``.
    n_items, n_pass:
        Number of evaluated items and number judged as passing.
    alpha:
        Error level of the two-sided confidence interval.
    method:
        ``"delta"`` uses the delta method, which propagates the uncertainty
        of the judged rate, the sensitivity and the specificity:

        .. math::

            \operatorname{Var}(\hat\theta) \approx
            \frac{\operatorname{Var}(\hat q) + \theta^2 \operatorname{Var}(\hat s_e)
            + (1 - \theta)^2 \operatorname{Var}(\hat s_p)}{(s_e + s_p - 1)^2}.

        ``"bootstrap"`` resamples the evaluated items and the audit
        independently and uses percentile intervals. It is preferable for
        small audits and for rates near 0 or 1.
    clusters:
        Cluster labels of the evaluated items, for example the prompt that
        several answers share. Cluster labels of the audit are given when
        building the audit.
    n_boot:
        Number of bootstrap draws.
    seed:
        Seed for the bootstrap.

    Returns
    -------
    CorrectedRate

    Raises
    ------
    NonInformativeJudgeError
        If the judge is no better than chance on the audit.

    Examples
    --------
    >>> audit = JudgeAudit.from_counts(true_positive=95, false_negative=5,
    ...                                true_negative=80, false_positive=20)
    >>> result = correct_rate(audit, n_items=2000, n_pass=1400)
    >>> round(result.naive, 3), round(result.estimate, 3)
    (0.7, 0.667)
    """
    level = check_alpha(alpha)
    _check_informative(audit)
    j, q, n = _judge_rate(judge, n_items, n_pass)
    cl = encode_clusters(clusters, n, "clusters") if j is not None else None
    if clusters is not None and j is None:
        raise ValidationError("clusters need item level judge verdicts.")
    se, sp = audit.sensitivity, audit.specificity
    youden = se + sp - 1.0
    raw = (q + sp - 1.0) / youden
    estimate = min(max(raw, 0.0), 1.0)
    var_q = mean_variance(j.astype(np.float64), cl) if j is not None else q * (1 - q) / n
    theta = min(max(raw, 0.0), 1.0)
    variance = (
        var_q
        + theta**2 * audit.sensitivity_variance()
        + (1 - theta) ** 2 * audit.specificity_variance()
    ) / youden**2
    std_error = math.sqrt(variance)
    if method == "delta":
        return _finish(estimate, q, std_error, level, "rogan-gladen (delta)", n, audit.n)
    if method != "bootstrap":
        raise ValidationError("method must be 'delta' or 'bootstrap'.")
    if n_boot < 200:
        raise ValidationError("n_boot must be at least 200.")
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for b in range(n_boot):
        se_b, sp_b = _audit_draw(audit, rng)
        q_b = _rate_draw(j, q, n, cl, rng)
        y_b = se_b + sp_b - 1.0
        draws[b] = min(max((q_b + sp_b - 1.0) / y_b, 0.0), 1.0) if y_b > 0 else np.nan
    draws = draws[np.isfinite(draws)]
    if draws.size < 0.9 * n_boot:
        raise ValidationError(
            "The judge is close to chance level in many bootstrap draws; enlarge the audit."
        )
    return _finish(
        estimate,
        q,
        float(np.std(draws, ddof=1)),
        level,
        "rogan-gladen (bootstrap)",
        n,
        audit.n,
        draws=draws,
    )


def compare_rates(
    audit: JudgeAudit,
    judge_a: npt.ArrayLike,
    judge_b: npt.ArrayLike,
    *,
    paired: bool = False,
    alpha: float = 0.05,
    method: Method = "delta",
    clusters: npt.ArrayLike | None = None,
    n_boot: int = 2000,
    seed: int | np.random.Generator | None = None,
) -> CorrectedRate:
    r"""Corrected difference of true pass rates between two models.

    Both models are scored by the same judge, audited once. Under
    non-differential error (the judge errs equally often for both models)
    the corrected difference is

    .. math::

        \hat\theta_A - \hat\theta_B = \frac{\hat q_A - \hat q_B}{\hat s_e + \hat s_p - 1},

    so judge errors shrink observed differences towards zero, and only
    Youden's index matters. Use :func:`~veracle.audit.judge_consistency` to
    check the non-differential assumption.

    Parameters
    ----------
    audit:
        Audit of the judge.
    judge_a, judge_b:
        Judge verdicts for the two models.
    paired:
        Whether both models answered the same items in the same order. Pairing
        removes the item difficulty from the variance.
    alpha, method, n_boot, seed:
        As in :func:`correct_rate`.
    clusters:
        Cluster labels shared by both models when ``paired`` is true.

    Returns
    -------
    CorrectedRate
        The estimate is ``theta_A - theta_B``, in [-1, 1].

    Examples
    --------
    >>> import numpy as np
    >>> audit = JudgeAudit.from_counts(90, 10, 85, 15)
    >>> a = np.r_[np.ones(780), np.zeros(220)]
    >>> b = np.r_[np.ones(700), np.zeros(300)]
    >>> diff = compare_rates(audit, a, b)
    >>> round(diff.naive, 3), round(diff.estimate, 3)
    (0.08, 0.107)
    """
    level = check_alpha(alpha)
    _check_informative(audit)
    a = as_binary(judge_a, "judge_a").astype(np.float64)
    b = as_binary(judge_b, "judge_b").astype(np.float64)
    if paired and a.shape != b.shape:
        raise ValidationError("Paired verdicts must have the same length.")
    if clusters is not None and not paired:
        raise ValidationError("clusters are supported for paired comparisons only.")
    cl = encode_clusters(clusters, a.shape[0], "clusters") if paired else None
    youden = audit.youden
    dq = float(a.mean() - b.mean())
    estimate = min(max(dq / youden, -1.0), 1.0)
    var_dq = mean_variance(a - b, cl) if paired else mean_variance(a) + mean_variance(b)
    variance = (
        var_dq + estimate**2 * (audit.sensitivity_variance() + audit.specificity_variance())
    ) / youden**2
    std_error = math.sqrt(variance)
    n = int(max(a.shape[0], b.shape[0]))
    if method == "delta":
        return _finish(
            estimate, dq, std_error, level, "difference (delta)", n, audit.n, limits=(-1.0, 1.0)
        )
    if method != "bootstrap":
        raise ValidationError("method must be 'delta' or 'bootstrap'.")
    if n_boot < 200:
        raise ValidationError("n_boot must be at least 200.")
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        se_b, sp_b = _audit_draw(audit, rng)
        if paired:
            idx = cluster_resample(rng, a.shape[0], cl)
            dq_b = float(a[idx].mean() - b[idx].mean())
        else:
            dq_b = float(
                a[rng.integers(0, a.shape[0], a.shape[0])].mean()
                - b[rng.integers(0, b.shape[0], b.shape[0])].mean()
            )
        y_b = se_b + sp_b - 1.0
        draws[i] = min(max(dq_b / y_b, -1.0), 1.0) if y_b > 0 else np.nan
    draws = draws[np.isfinite(draws)]
    if draws.size < 0.9 * n_boot:
        raise ValidationError(
            "The judge is close to chance level in many bootstrap draws; enlarge the audit."
        )
    return _finish(
        estimate,
        dq,
        float(np.std(draws, ddof=1)),
        level,
        "difference (bootstrap)",
        n,
        audit.n,
        draws=draws,
        limits=(-1.0, 1.0),
    )

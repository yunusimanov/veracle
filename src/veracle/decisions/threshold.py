r"""Yes or no decisions with error control.

Evaluation reports often end in a binary claim: the model passes the
release bar, the new version is better than the old one, the safety rate is
above 99 %. veracle turns such claims into hypothesis tests on the
corrected rate, so that the probability of a wrong claim is controlled.

For a threshold :math:`\tau` there are three possible verdicts:

* ``"pass"``: the evidence shows the true rate is above :math:`\tau`
  (the null hypothesis :math:`\theta \le \tau` is rejected),
* ``"fail"``: the evidence shows it is below :math:`\tau`,
* ``"inconclusive"``: neither can be shown at the chosen error level.

The probability of declaring ``"pass"`` when the true rate is at most
:math:`\tau` is at most ``alpha``, and likewise for ``"fail"``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np

from veracle._utils.validation import check_alpha
from veracle.correction.result import CorrectedRate
from veracle.exceptions import ValidationError

__all__ = ["Decision", "adjust_pvalues", "decide_many", "threshold_decision"]

Verdict = Literal["pass", "fail", "inconclusive"]
Adjustment = Literal["holm", "bonferroni", "bh", "none"]


@dataclass(frozen=True)
class Decision:
    r"""A decision about whether a rate is above a threshold.

    Attributes
    ----------
    name:
        Label of the claim, for example the model name.
    verdict:
        ``"pass"``, ``"fail"`` or ``"inconclusive"``.
    threshold:
        The threshold :math:`\tau`.
    estimate:
        Corrected estimate.
    lower_bound, upper_bound:
        One-sided confidence bounds at level ``1 - alpha``.
    pvalue_pass, pvalue_fail:
        P-values (after any multiplicity adjustment) for the claims
        ``rate > threshold`` and ``rate < threshold``.
    alpha:
        Error level of each claim.
    naive_verdict:
        The verdict one would reach by comparing the uncorrected judge rate
        with the threshold, ignoring all uncertainty.
    """

    name: str
    verdict: Verdict
    threshold: float
    estimate: float
    lower_bound: float
    upper_bound: float
    pvalue_pass: float
    pvalue_fail: float
    alpha: float
    naive_verdict: Literal["pass", "fail"]

    @property
    def flipped(self) -> bool:
        """Whether the naive verdict is contradicted by the corrected analysis."""
        return self.verdict != "inconclusive" and self.verdict != self.naive_verdict

    def to_dict(self) -> dict[str, Any]:
        """Return the decision as a dictionary."""
        out = asdict(self)
        out["flipped"] = self.flipped
        return out

    def __str__(self) -> str:
        return (
            f"{self.name}: {self.verdict.upper()} (estimate {self.estimate:.4f}, "
            f"bounds {self.lower_bound:.4f} to {self.upper_bound:.4f}, threshold "
            f"{self.threshold:g}; naive judge verdict: {self.naive_verdict})"
        )


def _verdict(p_pass: float, p_fail: float, alpha: float) -> Verdict:
    if p_pass <= alpha:
        return "pass"
    if p_fail <= alpha:
        return "fail"
    return "inconclusive"


def threshold_decision(
    result: CorrectedRate,
    threshold: float,
    alpha: float = 0.05,
    name: str = "claim",
) -> Decision:
    """Decide whether a corrected rate is above or below a threshold.

    Examples
    --------
    >>> from veracle.audit import JudgeAudit
    >>> from veracle.correction import correct_rate
    >>> audit = JudgeAudit.from_counts(190, 10, 160, 40)
    >>> result = correct_rate(audit, n_items=3000, n_pass=2460)
    >>> d = threshold_decision(result, threshold=0.8, name="model")
    >>> d.naive_verdict, d.verdict
    ('pass', 'inconclusive')
    """
    level = check_alpha(alpha)
    p_pass = result.pvalue_above(threshold)
    p_fail = result.pvalue_below(threshold)
    return Decision(
        name=name,
        verdict=_verdict(p_pass, p_fail, level),
        threshold=float(threshold),
        estimate=result.estimate,
        lower_bound=result.lower_bound(level),
        upper_bound=result.upper_bound(level),
        pvalue_pass=p_pass,
        pvalue_fail=p_fail,
        alpha=level,
        naive_verdict="pass" if result.naive > threshold else "fail",
    )


def adjust_pvalues(pvalues: list[float], method: Adjustment = "holm") -> list[float]:
    """Adjust p-values for multiple claims.

    ``"holm"`` and ``"bonferroni"`` control the family-wise error rate,
    ``"bh"`` (Benjamini-Hochberg) the false discovery rate under
    independence or positive dependence.

    Examples
    --------
    >>> [round(p, 3) for p in adjust_pvalues([0.01, 0.04, 0.03], "holm")]
    [0.03, 0.06, 0.06]
    """
    p = np.asarray(pvalues, dtype=np.float64)
    m = p.size
    if m == 0:
        return []
    if np.any((p < 0) | (p > 1)):
        raise ValidationError("p-values must lie in [0, 1].")
    if method == "none":
        return [float(v) for v in p]
    if method == "bonferroni":
        return [float(v) for v in np.minimum(p * m, 1.0)]
    order = np.argsort(p, kind="stable")
    ranked = p[order]
    if method == "holm":
        adj = np.maximum.accumulate(np.minimum((m - np.arange(m)) * ranked, 1.0))
    elif method == "bh":
        adj = np.minimum.accumulate((ranked * m / np.arange(1, m + 1))[::-1])[::-1]
        adj = np.minimum(adj, 1.0)
    else:
        raise ValidationError("method must be 'holm', 'bonferroni', 'bh' or 'none'.")
    out = np.empty(m)
    out[order] = adj
    return [float(v) for v in out]


def decide_many(
    results: Mapping[str, CorrectedRate],
    threshold: float | Mapping[str, float],
    alpha: float = 0.05,
    method: Adjustment = "holm",
) -> dict[str, Decision]:
    """Make several threshold decisions with multiplicity control.

    Typical uses are several models against one release bar, or one model
    against several benchmarks. The ``pass`` and ``fail`` p-values are each
    adjusted across all claims.

    Examples
    --------
    >>> from veracle.audit import JudgeAudit
    >>> from veracle.correction import correct_rate
    >>> audit = JudgeAudit.from_counts(380, 20, 360, 40)
    >>> results = {
    ...     "model_a": correct_rate(audit, n_items=5000, n_pass=4600),
    ...     "model_b": correct_rate(audit, n_items=5000, n_pass=3500),
    ... }
    >>> {k: d.verdict for k, d in decide_many(results, 0.8).items()}
    {'model_a': 'pass', 'model_b': 'fail'}
    """
    level = check_alpha(alpha)
    names = list(results)
    if not names:
        raise ValidationError("results must not be empty.")
    taus = {
        k: float(threshold[k]) if isinstance(threshold, Mapping) else float(threshold)
        for k in names
    }
    raw = {k: threshold_decision(results[k], taus[k], level, name=k) for k in names}
    p_pass = adjust_pvalues([raw[k].pvalue_pass for k in names], method)
    p_fail = adjust_pvalues([raw[k].pvalue_fail for k in names], method)
    out: dict[str, Decision] = {}
    for k, pp, pf in zip(names, p_pass, p_fail, strict=True):
        d = raw[k]
        out[k] = Decision(
            name=k,
            verdict=_verdict(pp, pf, level),
            threshold=d.threshold,
            estimate=d.estimate,
            lower_bound=d.lower_bound,
            upper_bound=d.upper_bound,
            pvalue_pass=pp,
            pvalue_fail=pf,
            alpha=level,
            naive_verdict=d.naive_verdict,
        )
    return out

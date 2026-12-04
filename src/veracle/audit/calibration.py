"""Estimating how often an LLM judge agrees with human labels.

A *judge* returns a binary verdict ``J`` (pass or fail, correct or
incorrect, safe or unsafe) for each item. A small *audit* sample is also
labelled by humans, giving the true label ``Y``. The judge's error is
summarised by

* sensitivity ``P(J = 1 | Y = 1)``: how often a truly passing item is
  judged as passing, and
* specificity ``P(J = 0 | Y = 0)``: how often a truly failing item is
  judged as failing.

Because both are conditional on the true label, the audit may contain any
mix of passing and failing items. Enriching the audit with rare failures,
for example, is allowed, as long as items are chosen at random within each
true class.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from veracle._utils.stats import chi2_sf, clopper_pearson
from veracle._utils.validation import as_binary, check_alpha, encode_clusters
from veracle.exceptions import ValidationError

__all__ = ["ConsistencyResult", "JudgeAudit", "audit_by_group", "judge_consistency"]


@dataclass(frozen=True)
class JudgeAudit:
    """Agreement between judge verdicts and human labels.

    Create it with :meth:`from_labels` or :meth:`from_counts`.

    Attributes
    ----------
    true_positive:
        Items that humans and the judge both marked as passing.
    false_negative:
        Items that humans marked as passing and the judge as failing.
    true_negative:
        Items that both marked as failing.
    false_positive:
        Items that humans marked as failing and the judge as passing.
    human:
        Human labels in input order, if the audit was built from labels.
    judge:
        Judge verdicts in input order, if the audit was built from labels.
    clusters:
        Integer cluster codes of the audited items, if given.
    """

    true_positive: int
    false_negative: int
    true_negative: int
    false_positive: int
    human: npt.NDArray[np.int8] | None = None
    judge: npt.NDArray[np.int8] | None = None
    clusters: npt.NDArray[np.intp] | None = None

    def __post_init__(self) -> None:
        counts = (self.true_positive, self.false_negative, self.true_negative, self.false_positive)
        if any(int(c) != c or c < 0 for c in counts):
            raise ValidationError("Audit counts must be nonnegative integers.")
        if self.n_positive == 0 or self.n_negative == 0:
            raise ValidationError(
                "The audit needs at least one truly passing and one truly failing item."
            )

    @classmethod
    def from_labels(
        cls,
        human: npt.ArrayLike,
        judge: npt.ArrayLike,
        clusters: npt.ArrayLike | None = None,
    ) -> JudgeAudit:
        """Build an audit from paired human labels and judge verdicts.

        Examples
        --------
        >>> audit = JudgeAudit.from_labels([1, 1, 1, 0, 0], [1, 1, 0, 0, 1])
        >>> audit.sensitivity, audit.specificity
        (0.6666666666666666, 0.5)
        """
        y = as_binary(human, "human")
        j = as_binary(judge, "judge")
        if y.shape != j.shape:
            raise ValidationError("human and judge must have the same length.")
        return cls(
            true_positive=int(np.sum((y == 1) & (j == 1))),
            false_negative=int(np.sum((y == 1) & (j == 0))),
            true_negative=int(np.sum((y == 0) & (j == 0))),
            false_positive=int(np.sum((y == 0) & (j == 1))),
            human=y,
            judge=j,
            clusters=encode_clusters(clusters, y.shape[0], "clusters"),
        )

    @classmethod
    def from_counts(
        cls, true_positive: int, false_negative: int, true_negative: int, false_positive: int
    ) -> JudgeAudit:
        """Build an audit from the four cells of the confusion matrix.

        Examples
        --------
        >>> round(JudgeAudit.from_counts(90, 10, 40, 10).youden, 3)
        0.7
        """
        return cls(int(true_positive), int(false_negative), int(true_negative), int(false_positive))

    @property
    def n(self) -> int:
        """Number of audited items."""
        return self.n_positive + self.n_negative

    @property
    def n_positive(self) -> int:
        """Number of truly passing items in the audit."""
        return self.true_positive + self.false_negative

    @property
    def n_negative(self) -> int:
        """Number of truly failing items in the audit."""
        return self.true_negative + self.false_positive

    @property
    def sensitivity(self) -> float:
        """Share of truly passing items that the judge passes."""
        return self.true_positive / self.n_positive

    @property
    def specificity(self) -> float:
        """Share of truly failing items that the judge fails."""
        return self.true_negative / self.n_negative

    @property
    def youden(self) -> float:
        """Youden's index ``sensitivity + specificity - 1``.

        Zero means a judge that is no better than a coin flip; one means a
        perfect judge. The correction divides by this number, so small
        values inflate the uncertainty.
        """
        return self.sensitivity + self.specificity - 1.0

    @property
    def agreement(self) -> float:
        """Raw share of items on which judge and humans agree."""
        return (self.true_positive + self.true_negative) / self.n

    @property
    def has_labels(self) -> bool:
        """Whether item level labels are available (needed for the bootstrap)."""
        return self.human is not None and self.judge is not None

    def sensitivity_variance(self) -> float:
        """Variance of the estimated sensitivity.

        Uses the Laplace adjusted proportion ``(x + 1) / (n + 2)`` so that
        the variance stays positive when the judge is perfect on the audit.
        With clusters, the cluster-robust ratio variance is used when it is
        larger.
        """
        return self._variance(positive=True)

    def specificity_variance(self) -> float:
        """Variance of the estimated specificity. See :meth:`sensitivity_variance`."""
        return self._variance(positive=False)

    def _variance(self, positive: bool) -> float:
        x = self.true_positive if positive else self.true_negative
        m = self.n_positive if positive else self.n_negative
        p_adj = (x + 1.0) / (m + 2.0)
        iid = p_adj * (1.0 - p_adj) / m
        if self.clusters is None or self.human is None or self.judge is None:
            return iid
        target = 1 if positive else 0
        in_class = (self.human == target).astype(np.float64)
        hit = in_class * (self.judge == target)
        ratio = float(hit.sum() / in_class.sum())
        n_groups = int(self.clusters.max()) + 1
        a = np.bincount(self.clusters, weights=hit, minlength=n_groups)
        b = np.bincount(self.clusters, weights=in_class, minlength=n_groups)
        robust = float(
            n_groups / (n_groups - 1) * np.sum((a - ratio * b) ** 2) / in_class.sum() ** 2
        )
        return max(iid, robust)

    def intervals(self, alpha: float = 0.05) -> dict[str, tuple[float, float]]:
        """Exact (Clopper-Pearson) intervals for sensitivity and specificity.

        The intervals ignore clustering.
        """
        level = check_alpha(alpha)
        return {
            "sensitivity": clopper_pearson(self.true_positive, self.n_positive, level),
            "specificity": clopper_pearson(self.true_negative, self.n_negative, level),
        }

    def to_dict(self) -> dict[str, Any]:
        """Return counts and derived quantities as a dictionary."""
        out = {
            "true_positive": self.true_positive,
            "false_negative": self.false_negative,
            "true_negative": self.true_negative,
            "false_positive": self.false_positive,
            "n": self.n,
            "sensitivity": self.sensitivity,
            "specificity": self.specificity,
            "youden": self.youden,
            "agreement": self.agreement,
        }
        return out

    def summary(self, alpha: float = 0.05) -> str:
        """Plain text summary with exact confidence intervals."""
        ci = self.intervals(alpha)
        level = round(100 * (1 - alpha))
        se_lo, se_hi = ci["sensitivity"]
        sp_lo, sp_hi = ci["specificity"]
        return "\n".join(
            [
                f"audited items: {self.n} ({self.n_positive} truly pass, "
                f"{self.n_negative} truly fail)",
                f"sensitivity: {self.sensitivity:.3f} ({level}% CI {se_lo:.3f} to {se_hi:.3f})",
                f"specificity: {self.specificity:.3f} ({level}% CI {sp_lo:.3f} to {sp_hi:.3f})",
                f"Youden's index: {self.youden:.3f}",
                f"raw agreement: {self.agreement:.3f}",
            ]
        )

    def __repr__(self) -> str:
        return (
            f"JudgeAudit(n={self.n}, sensitivity={self.sensitivity:.3f}, "
            f"specificity={self.specificity:.3f})"
        )


def audit_by_group(
    human: npt.ArrayLike, judge: npt.ArrayLike, groups: npt.ArrayLike
) -> dict[str, JudgeAudit]:
    """Build one audit per group, for example per evaluated model.

    Examples
    --------
    >>> out = audit_by_group([1, 0, 1, 0], [1, 0, 0, 0], ["a", "a", "b", "b"])
    >>> out["a"].sensitivity, out["b"].sensitivity
    (1.0, 0.0)
    """
    y = as_binary(human, "human")
    j = as_binary(judge, "judge")
    labels = np.atleast_1d(np.asarray(groups)).astype(str)
    if not (y.shape == j.shape == labels.shape):
        raise ValidationError("human, judge and groups must have the same length.")
    return {
        str(g): JudgeAudit.from_labels(y[labels == g], j[labels == g])
        for g in dict.fromkeys(labels.tolist())
    }


@dataclass(frozen=True)
class ConsistencyResult:
    """Test of whether the judge errs equally often in every group.

    Attributes
    ----------
    sensitivity_pvalue, specificity_pvalue:
        Chi-square test p-values for equal sensitivity and equal specificity
        across groups.
    sensitivities, specificities:
        Estimates per group.
    consistent:
        Whether neither test rejects at level ``alpha``.
    alpha:
        Level of the tests.
    """

    sensitivity_pvalue: float
    specificity_pvalue: float
    sensitivities: dict[str, float]
    specificities: dict[str, float]
    consistent: bool
    alpha: float

    def to_dict(self) -> dict[str, Any]:
        """Return the result as a dictionary."""
        return asdict(self)


def _homogeneity_pvalue(successes: Sequence[int], totals: Sequence[int]) -> float:
    s = np.asarray(successes, dtype=np.float64)
    t = np.asarray(totals, dtype=np.float64)
    p = s.sum() / t.sum()
    if p in (0.0, 1.0):
        return 1.0
    expected_s = t * p
    expected_f = t * (1 - p)
    stat = float(
        np.sum((s - expected_s) ** 2 / expected_s + ((t - s) - expected_f) ** 2 / expected_f)
    )
    return chi2_sf(stat, len(s) - 1)


def judge_consistency(audits: dict[str, JudgeAudit], alpha: float = 0.05) -> ConsistencyResult:
    """Test whether sensitivity and specificity are the same in every group.

    The misclassification correction assumes that the judge's error rates
    do not depend on which model produced the answer (non-differential
    error). A significant result means that each group needs its own audit.
    Absence of significance is not proof of equality, especially with small
    audits.

    Examples
    --------
    >>> a = JudgeAudit.from_counts(90, 10, 45, 5)
    >>> b = JudgeAudit.from_counts(60, 40, 45, 5)
    >>> judge_consistency({"model_a": a, "model_b": b}).consistent
    False
    """
    level = check_alpha(alpha)
    if len(audits) < 2:
        raise ValidationError("Need audits for at least two groups.")
    names = list(audits)
    p_se = _homogeneity_pvalue(
        [audits[g].true_positive for g in names], [audits[g].n_positive for g in names]
    )
    p_sp = _homogeneity_pvalue(
        [audits[g].true_negative for g in names], [audits[g].n_negative for g in names]
    )
    return ConsistencyResult(
        sensitivity_pvalue=p_se,
        specificity_pvalue=p_sp,
        sensitivities={g: audits[g].sensitivity for g in names},
        specificities={g: audits[g].specificity for g in names},
        consistent=bool(p_se > level and p_sp > level),
        alpha=level,
    )


def _check_informative(audit: JudgeAudit) -> None:
    from veracle.exceptions import NonInformativeJudgeError

    if audit.youden <= 0 or math.isclose(audit.youden, 0.0, abs_tol=1e-12):
        raise NonInformativeJudgeError(
            f"Youden's index on the audit is {audit.youden:.3f}; the judge is no better than "
            "chance, so its verdicts cannot be corrected."
        )

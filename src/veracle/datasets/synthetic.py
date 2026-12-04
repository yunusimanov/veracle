"""Synthetic judged evaluations for examples, tests and simulation studies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from veracle.audit.calibration import JudgeAudit
from veracle.exceptions import ValidationError

__all__ = ["JudgedEvaluation", "simulate_evaluation"]


@dataclass(frozen=True)
class JudgedEvaluation:
    """A simulated evaluation scored by an imperfect judge.

    Attributes
    ----------
    judge:
        Judge verdicts for all evaluated items.
    human:
        True labels of all items (hidden in practice).
    clusters:
        Prompt identifier of every item, if items are clustered.
    audit:
        A separate human audit of the judge.
    audit_mask:
        Items of the evaluation set chosen for a within-set audit (for
        :func:`~veracle.correction.ppi_rate`).
    true_rate:
        Population pass rate used to generate the data.
    """

    judge: npt.NDArray[np.int8]
    human: npt.NDArray[np.int8]
    clusters: npt.NDArray[np.int64] | None
    audit: JudgeAudit
    audit_mask: npt.NDArray[np.bool_]
    true_rate: float

    @property
    def human_for_audited(self) -> npt.NDArray[np.float64]:
        """Human labels with NaN for items outside ``audit_mask``."""
        return np.where(self.audit_mask, self.human.astype(np.float64), np.nan)


def _judge(
    y: npt.NDArray[np.int8], se: float, sp: float, rng: np.random.Generator
) -> npt.NDArray[np.int8]:
    u = rng.uniform(size=y.shape[0])
    return np.where(y == 1, u < se, u >= sp).astype(np.int8)


def simulate_evaluation(
    n_items: int,
    true_rate: float,
    sensitivity: float,
    specificity: float,
    n_audit: int = 200,
    audit_design: Literal["random", "balanced"] = "random",
    cluster_size: int = 1,
    icc: float = 0.0,
    seed: int | np.random.Generator | None = None,
) -> JudgedEvaluation:
    """Simulate items, true labels and judge verdicts.

    With ``cluster_size > 1`` items come in groups (for example several
    answers to the same prompt) whose pass probabilities share a beta
    distributed prompt effect with intra-cluster correlation ``icc``.

    Examples
    --------
    >>> data = simulate_evaluation(1000, 0.7, 0.9, 0.8, n_audit=100, seed=0)
    >>> data.judge.shape, data.audit.n
    ((1000,), 100)
    """
    if n_items < 2 or n_audit < 4:
        raise ValidationError("Need n_items >= 2 and n_audit >= 4.")
    for name, v in (
        ("true_rate", true_rate),
        ("sensitivity", sensitivity),
        ("specificity", specificity),
    ):
        if not 0.0 < v < 1.0 and name == "true_rate":
            raise ValidationError("true_rate must lie in (0, 1).")
        if not 0.0 <= v <= 1.0:
            raise ValidationError(f"{name} must lie in [0, 1].")
    if cluster_size < 1 or not 0.0 <= icc < 1.0:
        raise ValidationError("cluster_size must be positive and icc in [0, 1).")
    rng = np.random.default_rng(seed)
    clusters: npt.NDArray[np.int64] | None = None
    if cluster_size > 1 and icc > 0:
        n_groups = -(-n_items // cluster_size)
        k = 1.0 / icc - 1.0
        p_group = rng.beta(true_rate * k, (1 - true_rate) * k, n_groups)
        clusters = np.repeat(np.arange(n_groups), cluster_size)[:n_items].astype(np.int64)
        y = (rng.uniform(size=n_items) < p_group[clusters]).astype(np.int8)
    else:
        y = rng.binomial(1, true_rate, n_items).astype(np.int8)
    judge = _judge(y, sensitivity, specificity, rng)
    if audit_design == "random":
        ya = rng.binomial(1, true_rate, n_audit).astype(np.int8)
    elif audit_design == "balanced":
        ya = np.r_[np.ones(n_audit // 2), np.zeros(n_audit - n_audit // 2)].astype(np.int8)
    else:
        raise ValidationError("audit_design must be 'random' or 'balanced'.")
    if ya.min() == ya.max():
        ya[0] = 1 - ya[0]
    audit = JudgeAudit.from_labels(ya, _judge(ya, sensitivity, specificity, rng))
    mask = np.zeros(n_items, dtype=bool)
    mask[rng.choice(n_items, size=min(n_audit, n_items), replace=False)] = True
    return JudgedEvaluation(judge, y, clusters, audit, mask, float(true_rate))

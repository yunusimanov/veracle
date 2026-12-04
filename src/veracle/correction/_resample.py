"""Variance and resampling helpers that respect clusters."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

__all__ = ["cluster_resample", "mean_variance"]


def mean_variance(
    x: npt.NDArray[np.float64], clusters: npt.NDArray[np.intp] | None = None
) -> float:
    r"""Variance of the sample mean of ``x``, cluster-robust if clusters are given.

    Without clusters this is ``var(x, ddof=1) / n``. With :math:`G` clusters
    and cluster totals :math:`T_g` of the centred values it is
    :math:`\frac{G}{G-1}\sum_g T_g^2 / n^2`.
    """
    n = x.shape[0]
    centred = x - x.mean()
    if clusters is None:
        return float(centred @ centred / (n - 1) / n)
    n_groups = int(clusters.max()) + 1
    totals = np.bincount(clusters, weights=centred, minlength=n_groups)
    return float(n_groups / (n_groups - 1) * (totals @ totals) / (n * n))


def cluster_resample(
    rng: np.random.Generator, n: int, clusters: npt.NDArray[np.intp] | None
) -> npt.NDArray[np.intp]:
    """Draw the indices of a bootstrap resample, whole clusters at a time if given."""
    if clusters is None:
        return rng.integers(0, n, n).astype(np.intp)
    n_groups = int(clusters.max()) + 1
    order = np.argsort(clusters, kind="stable")
    starts = np.searchsorted(clusters[order], np.arange(n_groups))
    ends = np.append(starts[1:], n)
    chosen = rng.integers(0, n_groups, n_groups)
    pieces = [order[starts[g] : ends[g]] for g in chosen]
    return np.concatenate(pieces).astype(np.intp)

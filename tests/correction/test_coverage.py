"""Simulation checks of interval coverage."""

from __future__ import annotations

import numpy as np
import pytest

from veracle.audit import JudgeAudit
from veracle.correction import compare_rates, correct_rate, ppi_rate
from veracle.datasets import simulate_evaluation

REPS = 300


def _tolerance(level: float, reps: int) -> float:
    return level - 3.0 * np.sqrt(level * (1 - level) / reps)


@pytest.mark.parametrize("method", ["delta", "bootstrap"])
@pytest.mark.parametrize(
    ("theta", "se", "sp", "n_audit"),
    [(0.7, 0.9, 0.8, 200), (0.3, 0.85, 0.9, 400)],
)
def test_rogan_gladen_coverage(
    theta: float, se: float, sp: float, n_audit: int, method: str
) -> None:
    hits = 0
    for seed in range(REPS):
        d = simulate_evaluation(2000, theta, se, sp, n_audit=n_audit, seed=seed)
        r = correct_rate(d.audit, d.judge, method=method, n_boot=400, seed=seed)  # type: ignore[arg-type]
        hits += r.ci_lower <= theta <= r.ci_upper
    assert hits / REPS >= _tolerance(0.95, REPS)


def test_naive_interval_undercovers() -> None:
    hits = 0
    for seed in range(REPS):
        d = simulate_evaluation(2000, 0.75, 0.95, 0.6, n_audit=300, seed=seed)
        q = d.judge.mean()
        half = 1.96 * np.sqrt(q * (1 - q) / 2000)
        hits += q - half <= 0.75 <= q + half
    assert hits / REPS < 0.2


def test_cluster_coverage() -> None:
    robust = naive = 0
    for seed in range(REPS):
        d = simulate_evaluation(
            2000, 0.7, 0.9, 0.85, n_audit=400, cluster_size=10, icc=0.3, seed=seed
        )
        a = correct_rate(d.audit, d.judge)
        c = correct_rate(d.audit, d.judge, clusters=d.clusters)
        naive += a.ci_lower <= 0.7 <= a.ci_upper
        robust += c.ci_lower <= 0.7 <= c.ci_upper
    assert robust / REPS >= _tolerance(0.95, REPS)
    assert naive < robust


def test_ppi_coverage() -> None:
    hits = 0
    for seed in range(REPS):
        d = simulate_evaluation(3000, 0.6, 0.88, 0.8, n_audit=200, seed=seed)
        r = ppi_rate(d.judge, d.human_for_audited)
        hits += r.ci_lower <= 0.6 <= r.ci_upper
    assert hits / REPS >= _tolerance(0.95, REPS)


def test_difference_coverage() -> None:
    hits = 0
    rng = np.random.default_rng(0)
    for seed in range(REPS):
        da = simulate_evaluation(2000, 0.75, 0.9, 0.8, n_audit=300, seed=seed)
        yb = rng.binomial(1, 0.7, 2000)
        jb = np.where(yb == 1, rng.uniform(size=2000) < 0.9, rng.uniform(size=2000) < 0.2)
        audit = JudgeAudit.from_labels(da.audit.human, da.audit.judge)  # type: ignore[arg-type]
        r = compare_rates(audit, da.judge, jb.astype(int))
        hits += r.ci_lower <= 0.05 <= r.ci_upper
    assert hits / REPS >= _tolerance(0.95, REPS)

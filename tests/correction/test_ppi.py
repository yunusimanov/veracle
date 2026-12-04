from __future__ import annotations

import numpy as np
import pytest

from veracle.correction import correct_rate, ppi_rate
from veracle.datasets import simulate_evaluation
from veracle.exceptions import ValidationError


def test_ppi_close_to_truth_and_tighter_than_audit_only() -> None:
    data = simulate_evaluation(5000, 0.6, 0.9, 0.85, n_audit=300, seed=0)
    result = ppi_rate(data.judge, data.human_for_audited)
    audit_only = data.human[data.audit_mask]
    classical_se = audit_only.std(ddof=1) / np.sqrt(audit_only.size)
    assert abs(result.estimate - data.human.mean()) < 3 * result.std_error
    assert result.std_error < classical_se
    assert result.method == "ppi"
    assert result.n_audit == 300


def test_ppi_does_not_need_informative_judge(rng: np.random.Generator) -> None:
    y = rng.binomial(1, 0.5, 2000)
    j = rng.binomial(1, 0.5, 2000)
    mask = rng.uniform(size=2000) < 0.1
    result = ppi_rate(j, np.where(mask, y, np.nan))
    assert 0.4 < result.estimate < 0.6


def test_ppi_bootstrap_with_clusters() -> None:
    data = simulate_evaluation(3000, 0.7, 0.9, 0.8, n_audit=300, cluster_size=10, icc=0.3, seed=1)
    result = ppi_rate(
        data.judge, data.human_for_audited, method="bootstrap", clusters=data.clusters, seed=2
    )
    assert result.method == "ppi (bootstrap)"
    assert result.uses_bootstrap


def test_ppi_tighter_than_rogan_gladen_with_same_labels() -> None:
    widths_ppi, widths_rg = [], []
    for seed in range(20):
        data = simulate_evaluation(4000, 0.7, 0.9, 0.8, n_audit=300, seed=seed)
        from veracle.audit import JudgeAudit

        audit = JudgeAudit.from_labels(data.human[data.audit_mask], data.judge[data.audit_mask])
        widths_ppi.append(ppi_rate(data.judge, data.human_for_audited).std_error)
        widths_rg.append(correct_rate(audit, data.judge).std_error)
    assert np.mean(widths_ppi) < np.mean(widths_rg)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"judge": [1, 0, 1], "human": [1, 0]},
        {"judge": [1, 0, 1, 1], "human": [1, np.nan, np.nan, np.nan]},
        {"judge": [1, 0, 1, 1], "human": [1, 2, 0, np.nan]},
        {"judge": [1, 0, 1, 1], "human": [1, 0, 1, np.nan], "method": "exact"},
        {"judge": [1, 0, 1, 1], "human": [1, 0, 1, np.nan], "clusters": [1, 1, 2, 2]},
        {"judge": [1, 0, 1, 1], "human": [1, 0, 1, np.nan], "method": "bootstrap", "n_boot": 5},
    ],
)
def test_validation(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ppi_rate(**kwargs)  # type: ignore[arg-type]

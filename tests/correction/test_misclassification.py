from __future__ import annotations

import math

import numpy as np
import pytest

from veracle.audit import JudgeAudit
from veracle.correction import compare_rates, correct_rate, rogan_gladen
from veracle.datasets import simulate_evaluation
from veracle.exceptions import NonInformativeJudgeError, ValidationError


def test_rogan_gladen_inverts_misclassification() -> None:
    for theta in (0.1, 0.5, 0.9):
        q = theta * 0.9 + (1 - theta) * (1 - 0.8)
        assert rogan_gladen(q, 0.9, 0.8) == pytest.approx(theta)
    assert rogan_gladen(0.05, 0.9, 0.8) == 0.0
    assert rogan_gladen(0.99, 0.9, 0.8) == 1.0


def test_perfect_judge_gives_naive_rate() -> None:
    audit = JudgeAudit.from_counts(100, 0, 100, 0)
    result = correct_rate(audit, n_items=1000, n_pass=700)
    assert result.estimate == pytest.approx(0.7)
    assert result.bias == pytest.approx(0.0)


def test_counts_and_verdicts_agree() -> None:
    audit = JudgeAudit.from_counts(90, 10, 80, 20)
    verdicts = np.r_[np.ones(650), np.zeros(350)]
    a = correct_rate(audit, verdicts)
    b = correct_rate(audit, n_items=1000, n_pass=650)
    assert a.estimate == pytest.approx(b.estimate)
    assert a.std_error == pytest.approx(b.std_error, rel=1e-3)


def test_audit_uncertainty_widens_interval() -> None:
    small = JudgeAudit.from_counts(45, 5, 40, 10)
    large = JudgeAudit.from_counts(4500, 500, 4000, 1000)
    a = correct_rate(small, n_items=5000, n_pass=3500)
    b = correct_rate(large, n_items=5000, n_pass=3500)
    assert a.estimate == pytest.approx(b.estimate)
    assert a.std_error > 2 * b.std_error


def test_bootstrap_close_to_delta() -> None:
    audit = JudgeAudit.from_counts(450, 50, 400, 100)
    delta = correct_rate(audit, n_items=4000, n_pass=2800)
    boot = correct_rate(audit, n_items=4000, n_pass=2800, method="bootstrap", seed=0)
    assert boot.uses_bootstrap
    assert boot.std_error == pytest.approx(delta.std_error, rel=0.15)
    assert boot.ci_lower == pytest.approx(delta.ci_lower, abs=0.01)


def test_bootstrap_with_labels_and_clusters() -> None:
    data = simulate_evaluation(1500, 0.7, 0.9, 0.8, n_audit=300, cluster_size=5, icc=0.3, seed=1)
    labels = data.audit
    audit = JudgeAudit.from_labels(labels.human, labels.judge, clusters=np.arange(300) // 3)
    result = correct_rate(audit, data.judge, clusters=data.clusters, method="bootstrap", seed=2)
    assert result.method == "rogan-gladen (bootstrap)"
    assert 0 <= result.ci_lower < result.estimate < result.ci_upper <= 1


def test_clusters_widen_delta_interval() -> None:
    data = simulate_evaluation(2000, 0.7, 0.9, 0.85, n_audit=500, cluster_size=20, icc=0.4, seed=3)
    plain = correct_rate(data.audit, data.judge)
    robust = correct_rate(data.audit, data.judge, clusters=data.clusters)
    assert robust.std_error > plain.std_error


def test_result_methods() -> None:
    audit = JudgeAudit.from_counts(180, 20, 170, 30)
    result = correct_rate(audit, n_items=3000, n_pass=2100)
    assert result.lower_bound(0.05) > result.ci_lower
    assert result.upper_bound(0.05) < result.ci_upper
    assert result.pvalue_above(0.5) < 0.001
    assert result.pvalue_below(0.5) > 0.999
    assert set(result.to_dict()) >= {"estimate", "naive", "bias", "ci_lower"}
    assert "corrected" in result.summary()


def test_non_informative_judge() -> None:
    audit = JudgeAudit.from_counts(50, 50, 50, 50)
    with pytest.raises(NonInformativeJudgeError):
        correct_rate(audit, n_items=100, n_pass=50)


def test_compare_rates_unpaired_and_paired(rng: np.random.Generator) -> None:
    audit = JudgeAudit.from_counts(450, 50, 400, 100)
    n = 3000
    ya = rng.binomial(1, 0.8, n)
    yb = rng.binomial(1, 0.7, n)

    def judge(y: np.ndarray) -> np.ndarray:
        return np.where(y == 1, rng.uniform(size=n) < 0.9, rng.uniform(size=n) < 0.2).astype(int)

    ja, jb = judge(ya), judge(yb)
    diff = compare_rates(audit, ja, jb)
    assert diff.estimate == pytest.approx(0.1, abs=0.04)
    assert abs(diff.naive) < abs(diff.estimate)
    assert diff.lower_limit == -1.0
    paired = compare_rates(audit, ja, jb, paired=True, method="bootstrap", seed=0)
    assert paired.uses_bootstrap
    boot = compare_rates(audit, ja, jb, method="bootstrap", seed=1)
    assert boot.std_error == pytest.approx(diff.std_error, rel=0.2)


def test_paired_clusters(rng: np.random.Generator) -> None:
    audit = JudgeAudit.from_counts(90, 10, 80, 20)
    a = rng.binomial(1, 0.7, 600)
    b = rng.binomial(1, 0.6, 600)
    clusters = np.repeat(np.arange(60), 10)
    result = compare_rates(audit, a, b, paired=True, clusters=clusters)
    assert math.isfinite(result.std_error)


@pytest.mark.parametrize(
    "call",
    [
        lambda a: correct_rate(a),
        lambda a: correct_rate(a, n_items=10, n_pass=11),
        lambda a: correct_rate(a, n_items=10, n_pass=5, method="exact"),
        lambda a: correct_rate(a, n_items=10, n_pass=5, method="bootstrap", n_boot=10),
        lambda a: correct_rate(a, n_items=10, n_pass=5, clusters=[1, 2]),
        lambda a: compare_rates(a, [1, 0], [1, 0, 1], paired=True),
        lambda a: compare_rates(a, [1, 0], [1, 0], clusters=[1, 2]),
        lambda a: compare_rates(a, [1, 0], [1, 0], method="exact"),
    ],
)
def test_validation(call) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValidationError):
        call(JudgeAudit.from_counts(90, 10, 80, 20))

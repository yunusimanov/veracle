from __future__ import annotations

import numpy as np
import pytest

from veracle.audit import JudgeAudit, audit_by_group, judge_consistency
from veracle.exceptions import ValidationError


def test_counts_and_rates() -> None:
    audit = JudgeAudit.from_labels([1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 0, 0, 0, 1])
    assert (audit.true_positive, audit.false_negative) == (3, 1)
    assert (audit.true_negative, audit.false_positive) == (2, 1)
    assert audit.n == 7
    assert audit.sensitivity == pytest.approx(0.75)
    assert audit.specificity == pytest.approx(2 / 3)
    assert audit.youden == pytest.approx(0.75 + 2 / 3 - 1)
    assert audit.agreement == pytest.approx(5 / 7)
    assert audit.has_labels
    assert "JudgeAudit" in repr(audit)


def test_from_counts_matches_labels() -> None:
    a = JudgeAudit.from_counts(3, 1, 2, 1)
    assert not a.has_labels
    assert a.to_dict()["sensitivity"] == pytest.approx(0.75)


def test_variance_is_positive_for_perfect_judge() -> None:
    audit = JudgeAudit.from_counts(50, 0, 50, 0)
    assert audit.sensitivity == 1.0
    assert audit.sensitivity_variance() > 0
    assert audit.specificity_variance() > 0


def test_variance_matches_binomial() -> None:
    audit = JudgeAudit.from_counts(900, 100, 400, 100)
    assert audit.sensitivity_variance() == pytest.approx(0.9 * 0.1 / 1000, rel=0.01)
    assert audit.specificity_variance() == pytest.approx(0.8 * 0.2 / 500, rel=0.01)


def test_cluster_variance_not_smaller(rng: np.random.Generator) -> None:
    n = 400
    clusters = np.repeat(np.arange(40), 10)
    y = rng.binomial(1, 0.6, n)
    hard = np.repeat(rng.uniform(size=40) < 0.3, 10)
    j = np.where(y == 1, np.where(hard, rng.binomial(1, 0.6, n), 1), rng.binomial(1, 0.2, n))
    plain = JudgeAudit.from_labels(y, j)
    clustered = JudgeAudit.from_labels(y, j, clusters=clusters)
    assert clustered.sensitivity_variance() >= plain.sensitivity_variance()
    assert clustered.sensitivity_variance() > 1.5 * plain.sensitivity_variance()


def test_intervals_and_summary() -> None:
    audit = JudgeAudit.from_counts(45, 5, 40, 10)
    ci = audit.intervals(0.05)
    assert ci["sensitivity"][0] < 0.9 < ci["sensitivity"][1]
    assert ci["specificity"][0] < 0.8 < ci["specificity"][1]
    text = audit.summary()
    assert "sensitivity: 0.900" in text
    assert "Youden" in text


def test_audit_by_group_and_consistency(rng: np.random.Generator) -> None:
    n = 2000
    groups = np.repeat(["a", "b"], n // 2)
    y = rng.binomial(1, 0.5, n)
    se = np.where(groups == "a", 0.95, 0.75)
    j = np.where(y == 1, rng.uniform(size=n) < se, rng.uniform(size=n) < 0.1).astype(int)
    audits = audit_by_group(y, j, groups)
    assert set(audits) == {"a", "b"}
    result = judge_consistency(audits)
    assert not result.consistent
    assert result.sensitivity_pvalue < 1e-6
    assert result.specificity_pvalue > 0.001
    assert result.to_dict()["sensitivities"]["a"] > 0.9


def test_consistency_when_equal(rng: np.random.Generator) -> None:
    n = 1000
    groups = np.repeat(["a", "b"], n // 2)
    y = rng.binomial(1, 0.5, n)
    j = np.where(y == 1, rng.uniform(size=n) < 0.9, rng.uniform(size=n) < 0.1).astype(int)
    assert judge_consistency(audit_by_group(y, j, groups)).consistent


def test_consistency_perfect_agreement() -> None:
    audits = {"a": JudgeAudit.from_counts(10, 0, 10, 0), "b": JudgeAudit.from_counts(10, 0, 10, 0)}
    result = judge_consistency(audits)
    assert result.sensitivity_pvalue == 1.0
    assert result.consistent


@pytest.mark.parametrize(
    "call",
    [
        lambda: JudgeAudit.from_labels([1, 1], [1, 0]),
        lambda: JudgeAudit.from_labels([0, 0], [1, 0]),
        lambda: JudgeAudit.from_labels([1, 0, 2], [1, 0, 1]),
        lambda: JudgeAudit.from_labels([1, 0], [1]),
        lambda: JudgeAudit.from_labels([], []),
        lambda: JudgeAudit.from_labels([1, 0], [1, 0], clusters=["a", "a"]),
        lambda: JudgeAudit.from_counts(-1, 1, 1, 1),
        lambda: audit_by_group([1, 0], [1, 0], ["a"]),
        lambda: judge_consistency({"a": JudgeAudit.from_counts(1, 1, 1, 1)}),
    ],
)
def test_validation(call) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValidationError):
        call()

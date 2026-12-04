from __future__ import annotations

import numpy as np
import pytest

from veracle.audit import JudgeAudit
from veracle.correction import correct_rate
from veracle.datasets import simulate_evaluation
from veracle.decisions import adjust_pvalues, decide_many, threshold_decision
from veracle.exceptions import ValidationError


def test_clear_pass_and_fail() -> None:
    audit = JudgeAudit.from_counts(950, 50, 900, 100)
    high = correct_rate(audit, n_items=10_000, n_pass=9000)
    low = correct_rate(audit, n_items=10_000, n_pass=6000)
    assert threshold_decision(high, 0.8).verdict == "pass"
    assert threshold_decision(low, 0.8).verdict == "fail"


def test_lenient_judge_flips_naive_pass() -> None:
    d = simulate_evaluation(20_000, 0.72, 0.97, 0.55, n_audit=1500, seed=4)
    decision = threshold_decision(correct_rate(d.audit, d.judge), 0.8, name="m")
    assert decision.naive_verdict == "pass"
    assert decision.verdict == "fail"
    assert decision.flipped
    assert "FAIL" in str(decision)
    assert decision.to_dict()["flipped"] is True


@pytest.mark.parametrize("method", ["delta", "bootstrap"])
def test_false_pass_rate_controlled_at_boundary(method: str) -> None:
    wrong = 0
    reps = 200
    for seed in range(reps):
        d = simulate_evaluation(3000, 0.8, 0.92, 0.75, n_audit=250, seed=seed)
        r = correct_rate(d.audit, d.judge, method=method, n_boot=300, seed=seed)  # type: ignore[arg-type]
        wrong += threshold_decision(r, 0.8, alpha=0.1).verdict == "pass"
    assert wrong / reps <= 0.1 + 3 * np.sqrt(0.1 * 0.9 / reps)


def test_bootstrap_pvalues_are_valid() -> None:
    audit = JudgeAudit.from_counts(180, 20, 160, 40)
    r = correct_rate(audit, n_items=2000, n_pass=1500, method="bootstrap", seed=0)
    assert 0 < r.pvalue_above(0.0) <= 0.01
    assert r.pvalue_below(1.0) <= 0.01
    assert r.lower_bound(0.05) <= r.estimate <= r.upper_bound(0.05)


def test_adjust_pvalues() -> None:
    p = [0.01, 0.04, 0.03, 0.5]
    assert adjust_pvalues(p, "bonferroni") == pytest.approx([0.04, 0.16, 0.12, 1.0])
    assert adjust_pvalues(p, "holm") == pytest.approx([0.04, 0.09, 0.09, 0.5])
    assert adjust_pvalues(p, "bh") == pytest.approx([0.04, 0.0533333, 0.0533333, 0.5])
    assert adjust_pvalues(p, "none") == p
    assert adjust_pvalues([], "holm") == []
    with pytest.raises(ValidationError):
        adjust_pvalues([1.5])
    with pytest.raises(ValidationError):
        adjust_pvalues([0.1], "sidak")  # type: ignore[arg-type]


def test_decide_many_controls_family() -> None:
    audit = JudgeAudit.from_counts(380, 20, 360, 40)
    results = {
        f"m{i}": correct_rate(audit, n_items=3000, n_pass=int(3000 * q))
        for i, q in enumerate([0.9, 0.86, 0.84, 0.7])
    }
    single = {k: threshold_decision(r, 0.8).verdict for k, r in results.items()}
    many = {k: d.verdict for k, d in decide_many(results, 0.8, method="holm").items()}
    assert many["m0"] == "pass"
    assert many["m3"] == "fail"
    assert sum(v == "pass" for v in many.values()) <= sum(v == "pass" for v in single.values())
    custom = decide_many(results, {"m0": 0.95, "m1": 0.8, "m2": 0.8, "m3": 0.5}, method="none")
    assert custom["m0"].threshold == 0.95
    with pytest.raises(ValidationError):
        decide_many({}, 0.8)

from __future__ import annotations

import math

import numpy as np
import pytest

from veracle.audit import audit_size, corrected_std_error, naive_bias
from veracle.correction import correct_rate
from veracle.datasets import simulate_evaluation
from veracle.exceptions import ValidationError


def test_naive_bias_formula() -> None:
    assert naive_bias(0.7, 1.0, 1.0) == 0.0
    assert naive_bias(0.5, 0.9, 0.9) == pytest.approx(0.0)
    assert naive_bias(0.75, 0.95, 0.6) == pytest.approx(0.75 * 0.95 + 0.25 * 0.4 - 0.75)


def test_planned_error_matches_simulation() -> None:
    planned = corrected_std_error(0.7, 0.9, 0.85, 3000, 300)
    estimates = [
        correct_rate(d.audit, d.judge).estimate
        for d in (
            simulate_evaluation(3000, 0.7, 0.9, 0.85, n_audit=300, seed=s) for s in range(300)
        )
    ]
    assert float(np.std(estimates)) == pytest.approx(planned, rel=0.12)


def test_audit_size_is_minimal() -> None:
    m = audit_size(0.04, 0.7, 0.9, 0.8, n_items=5000)
    z = 1.959964
    assert z * corrected_std_error(0.7, 0.9, 0.8, 5000, m) <= 0.04
    assert z * corrected_std_error(0.7, 0.9, 0.8, 5000, m - 1) > 0.04


def test_infinite_items_and_balanced_design() -> None:
    assert corrected_std_error(0.5, 0.9, 0.9, math.inf, 200) < corrected_std_error(
        0.5, 0.9, 0.9, 1000, 200
    )
    # With equal error variances, a random audit puts the labels where they
    # matter most; a balanced audit over-samples the rarer class.
    random = audit_size(0.03, 0.2, 0.9, 0.9, design="random")
    balanced = audit_size(0.03, 0.2, 0.9, 0.9, design="balanced")
    assert random < balanced


@pytest.mark.parametrize(
    "call",
    [
        lambda: corrected_std_error(0.5, 0.5, 0.5, 100, 100),
        lambda: corrected_std_error(0.5, 0.9, 0.9, 100, 1),
        lambda: corrected_std_error(0.5, 0.9, 0.9, 100, 100, design="other"),  # type: ignore[arg-type]
        lambda: corrected_std_error(1.5, 0.9, 0.9, 100, 100),
        lambda: audit_size(0.0, 0.5, 0.9, 0.9),
        lambda: audit_size(0.001, 0.5, 0.9, 0.9, n_items=100),
    ],
)
def test_validation(call) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValidationError):
        call()

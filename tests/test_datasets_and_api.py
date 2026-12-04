from __future__ import annotations

import importlib
from importlib import resources

import numpy as np
import pytest

import veracle
from veracle.datasets import simulate_evaluation
from veracle.exceptions import ValidationError


def test_simulation_matches_parameters() -> None:
    d = simulate_evaluation(50_000, 0.7, 0.9, 0.8, n_audit=4000, seed=0)
    assert d.human.mean() == pytest.approx(0.7, abs=0.01)
    assert d.judge[d.human == 1].mean() == pytest.approx(0.9, abs=0.01)
    assert 1 - d.judge[d.human == 0].mean() == pytest.approx(0.8, abs=0.01)
    assert d.audit.n == 4000
    assert d.audit_mask.sum() == 4000
    assert np.isnan(d.human_for_audited).sum() == 50_000 - 4000


def test_balanced_and_clustered() -> None:
    d = simulate_evaluation(1000, 0.9, 0.9, 0.8, n_audit=100, audit_design="balanced", seed=1)
    assert d.audit.n_positive == 50
    c = simulate_evaluation(1000, 0.5, 0.9, 0.8, cluster_size=10, icc=0.5, seed=2)
    assert c.clusters is not None
    assert c.clusters.max() == 99


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_items": 1, "true_rate": 0.5, "sensitivity": 0.9, "specificity": 0.9},
        {"n_items": 10, "true_rate": 1.0, "sensitivity": 0.9, "specificity": 0.9},
        {"n_items": 10, "true_rate": 0.5, "sensitivity": 1.2, "specificity": 0.9},
        {"n_items": 10, "true_rate": 0.5, "sensitivity": 0.9, "specificity": 0.9, "icc": 1.0},
        {
            "n_items": 10,
            "true_rate": 0.5,
            "sensitivity": 0.9,
            "specificity": 0.9,
            "audit_design": "x",
        },
    ],
)
def test_validation(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        simulate_evaluation(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "module_name",
    ["veracle", "veracle.audit", "veracle.correction", "veracle.decisions", "veracle.datasets"],
)
def test_public_api(module_name: str) -> None:
    module = importlib.import_module(module_name)
    for name in module.__all__:
        assert hasattr(module, name)
    assert len(module.__all__) == len(set(module.__all__))


def test_version_and_marker() -> None:
    assert len(veracle.__version__.split(".")) == 3
    assert resources.files("veracle").joinpath("py.typed").is_file()

from __future__ import annotations

import math

import pytest

from veracle._utils.stats import binomial_cdf, chi2_sf, clopper_pearson, normal_cdf, wilson


def test_binomial_cdf_edges() -> None:
    assert binomial_cdf(-1, 10, 0.5) == 0.0
    assert binomial_cdf(10, 10, 0.5) == 1.0
    assert binomial_cdf(3, 10, 0.0) == 1.0
    assert binomial_cdf(3, 10, 1.0) == 0.0
    assert binomial_cdf(5, 10, 0.5) == pytest.approx(0.623046875)


def test_clopper_pearson_known_values() -> None:
    lo, hi = clopper_pearson(3, 20)
    assert lo == pytest.approx(0.0320703, abs=1e-6)
    assert hi == pytest.approx(0.3789268, abs=1e-6)
    assert clopper_pearson(20, 20)[1] == 1.0
    with pytest.raises(ValueError, match="0 <= x <= n"):
        clopper_pearson(5, 3)


def test_wilson_and_normal() -> None:
    lo, hi = wilson(0, 10)
    assert lo == 0.0
    assert 0.2 < hi < 0.35
    assert normal_cdf(0.0) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="0 <= x <= n"):
        wilson(1, 0)


@pytest.mark.parametrize(
    ("x", "df", "expected"),
    [(3.841458820694124, 1, 0.05), (11.070497693516351, 5, 0.05), (0.0, 3, 1.0)],
)
def test_chi2_sf(x: float, df: int, expected: float) -> None:
    assert chi2_sf(x, df) == pytest.approx(expected, abs=1e-9)
    with pytest.raises(ValueError, match="df"):
        chi2_sf(1.0, 0)
    assert math.isclose(chi2_sf(500.0, 2), 0.0, abs_tol=1e-100)

"""Coverage of naive and corrected intervals across judge qualities.

Run with ``python benchmarks/bench_coverage.py``. The script prints a small
table; it is not part of the test suite.
"""

from __future__ import annotations

import numpy as np

import veracle as vc
from veracle.datasets import simulate_evaluation

REPS = 400
SETTINGS = [
    (0.75, 0.95, 0.60, 400),
    (0.75, 0.90, 0.90, 200),
    (0.50, 0.80, 0.80, 300),
    (0.90, 0.97, 0.70, 300),
]


def main() -> None:
    left = f"{'rate':>5} {'sens':>5} {'spec':>5} {'audit':>5}"
    header = f"{left} | {'naive':>6} {'delta':>6} {'boot':>6} {'ppi':>6}"
    print(f"Coverage of nominal 95% intervals, 3000 items, {REPS} repetitions")
    print(header)
    print("-" * len(header))
    for theta, se, sp, m in SETTINGS:
        hits = {"naive": 0, "delta": 0, "boot": 0, "ppi": 0}
        for seed in range(REPS):
            d = simulate_evaluation(3000, theta, se, sp, n_audit=m, seed=seed)
            q = d.judge.mean()
            h = 1.96 * np.sqrt(q * (1 - q) / d.judge.size)
            hits["naive"] += q - h <= theta <= q + h
            r = vc.correct_rate(d.audit, d.judge)
            hits["delta"] += r.ci_lower <= theta <= r.ci_upper
            b = vc.correct_rate(d.audit, d.judge, method="bootstrap", n_boot=500, seed=seed)
            hits["boot"] += b.ci_lower <= theta <= b.ci_upper
            p = vc.ppi_rate(d.judge, d.human_for_audited)
            hits["ppi"] += p.ci_lower <= theta <= p.ci_upper
        cov = {k: v / REPS for k, v in hits.items()}
        print(
            f"{theta:>5} {se:>5} {sp:>5} {m:>5} | {cov['naive']:>6.3f} {cov['delta']:>6.3f} "
            f"{cov['boot']:>6.3f} {cov['ppi']:>6.3f}"
        )


if __name__ == "__main__":
    main()

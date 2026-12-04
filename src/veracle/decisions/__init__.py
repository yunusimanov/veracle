"""Threshold decisions and multiple claims with error control."""

from veracle.decisions.threshold import (
    Decision,
    adjust_pvalues,
    decide_many,
    threshold_decision,
)

__all__ = ["Decision", "adjust_pvalues", "decide_many", "threshold_decision"]

"""veracle: honest numbers from LLM judges.

LLM judges make mistakes. veracle measures those mistakes on a small human
audit, corrects the evaluation results for them, carries the uncertainty of
the audit into the final interval, and turns the result into yes or no
decisions with controlled error.

* :mod:`veracle.audit`: sensitivity and specificity of the judge, audit
  planning and a check that the judge errs equally for every model.
* :mod:`veracle.correction`: Rogan-Gladen and prediction-powered
  corrections with delta method or (cluster) bootstrap uncertainty, and
  corrected model comparisons.
* :mod:`veracle.decisions`: threshold decisions and multiple claims.
"""

from veracle._version import __version__
from veracle.audit import (
    ConsistencyResult,
    JudgeAudit,
    audit_by_group,
    audit_size,
    corrected_std_error,
    judge_consistency,
    naive_bias,
)
from veracle.correction import (
    CorrectedRate,
    compare_rates,
    correct_rate,
    ppi_rate,
    rogan_gladen,
)
from veracle.decisions import Decision, adjust_pvalues, decide_many, threshold_decision
from veracle.exceptions import NonInformativeJudgeError, ValidationError, VeracleError

__all__ = [
    "ConsistencyResult",
    "CorrectedRate",
    "Decision",
    "JudgeAudit",
    "NonInformativeJudgeError",
    "ValidationError",
    "VeracleError",
    "__version__",
    "adjust_pvalues",
    "audit_by_group",
    "audit_size",
    "compare_rates",
    "correct_rate",
    "corrected_std_error",
    "decide_many",
    "judge_consistency",
    "naive_bias",
    "ppi_rate",
    "rogan_gladen",
    "threshold_decision",
]

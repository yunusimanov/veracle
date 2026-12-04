"""Exception classes raised by veracle."""

from __future__ import annotations

__all__ = ["NonInformativeJudgeError", "ValidationError", "VeracleError"]


class VeracleError(Exception):
    """Base class for all errors raised by veracle."""


class ValidationError(VeracleError, ValueError):
    """Raised when an argument or an input array is invalid."""


class NonInformativeJudgeError(VeracleError):
    """Raised when the judge is no better than chance on the audit.

    The misclassification correction divides by Youden's index
    ``sensitivity + specificity - 1``. If it is not positive, the judge carries
    no information about the true labels and the correction is undefined.
    """

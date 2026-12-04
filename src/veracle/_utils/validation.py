"""Input validation helpers."""

from __future__ import annotations

from typing import cast

import numpy as np
import numpy.typing as npt

from veracle.exceptions import ValidationError

__all__ = ["as_binary", "check_alpha", "check_rate", "encode_clusters"]


def check_alpha(alpha: float, name: str = "alpha") -> float:
    """Return ``alpha`` as a float after checking that it lies in (0, 1)."""
    value = float(alpha)
    if not 0.0 < value < 1.0:
        raise ValidationError(f"{name} must lie strictly between 0 and 1, got {alpha!r}.")
    return value


def check_rate(value: float, name: str) -> float:
    """Check that ``value`` lies in [0, 1]."""
    result = float(value)
    if not 0.0 <= result <= 1.0:
        raise ValidationError(f"{name} must lie in [0, 1], got {value!r}.")
    return result


def as_binary(x: npt.ArrayLike, name: str) -> npt.NDArray[np.int8]:
    """Convert ``x`` to a one dimensional array of zeros and ones."""
    arr = np.atleast_1d(np.asarray(x))
    if arr.ndim != 1:
        raise ValidationError(f"{name} must be one dimensional, got shape {arr.shape}.")
    if arr.size == 0:
        raise ValidationError(f"{name} must not be empty.")
    if arr.dtype == bool:
        return arr.astype(np.int8)
    try:
        values = arr.astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} must contain only 0 and 1.") from exc
    if not np.all((values == 0.0) | (values == 1.0)):
        raise ValidationError(f"{name} must contain only 0 and 1 (pass/fail verdicts).")
    return values.astype(np.int8)


def encode_clusters(
    clusters: npt.ArrayLike | None, n: int, name: str
) -> npt.NDArray[np.intp] | None:
    """Encode cluster labels as integer codes, or return ``None``."""
    if clusters is None:
        return None
    arr = np.atleast_1d(np.asarray(clusters))
    if arr.ndim != 1 or arr.shape[0] != n:
        raise ValidationError(f"{name} must be one dimensional with length {n}.")
    _, codes = np.unique(arr, return_inverse=True)
    if int(codes.max()) + 1 < 2:
        raise ValidationError(f"{name} must contain at least two clusters.")
    return cast(npt.NDArray[np.intp], codes.astype(np.intp))

"""Pure-Python MESS implementation for Phase 4."""

from __future__ import annotations

import numpy as np


def per_variable_mess(training, projection) -> np.ndarray:
    """Return per-variable MESS scores for projection rows against training rows."""
    training = np.asarray(training, dtype=float)
    projection = np.asarray(projection, dtype=float)
    if training.ndim != 2 or projection.ndim != 2:
        raise ValueError("training and projection must both be 2D arrays.")
    if training.shape[1] != projection.shape[1]:
        raise ValueError("training and projection must have the same number of columns.")

    scores = np.empty((projection.shape[0], projection.shape[1]), dtype=float)
    for column in range(training.shape[1]):
        ref = np.sort(training[:, column])
        if ref.size == 0:
            raise ValueError("Training matrix must have at least one row.")
        minimum = ref[0]
        maximum = ref[-1]
        span = maximum - minimum
        if span == 0:
            scores[:, column] = np.where(
                np.isclose(projection[:, column], minimum),
                100.0,
                -100.0,
            )
            continue

        less_equal = np.searchsorted(ref, projection[:, column], side="right")
        percentile = 100.0 * less_equal / ref.size
        column_scores = np.empty(projection.shape[0], dtype=float)

        below = percentile == 0.0
        low = (percentile > 0.0) & (percentile <= 50.0)
        high = (percentile > 50.0) & (percentile < 100.0)
        above = percentile == 100.0

        column_scores[below] = 100.0 * (projection[below, column] - minimum) / span
        column_scores[low] = 2.0 * percentile[low]
        column_scores[high] = 2.0 * (100.0 - percentile[high])
        column_scores[above] = 100.0 * (maximum - projection[above, column]) / span
        scores[:, column] = column_scores
    return scores


def mess_score(training, projection) -> np.ndarray:
    """Return the MESS score, the minimum per-variable similarity per projection row."""
    return per_variable_mess(training, projection).min(axis=1)


def analog_mask(training, projection, *, threshold: float = 0.0) -> np.ndarray:
    """Return a boolean mask for projection rows that are climatically analogous."""
    return mess_score(training, projection) >= threshold


def mess_fraction_score(training, projection, *, threshold: float = 0.0) -> float:
    """Return the fraction of projection rows with MESS at or above the threshold."""
    mask = analog_mask(training, projection, threshold=threshold)
    if mask.size == 0:
        raise ValueError("Projection matrix must contain at least one row.")
    return float(mask.mean())

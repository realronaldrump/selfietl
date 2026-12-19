"""Estimate repeatable capture effects without fitting face shape against time."""
from __future__ import annotations

from datetime import date

import numpy as np


def adjacent_day_correction(
    dates: list[date],
    profiles: list[str],
    poses: np.ndarray,
    features: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Learn only effects that reduce errors outside their training dates.

    One pair per two distinct days. A contrast is never taken across cameras
    or gaps. Centering the increments removes constant rates of change, so
    steadily changing capture habits cannot explain a steady shape trend.
    """
    slopes = np.zeros((features.shape[1], poses.shape[1]))
    pairs = []
    used = set()
    for i in range(1, len(dates)):
        if (dates[i] - dates[i - 1]).days != 1 or profiles[i] != profiles[i - 1]:
            continue
        if dates[i - 1] in used or dates[i] in used:
            continue
        pairs.append(i)
        used.update(dates[i - 1:i + 1])
    if len(pairs) < 60:
        return slopes, len(pairs)

    x = np.diff(poses, axis=0)[np.array(pairs) - 1]
    y = np.diff(features, axis=0)[np.array(pairs) - 1]
    # Limit high-leverage retakes before fitting. Use robust scales learned
    # exclusively from the training portion of each chronological split.
    def fit(a, b):
        a = a - np.median(a, axis=0)
        b = b - np.median(b, axis=0)
        x_scale = 1.4826 * np.median(np.abs(a), axis=0)
        y_scale = 1.4826 * np.median(np.abs(b), axis=0)
        a = np.clip(a, -3 * x_scale, 3 * x_scale)
        b = np.clip(b, -3 * y_scale, 3 * y_scale)
        # Assess each predictor separately. No response-dependent feature
        # selection on the held-out dates, and no inversion of near-singular X.
        return (b.T @ a) / np.maximum(1.1 * (a * a).sum(axis=0), 1e-10)

    all_slopes = fit(x, y)
    valid = np.ones_like(slopes, dtype=bool)
    improvements = []
    for indices in np.array_split(np.arange(len(x)), 3):
        train = np.ones(len(x), dtype=bool)
        train[indices] = False
        model = fit(x[train], y[train])
        dx = x[indices] - np.median(x[train], axis=0)
        dy = y[indices] - np.median(y[train], axis=0)
        error = np.abs(dy[:, :, None] - dx[:, None, :] * model)
        original = np.abs(dy).mean(axis=0)[:, None]
        gain = 1 - error.mean(axis=0) / np.maximum(original, 1e-10)
        valid &= (model * all_slopes > 0) & (original > 1e-8) & (gain > -0.02)
        improvements.append(gain)
    # At most one predictor per feature. Correlated pose and framing changes
    # must not be subtracted twice.
    gains = np.where(valid, np.mean(improvements, axis=0), 0.0)
    for feature, predictor in enumerate(np.argmax(gains, axis=1)):
        if gains[feature, predictor] >= 0.03:
            slopes[feature, predictor] = all_slopes[feature, predictor]
    return slopes, len(pairs)

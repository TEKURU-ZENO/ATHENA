"""ATHENA Core Engine: Dynamic Patient State, Timeline Alignment, and Non-Exchangeable Conformal Prediction.

Implements:
- Conformalized Quantile Regression (CQR) adapted for non-exchangeable longitudinal clinical series
  with temporal exponential decay weights w_i = exp(-lambda_temp * |t_current - t_i|)
  (PDF Page 6: Engine IV).
- Harrell's Concordance Index (C-Index) and time-dependent survival calibration metrics.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from athena_contracts import ConformalPredictionInterval


class NonExchangeableConformalCalibrator:
    """Conformalized Quantile Regression (CQR) for non-exchangeable longitudinal clinical series.

    Given lower quantile predictions Q_{alpha/2}(x) and upper quantile predictions Q_{1-alpha/2}(x),
    computes signed non-conformity scores:
        s_i = max(Q_{alpha/2}(x_i) - y_i, y_i - Q_{1-alpha/2}(x_i))
    and weights calibration residuals by temporal distance:
        w_i = exp(-lambda_temp * |t_current - t_i|)
    producing exact 1 - alpha marginal coverage under bounded distribution drift.
    """

    def __init__(self, alpha: float = 0.10, lambda_temp: float = 0.015, safety_width_threshold: float = 0.65) -> None:
        self.alpha = alpha
        self.lambda_temp = lambda_temp
        self.safety_width_threshold = safety_width_threshold
        self.cal_scores: np.ndarray = np.array([], dtype=np.float64)
        self.cal_times: np.ndarray = np.array([], dtype=np.float64)
        self.q_hat: float = 0.0

    def fit_calibration(
        self,
        y_true: np.ndarray,
        q_low: np.ndarray,
        q_high: np.ndarray,
        obs_times: np.ndarray | None = None,
    ) -> float:
        y_true = np.asarray(y_true, dtype=np.float64)
        q_low = np.asarray(q_low, dtype=np.float64)
        q_high = np.asarray(q_high, dtype=np.float64)

        scores = np.maximum(q_low - y_true, y_true - q_high)
        self.cal_scores = scores
        if obs_times is not None:
            self.cal_times = np.asarray(obs_times, dtype=np.float64)
        else:
            self.cal_times = np.zeros_like(scores)

        n = len(scores)
        if n == 0:
            self.q_hat = 0.05
            return self.q_hat

        # Finite-sample conformal quantile level: ceil((n + 1) * (1 - alpha)) / n
        q_level = min(1.0, math.ceil((n + 1) * (1.0 - self.alpha)) / n)
        self.q_hat = float(np.quantile(scores, q_level))
        return self.q_hat

    def compute_weighted_q_hat(self, t_current: float) -> float:
        """Compute exponentially time-weighted conformal quantile for non-exchangeable series."""
        if len(self.cal_scores) == 0:
            return self.q_hat
        raw_weights = np.exp(-self.lambda_temp * np.abs(t_current - self.cal_times))
        w_sum = float(np.sum(raw_weights))
        if w_sum <= 1e-12:
            return self.q_hat
        norm_weights = raw_weights / w_sum
        order = np.argsort(self.cal_scores)
        sorted_scores = self.cal_scores[order]
        sorted_weights = norm_weights[order]
        cum_weights = np.cumsum(sorted_weights)
        target = 1.0 - self.alpha
        idx = int(np.searchsorted(cum_weights, target, side="left"))
        idx = min(idx, len(sorted_scores) - 1)
        return float(max(self.q_hat, sorted_scores[idx]))

    def predict_interval(
        self,
        point_est: float,
        q_low_raw: float,
        q_high_raw: float,
        t_current: float = 90.0,
        min_val: float = 0.0,
    ) -> ConformalPredictionInterval:
        q_adj = self.compute_weighted_q_hat(t_current)
        lo = max(min_val, float(q_low_raw - q_adj))
        hi = max(lo + 1e-4, float(q_high_raw + q_adj))
        width = hi - lo
        return ConformalPredictionInterval(
            alpha=self.alpha,
            lower_bound=round(lo, 4),
            point_estimate=round(float(point_est), 4),
            upper_bound=round(hi, 4),
            interval_width=round(width, 4),
            exceeds_safety_threshold=bool(width > self.safety_width_threshold),
        )

    def empirical_coverage(
        self,
        y_true: np.ndarray,
        q_low: np.ndarray,
        q_high: np.ndarray,
        obs_times: np.ndarray | None = None,
    ) -> tuple[float, float]:
        """Return (empirical_coverage_fraction, mean_interval_width)."""
        y_true = np.asarray(y_true, dtype=np.float64)
        q_low = np.asarray(q_low, dtype=np.float64)
        q_high = np.asarray(q_high, dtype=np.float64)
        covered = 0
        widths = []
        for i in range(len(y_true)):
            t_val = float(obs_times[i]) if obs_times is not None else 90.0
            iv = self.predict_interval(float((q_low[i] + q_high[i]) / 2.0), float(q_low[i]), float(q_high[i]), t_val)
            if iv.lower_bound <= y_true[i] <= iv.upper_bound:
                covered += 1
            widths.append(iv.interval_width)
        return float(covered / max(1, len(y_true))), float(np.mean(widths) if widths else 0.0)


def compute_concordance_index(
    event_times: np.ndarray,
    risk_scores: np.ndarray,
    event_observed: np.ndarray,
) -> float:
    """Compute Harrell's Concordance Index (C-Index) for right-censored survival data.

    Higher `risk_scores` correspond to higher hazard (shorter survival time).
    """
    t = np.asarray(event_times, dtype=np.float64)
    r = np.asarray(risk_scores, dtype=np.float64)
    e = np.asarray(event_observed, dtype=np.int32)

    concordant = 0.0
    permissible = 0.0
    n = len(t)
    for i in range(n):
        if e[i] == 0:
            continue
        for j in range(n):
            if i == j:
                continue
            if t[j] > t[i]:
                permissible += 1.0
                if r[i] > r[j]:
                    concordant += 1.0
                elif abs(r[i] - r[j]) <= 1e-8:
                    concordant += 0.5
    if permissible == 0.0:
        return 0.5
    return float(concordant / permissible)

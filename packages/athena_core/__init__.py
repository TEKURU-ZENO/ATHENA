"""ATHENA Core: survival statistics and conformal prediction.

- `CoxRidge`: L2-penalised Cox proportional-hazards model (Breslow ties), fitted with L-BFGS.
- `concordance_index`: Harrell's C-index for right-censored data.
- `bootstrap_ci`: percentile bootstrap for any statistic over patients.
- `WeightedSplitConformal`: split conformal quantile regression with optional non-exchangeable
  weights (Barber, Candes, Ramdas & Tibshirani, Ann. Statist. 2023). Coverage guarantee:
      P(Y in C(X)) >= 1 - alpha - sum_i w~_i * d_TV(Z, Z^i)
  i.e. exact 1 - alpha only under exchangeability; under drift the gap depends on how far the
  calibration distribution is from the test distribution. ATHENA has NOT established real-data
  coverage for any longitudinal oncology endpoint.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
from scipy.optimize import minimize


# ----------------------------------------------------------------------------- survival
def _risk_set_sums(time: np.ndarray, values: np.ndarray) -> np.ndarray:
    """For each i, sum of `values[j]` over j with time[j] >= time[i] (ties included). values: [n] or [n, p]."""
    order = np.argsort(-time, kind="mergesort")
    t_sorted = time[order]
    v_sorted = values[order]
    cums = np.cumsum(v_sorted, axis=0)
    # last index of each tie block (descending sort => ties contiguous)
    _, start, counts = np.unique(-t_sorted, return_index=True, return_counts=True)
    last = np.empty(len(t_sorted), dtype=np.int64)
    for s, c in zip(start, counts):
        last[s:s + c] = s + c - 1
    sums_sorted = cums[last]
    out = np.empty_like(sums_sorted)
    out[order] = sums_sorted
    return out


class CoxRidge:
    def __init__(self, penalty: float = 1.0) -> None:
        self.penalty = penalty
        self.coef_: np.ndarray | None = None

    def _nll_grad(self, beta: np.ndarray, X: np.ndarray, t: np.ndarray, e: np.ndarray) -> tuple[float, np.ndarray]:
        eta = X @ beta
        shift = eta.max()
        w = np.exp(eta - shift)
        s0 = _risk_set_sums(t, w)
        s1 = _risk_set_sums(t, w[:, None] * X)
        ev = e.astype(bool)
        n_ev = max(1, int(ev.sum()))
        ll = np.sum(eta[ev] - shift - np.log(s0[ev]))
        grad_ll = np.sum(X[ev] - s1[ev] / s0[ev, None], axis=0)
        nll = -ll / n_ev + 0.5 * self.penalty * float(beta @ beta)
        grad = -grad_ll / n_ev + self.penalty * beta
        return float(nll), grad

    def fit(self, X: np.ndarray, time: np.ndarray, event: np.ndarray) -> "CoxRidge":
        X = np.asarray(X, dtype=np.float64)
        beta0 = np.zeros(X.shape[1])
        res = minimize(self._nll_grad, beta0, args=(X, np.asarray(time, float), np.asarray(event, int)),
                       jac=True, method="L-BFGS-B", options={"maxiter": 500})
        self.coef_ = res.x
        return self

    def predict_risk(self, X: np.ndarray) -> np.ndarray:
        assert self.coef_ is not None
        return np.asarray(X, dtype=np.float64) @ self.coef_


def concordance_index(time: np.ndarray, risk: np.ndarray, event: np.ndarray) -> float:
    """Harrell's C: among comparable pairs (i had event, t_i < t_j), fraction with risk_i > risk_j."""
    t = np.asarray(time, float)
    r = np.asarray(risk, float)
    e = np.asarray(event, bool)
    comparable = e[:, None] & (t[:, None] < t[None, :])
    n = comparable.sum()
    if n == 0:
        return float("nan")
    diff = r[:, None] - r[None, :]
    conc = ((diff > 0) & comparable).sum() + 0.5 * ((diff == 0) & comparable).sum()
    return float(conc / n)


def bootstrap_ci(stat: Callable[[np.ndarray], float], n: int, n_boot: int = 1000, seed: int = 0,
                 level: float = 0.95) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        v = stat(idx)
        if np.isfinite(v):
            vals.append(v)
    lo, hi = np.percentile(vals, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return float(lo), float(hi)


# ----------------------------------------------------------------------------- conformal
class WeightedSplitConformal:
    """Conformalised quantile regression (Romano et al. 2019) with optional temporal weights.

    Scores: s_i = max(q_lo(x_i) - y_i, y_i - q_hi(x_i)).
    Unweighted (lambda_temp=0): q_hat = ceil((n+1)(1-alpha))/n empirical quantile.
    Weighted: w_i = exp(-lambda_temp |t* - t_i|), normalised together with a unit test-point weight at +inf
    (Barber et al. 2023). If the weighted mass never reaches 1 - alpha, the interval is infinite.
    """

    def __init__(self, alpha: float = 0.10, lambda_temp: float = 0.0) -> None:
        self.alpha = alpha
        self.lambda_temp = lambda_temp
        self.scores = np.array([])
        self.times = np.array([])

    def fit(self, y: np.ndarray, q_lo: np.ndarray, q_hi: np.ndarray, times: np.ndarray | None = None) -> "WeightedSplitConformal":
        y, q_lo, q_hi = (np.asarray(a, float) for a in (y, q_lo, q_hi))
        self.scores = np.maximum(q_lo - y, y - q_hi)
        self.times = np.zeros_like(self.scores) if times is None else np.asarray(times, float)
        return self

    def quantile(self, t_star: float = 0.0) -> float:
        n = len(self.scores)
        if n == 0:
            return math.inf
        if self.lambda_temp <= 0.0:
            k = math.ceil((n + 1) * (1 - self.alpha))
            if k > n:
                return math.inf
            return float(np.sort(self.scores)[k - 1])
        w = np.exp(-self.lambda_temp * np.abs(t_star - self.times))
        w_norm = w / (w.sum() + 1.0)  # test point carries weight 1 at +inf
        order = np.argsort(self.scores)
        cum = np.cumsum(w_norm[order])
        idx = int(np.searchsorted(cum, 1 - self.alpha, side="left"))
        if idx >= n:
            return math.inf
        return float(self.scores[order][idx])

    def interval(self, q_lo: float, q_hi: float, t_star: float = 0.0) -> tuple[float, float]:
        q = self.quantile(t_star)
        return q_lo - q, q_hi + q

    def coverage(self, y: np.ndarray, q_lo: np.ndarray, q_hi: np.ndarray, times: np.ndarray | None = None) -> tuple[float, float]:
        covered, widths = 0, []
        for i in range(len(y)):
            lo, hi = self.interval(float(q_lo[i]), float(q_hi[i]), 0.0 if times is None else float(times[i]))
            covered += int(lo <= y[i] <= hi)
            widths.append(hi - lo)
        return covered / max(1, len(y)), float(np.mean(widths))

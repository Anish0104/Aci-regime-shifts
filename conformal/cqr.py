"""Conformalized Quantile Regression (CQR) and ACI on CQR intervals."""
import numpy as np


def cqr_scores(q_lo, q_hi, y):
    """Signed CQR nonconformity scores: max(q_lo - y, y - q_hi)."""
    q_lo, q_hi, y = np.asarray(q_lo), np.asarray(q_hi), np.asarray(y)
    return np.maximum(q_lo - y, y - q_hi)


def cqr_quantile(scores, alpha):
    """Finite-sample-corrected (1 - alpha) quantile of signed CQR scores."""
    n = len(scores)
    if alpha <= 0:
        return np.inf
    if alpha >= 1:
        return -np.inf
    level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    return float(np.quantile(scores, level, method="higher"))


def split_cqr(q_lo, q_hi, cal_scores, alpha=0.1):
    """Fixed-adjustment CQR interval: [q_lo - q, q_hi + q]."""
    q_lo, q_hi = np.asarray(q_lo), np.asarray(q_hi)
    q = cqr_quantile(cal_scores, alpha)
    return q_lo - q, q_hi + q


def aci_cqr(q_lo, q_hi, y, cal_scores, alpha=0.1, gamma=0.005):
    """Adaptive Conformal Inference applied to CQR quantile intervals."""
    q_lo, q_hi, y = np.asarray(q_lo), np.asarray(q_hi), np.asarray(y)
    T = len(y)
    lo, hi = np.empty(T), np.empty(T)
    alphas = np.empty(T)
    a = alpha
    for t in range(T):
        q = cqr_quantile(cal_scores, a)
        lo[t], hi[t] = q_lo[t] - q, q_hi[t] + q
        alphas[t] = a
        err = float(not (lo[t] <= y[t] <= hi[t]))
        a = a + gamma * (alpha - err)
    return lo, hi, alphas

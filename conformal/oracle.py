"""Post-shift oracle Split Conformal reference baseline.

NOTE: This is a non-deployable reference that uses future information
(the entire post-shift test segment) to calibrate post-shift quantiles.
It is used only as a lower bound on the interval width needed after the shift.
"""
import numpy as np
from conformal.split import conformal_quantile


def oracle_split(preds, y, cal_scores, shift_idx, alpha=0.1):
    """Split Conformal before shift_idx; oracle post-shift quantile from shift_idx onward."""
    preds = np.asarray(preds)
    y = np.asarray(y)
    q_pre = conformal_quantile(cal_scores, alpha)
    q_post = conformal_quantile(np.abs(y[shift_idx:] - preds[shift_idx:]), alpha)
    q = np.empty(len(preds), dtype=float)
    q[:shift_idx] = q_pre
    q[shift_idx:] = q_post
    return preds - q, preds + q

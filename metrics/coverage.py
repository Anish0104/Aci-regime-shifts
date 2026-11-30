"""Coverage, width, recovery time and miscoverage streaks."""
import numpy as np


def hits(y, lo, hi):
    return ((y >= lo) & (y <= hi)).astype(float)


def rolling_coverage(h, window=100):
    """Trailing-window coverage; NaN until the window fills."""
    c = np.convolve(h, np.ones(window) / window, mode="full")[: len(h)]
    c[: window - 1] = np.nan
    return c


def recovery_time(roll_cov, shift_idx, threshold=0.88, hold=50):
    """Steps after the shift until rolling coverage first drops below threshold
    and then stays >= threshold for `hold` steps. None if it never recovers.
    Returns 0 if coverage never dropped below the threshold."""
    post = roll_cov[shift_idx:]
    below = np.where(post < threshold)[0]
    if len(below) == 0:
        return 0
    start = below[0]
    ok = post >= threshold
    run = 0
    for i in range(start, len(post)):
        run = run + 1 if ok[i] else 0
        if run >= hold:
            return i - hold + 1
    return None


def longest_miss_streak(h):
    best = cur = 0
    for v in h:
        cur = cur + 1 if v == 0 else 0
        best = max(best, cur)
    return best


def mean_width(lo, hi):
    w = hi - lo
    return float(np.mean(w[np.isfinite(w)]))


def recovery_time_from_trough(roll_cov, shift_idx, threshold=0.88, hold=50):
    """Steps from the post-shift coverage trough until rolling coverage stays
    >= threshold for `hold` consecutive steps. None if it never recovers;
    0 if coverage never drops below threshold after the shift."""
    post = roll_cov[shift_idx:]
    if not np.any(post < threshold):
        return 0
    trough = int(np.nanargmin(post))
    ok = post >= threshold
    run = 0
    for i in range(trough, len(post)):
        run = run + 1 if ok[i] else 0
        if run >= hold:
            return (i - hold + 1) - trough
    return None


def width_instability(lo, hi):
    """Return dispersion, step-to-step TV, and non-finite fraction of interval widths."""
    w = np.asarray(hi, dtype=float) - np.asarray(lo, dtype=float)
    finite = np.isfinite(w)
    w_fin = w[finite]
    both_fin = finite[:-1] & finite[1:]
    diffs = np.abs(w[1:][both_fin] - w[:-1][both_fin])
    return {
        "width_std": float(np.std(w_fin)) if len(w_fin) > 0 else float("nan"),
        "width_tv": float(np.mean(diffs)) if len(diffs) > 0 else float("nan"),
        "frac_infinite": float(np.mean(~finite)) if len(w) > 0 else float("nan"),
    }


def capped_widths(lo, hi, cal_scores=None, cap=None):
    """Interval widths with non-finite entries replaced by `cap` (default: 2 * max(cal_scores))."""
    w = np.asarray(hi, dtype=float) - np.asarray(lo, dtype=float)
    if cap is None:
        if cal_scores is None:
            raise ValueError("Provide cal_scores or cap")
        cap = 2.0 * float(np.max(cal_scores))
    cap_arr = np.broadcast_to(np.asarray(cap, dtype=float), w.shape)
    return np.where(np.isfinite(w), w, cap_arr)


def mean_width_capped(lo, hi, cal_scores=None, cap=None):
    """Mean interval width after capping non-finite widths."""
    return float(np.mean(capped_widths(lo, hi, cal_scores, cap=cap)))


def finite_coverage(y, lo, hi):
    """Coverage computed only over steps with finite interval widths; NaN if none."""
    y = np.asarray(y, dtype=float)
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    finite = np.isfinite(hi - lo)
    if not np.any(finite):
        return float("nan")
    return float(np.mean((y[finite] >= lo[finite]) & (y[finite] <= hi[finite])))


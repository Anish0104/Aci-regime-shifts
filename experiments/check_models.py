"""Quick end-to-end check for forecasters, CQR, oracle, and instability metrics.

Run from the repo root:
    python -m experiments.check_models
"""
import numpy as np

from data.synthetic import generate_ar1
from data.splits import chronological_split, make_windows
from models.lstm import LSTMForecaster
from models.gru import GRUForecaster
from models.mlp import MLPForecaster
from models.lstm_cqr import LSTMQuantileForecaster
from conformal.split import split_conformal
from conformal.aci import aci
from conformal.oracle import oracle_split
from conformal.cqr import cqr_scores, split_cqr, aci_cqr
from metrics.coverage import (
    hits,
    rolling_coverage,
    recovery_time,
    recovery_time_from_trough,
    mean_width,
    width_instability,
    mean_width_capped,
    finite_coverage,
)

L, ALPHA, GAMMA, WINDOW, SEED = 24, 0.1, 0.05, 100, 0


def evaluate(lo, hi, y_te, shift, cal_scores, cap=None):
    """Compute post-shift coverage, recovery, and width metrics for one run."""
    h = hits(y_te, lo, hi)
    rc = rolling_coverage(h, WINDOW)
    instab = width_instability(lo[shift:], hi[shift:])
    return dict(
        post_cov=float(h[shift:].mean()),
        rt=recovery_time(rc, shift),
        rt_trough=recovery_time_from_trough(rc, shift),
        width=mean_width(lo[shift:], hi[shift:]),
        width_std=instab["width_std"],
        width_tv=instab["width_tv"],
        frac_inf=instab["frac_infinite"],
        w_cap=mean_width_capped(lo[shift:], hi[shift:], cal_scores, cap=cap),
        fin_cov=finite_coverage(y_te[shift:], lo[shift:], hi[shift:]),
    )


def main():
    series, shift_at = generate_ar1(severity=2.0, seed=SEED)
    a, b = chronological_split(len(series))
    X, y = make_windows(series, L)
    target_idx = np.arange(L, len(series))
    tr, ca, te = target_idx < a, (target_idx >= a) & (target_idx < b), target_idx >= b
    y_te = y[te]
    shift = shift_at - b

    rows = []
    for name, cls in [("LSTM", LSTMForecaster), ("GRU", GRUForecaster), ("MLP", MLPForecaster)]:
        model = cls(seed=SEED).fit(X[tr], y[tr])
        cal = np.abs(y[ca] - model.predict(X[ca]))
        preds = model.predict(X[te])
        for method, (lo, hi) in [
            ("Split CP", split_conformal(preds, cal, ALPHA)),
            (f"ACI g={GAMMA}", aci(preds, y_te, cal, ALPHA, GAMMA)[:2]),
            ("Oracle", oracle_split(preds, y_te, cal, shift, ALPHA)),
        ]:
            rows.append((name, method, evaluate(lo, hi, y_te, shift, cal)))

    cqr_model = LSTMQuantileForecaster(seed=SEED).fit(X[tr], y[tr])
    q_lo_ca, q_hi_ca = cqr_model.predict_interval(X[ca])
    cal_cqr = cqr_scores(q_lo_ca, q_hi_ca, y[ca])
    q_lo_te, q_hi_te = cqr_model.predict_interval(X[te])
    cqr_cap = (q_hi_te[shift:] - q_lo_te[shift:]) + 2.0 * float(np.max(cal_cqr))
    for method, (lo, hi) in [
        ("Split CQR", split_cqr(q_lo_te, q_hi_te, cal_cqr, ALPHA)),
        (f"ACI CQR g={GAMMA}", aci_cqr(q_lo_te, q_hi_te, y_te, cal_cqr, ALPHA, GAMMA)[:2]),
    ]:
        rows.append(("LSTM-CQR", method, evaluate(lo, hi, y_te, shift, cal_cqr, cap=cqr_cap)))

    header = (
        f"{'model':10s}{'method':15s}{'post_cov':>10s}{'rec_time':>10s}"
        f"{'rec_trough':>12s}{'width':>8s}{'w_std':>8s}{'w_tv':>8s}{'f_inf':>8s}"
        f"{'w_cap':>8s}{'fin_cov':>9s}"
    )
    print(header)
    print("-" * len(header))
    for model_name, method_name, m in rows:
        rt_s = "-" if m["rt"] is None else str(m["rt"])
        rtt_s = "-" if m["rt_trough"] is None else str(m["rt_trough"])
        print(
            f"{model_name:10s}{method_name:15s}{m['post_cov']:10.3f}{rt_s:>10s}"
            f"{rtt_s:>12s}{m['width']:8.2f}{m['width_std']:8.2f}"
            f"{m['width_tv']:8.2f}{m['frac_inf']:8.3f}"
            f"{m['w_cap']:8.2f}{m['fin_cov']:9.3f}"
        )


if __name__ == "__main__":
    main()

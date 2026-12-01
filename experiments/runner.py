"""Run the experiment grid and save one JSON per run.

From the repo root:
    python -m experiments.runner                 # everything in the grid
    python -m experiments.runner --quick         # seed 0 only, for testing
    python -m experiments.runner --datasets ar1 --models lstm gru

Each run trains the model once on its (dataset, shift, severity, seed), then evaluates the
conformal methods on those same predictions:
    point models (lstm, gru, mlp, chronos)  Split CP, ACI at every gamma, post-shift Oracle
    cqr                                     Split CQR, ACI CQR at every gamma
Results go to results/runs/{run_id}.json; runs whose JSON already exists (with the current
schema) are skipped, so a crashed sweep resumes where it stopped (--force reruns them). A run
that raises is reported and skipped, and the sweep exits non-zero at the end.
"""
import argparse
import functools
import json
import math
import os
import random
import sys
import time
import traceback
from datetime import datetime, timezone

import numpy as np
import torch

from data.synthetic import generate_ar1
from data.uci import load_uci
from data.entsoe import load_entsoe
from data.shifts import inject_shift
from data.splits import chronological_split, make_windows
from models.lstm import LSTMForecaster
from models.gru import GRUForecaster
from models.mlp import MLPForecaster
from models.lstm_cqr import LSTMQuantileForecaster
from models.chronos import CONTEXT_LENGTH, load_cached
from conformal.split import split_conformal
from conformal.aci import aci
from conformal.oracle import oracle_split
from conformal.cqr import cqr_scores, split_cqr, aci_cqr
from metrics.coverage import (hits, rolling_coverage, recovery_time, recovery_time_from_trough,
                              longest_miss_streak, mean_width, mean_width_capped,
                              finite_coverage, width_instability)
from experiments.configs import expand_grid, n_experiments

RUNS_DIR = "results/runs"
SCHEMA_VERSION = 2      # v2 adds the infinite-width metrics, trough recovery and the oracle

# name -> factory(seed) returning an object with .fit(X, y) and .predict(X)
MODELS = {"lstm": lambda seed: LSTMForecaster(seed=seed),
          "gru": lambda seed: GRUForecaster(seed=seed),
          "mlp": lambda seed: MLPForecaster(seed=seed)}
# interval model: .fit(X, y) and .predict_interval(X) -> (q_lo, q_hi)
CQR_MODELS = {"cqr": lambda seed: LSTMQuantileForecaster(seed=seed)}
KNOWN_MODELS = [*MODELS, *CQR_MODELS, "chronos"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@functools.lru_cache(maxsize=1)
def _uci_base():
    # load_uci_with_shift = load_uci + inject_shift; load_uci re-parses the raw file on
    # every call, so load it once per process and inject per run.
    return load_uci()


@functools.lru_cache(maxsize=1)
def _entsoe_base():
    return load_entsoe()


def load_series(cfg):
    """Return (series, shift_at) for a config."""
    if cfg["dataset"] == "ar1":
        return generate_ar1(cfg["n"], cfg["phi"], shift_type=cfg["shift_type"], speed=cfg["speed"],
                            severity=cfg["severity"], seed=cfg["seed"])
    if cfg["dataset"] == "uci":
        return inject_shift(_uci_base(), cfg["shift_type"], cfg["speed"], cfg["severity"],
                            seed=cfg["seed"])
    if cfg["dataset"] == "entsoe":
        return _entsoe_base()
    raise ValueError(f"unknown dataset {cfg['dataset']!r}")


def _num(x):
    """JSON-safe float: NaN/inf become None."""
    x = float(x)
    return x if math.isfinite(x) else None


def score(lo, hi, y, shift, window, cal=None, cap=None):
    """Metrics measured after the shift.

    `width` is the old finite-only mean (it hides infinite intervals); `width_capped` replaces
    each infinite width by `cap` (default 2 * max(cal)); `frac_infinite` says how often that
    happened; `finite_coverage` is coverage over the finite steps only.
    """
    h = hits(y, lo, hi)
    rc = rolling_coverage(h, window)
    rt, rtt = recovery_time(rc, shift), recovery_time_from_trough(rc, shift)
    post_lo, post_hi = lo[shift:], hi[shift:]
    inst = width_instability(post_lo, post_hi)
    return dict(post_cov=float(h[shift:].mean()),
                recovery=None if rt is None else int(rt),          # None = never recovered
                recovery_trough=None if rtt is None else int(rtt),
                streak=int(longest_miss_streak(h[shift:])),
                width=_num(mean_width(post_lo, post_hi)),
                width_capped=_num(mean_width_capped(post_lo, post_hi, cal, cap=cap)),
                finite_coverage=_num(finite_coverage(y[shift:], post_lo, post_hi)),
                frac_infinite=_num(inst["frac_infinite"]),
                width_std=_num(inst["width_std"]),
                width_tv=_num(inst["width_tv"]))


def _windows(cfg, series, a, b):
    """Chronological train / calibration / test windows (never shuffled)."""
    X, y = make_windows(series, cfg["L"])
    idx = np.arange(cfg["L"], len(series))                   # time index each row predicts
    return X, y, idx < a, (idx >= a) & (idx < b), idx >= b


def _point_methods(cfg, series, a, b, shift):
    """Split CP, ACI per gamma and the oracle for a point forecaster. Returns (metrics, y_te)."""
    if cfg["model"] == "chronos":
        cached = load_cached(cfg["run_id"], series, a)       # forecasts for targets a, a+1, ...
        cal = np.abs(series[a:b] - cached[:b - a])
        preds, y_te = cached[b - a:], series[b:]
    else:
        X, y, tr, ca, te = _windows(cfg, series, a, b)
        model = MODELS[cfg["model"]](cfg["seed"]).fit(X[tr], y[tr])
        cal = np.abs(y[ca] - model.predict(X[ca]))
        preds, y_te = model.predict(X[te]), y[te]

    alpha, w = cfg["alpha"], cfg["window"]
    ev = lambda lo, hi: score(lo, hi, y_te, shift, w, cal=cal)
    metrics = [dict(method="Split CP", gamma=0.0, **ev(*split_conformal(preds, cal, alpha)))]
    for g in cfg["gammas"]:
        lo, hi, _ = aci(preds, y_te, cal, alpha, g)
        metrics.append(dict(method="ACI", gamma=g, **ev(lo, hi)))
    metrics.append(dict(method="Oracle", gamma=0.0, **ev(*oracle_split(preds, y_te, cal, shift, alpha))))
    return metrics, y_te


def _cqr_methods(cfg, series, a, b, shift):
    """Split CQR and ACI-on-CQR per gamma. Returns (metrics, y_te)."""
    X, y, tr, ca, te = _windows(cfg, series, a, b)
    model = CQR_MODELS[cfg["model"]](cfg["seed"]).fit(X[tr], y[tr])
    q_lo_ca, q_hi_ca = model.predict_interval(X[ca])
    cal = cqr_scores(q_lo_ca, q_hi_ca, y[ca])
    q_lo, q_hi = model.predict_interval(X[te])
    y_te = y[te]
    # infinite widths are capped at the model's own interval width + 2 * max calibration score
    cap = (q_hi[shift:] - q_lo[shift:]) + 2.0 * float(np.max(cal))

    alpha, w = cfg["alpha"], cfg["window"]
    ev = lambda lo, hi: score(lo, hi, y_te, shift, w, cap=cap)
    metrics = [dict(method="Split CQR", gamma=0.0, **ev(*split_cqr(q_lo, q_hi, cal, alpha)))]
    for g in cfg["gammas"]:
        lo, hi, _ = aci_cqr(q_lo, q_hi, y_te, cal, alpha, g)
        metrics.append(dict(method="ACI CQR", gamma=g, **ev(lo, hi)))
    return metrics, y_te


def run_one(cfg):
    """Train once, then evaluate every conformal method. Returns the run record."""
    t0 = time.time()
    set_seed(cfg["seed"])
    series, shift_at = load_series(cfg)
    a, b = chronological_split(len(series))
    shift = shift_at - b
    if cfg["model"] == "chronos":
        cfg = {**cfg, "L": CONTEXT_LENGTH}
    if cfg["model"] in CQR_MODELS:
        metrics, y_te = _cqr_methods(cfg, series, a, b, shift)
    elif cfg["model"] in MODELS or cfg["model"] == "chronos":
        metrics, y_te = _point_methods(cfg, series, a, b, shift)
    else:
        raise ValueError(f"unknown model {cfg['model']!r}")

    return dict(schema=SCHEMA_VERSION, run_id=cfg["run_id"], config=cfg, shift_in_test=int(shift),
                n_test=int(len(y_te)), metrics=metrics, runtime_sec=round(time.time() - t0, 2),
                timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"))


def is_done(path):
    """Done = JSON exists, parses and has the current schema (older runs lack the new metrics)."""
    try:
        with open(path) as f:
            return json.load(f).get("schema") == SCHEMA_VERSION
    except (OSError, ValueError):
        return False


def save(record, out_dir):
    path = os.path.join(out_dir, f"{record['run_id']}.json")
    tmp = path + ".tmp"
    with open(tmp, "w") as f:                                # write-then-rename: no partial JSON
        json.dump(record, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="seed 0 only")
    ap.add_argument("--datasets", nargs="+", choices=["ar1", "uci", "entsoe"],
                    help="subset of datasets, e.g. ar1")
    ap.add_argument("--models", nargs="+", choices=KNOWN_MODELS, help="subset of models, e.g. lstm")
    ap.add_argument("--out", default=RUNS_DIR, help="output directory (default %(default)s)")
    ap.add_argument("--force", action="store_true", help="rerun runs that already have a JSON")
    args = ap.parse_args()

    grid = {}
    if args.datasets:
        grid["dataset"] = args.datasets
    if args.models:
        grid["model"] = args.models
    configs = expand_grid(quick=args.quick, grid=grid)
    os.makedirs(args.out, exist_ok=True)

    todo = [c for c in configs
            if args.force or not is_done(os.path.join(args.out, f"{c['run_id']}.json"))]
    print(f"{len(configs)} runs ({n_experiments(configs)} experiments); "
          f"{len(configs) - len(todo)} already done, {len(todo)} to run")

    t0, failed = time.time(), []
    for i, cfg in enumerate(todo, 1):
        try:
            rec = run_one(cfg)
            save(rec, args.out)
        except Exception as e:                               # keep an overnight sweep going
            failed.append((cfg["run_id"], f"{type(e).__name__}: {e}"))
            print(f"[{i}/{len(todo)}] {cfg['run_id']}  FAILED", file=sys.stderr)
            traceback.print_exc()
            continue
        elapsed = time.time() - t0
        eta = elapsed / i * (len(todo) - i)
        print(f"[{i}/{len(todo)}] {cfg['run_id']}  {rec['runtime_sec']:.0f}s  "
              f"elapsed {elapsed / 60:.1f}m, eta {eta / 60:.1f}m", flush=True)

    if failed:
        print(f"\n{len(failed)} run(s) FAILED (rerun to retry them):", file=sys.stderr)
        for run_id, msg in failed:
            print(f"  {run_id}: {msg}", file=sys.stderr)
        sys.exit(1)
    print("done")


if __name__ == "__main__":
    main()

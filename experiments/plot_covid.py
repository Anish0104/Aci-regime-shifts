"""Over-time view of the observed COVID-19 lockdown shift (ENTSO-E Italy).

From the repo root (needs the ENTSO-E download in data/raw/, same as the runner):
    python -m experiments.plot_covid

Trains the LSTM on the first 60% of the Italian load series for seeds 0-4 (same split,
window and settings as experiments/runner.py), then follows Split CP and ACI through the
test segment around the March 9, 2020 lockdown. Writes:
    results/figures/full/covid_over_time.png
    results/tables/covid_over_time.csv     (per-step means over seeds, for re-plotting)
"""
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from conformal.aci import aci
from conformal.split import split_conformal
from metrics.coverage import hits, rolling_coverage
from experiments.runner import MODELS, _windows, load_series, set_seed
from data.splits import chronological_split

SEEDS = [0, 1, 2, 3, 4]
GAMMAS = [0.01, 0.05]
ALPHA, L, WINDOW = 0.1, 24, 100
START = pd.Timestamp("2019-01-01 00:00", tz="UTC")     # first hour of the ENTSO-E study window
FIG = "results/figures/full/covid_over_time.png"
CSV = "results/tables/covid_over_time.csv"

# Colors checked for color-vision-deficiency separation; every series also has a legend entry.
COLORS = {"Split CP": "#eb6834", "ACI γ=0.01": "#5b9be0", "ACI γ=0.05": "#1c58a3"}
INK, INK2, GRID, SHIFT = "#1a1a19", "#52514e", "#e3e2de", "#c0272d"


def run_seed(seed, series, a, b):
    set_seed(seed)
    cfg = dict(dataset="entsoe", L=L)
    X, y, tr, ca, te = _windows(cfg, series, a, b)
    model = MODELS["lstm"](seed).fit(X[tr], y[tr])
    cal = np.abs(y[ca] - model.predict(X[ca]))
    preds, y_te = model.predict(X[te]), y[te]
    cap = 2.0 * float(np.max(cal))
    out = {"pred": preds, "y": y_te}
    lo, hi = split_conformal(preds, cal, ALPHA)
    out["Split CP"] = (lo, hi)
    for g in GAMMAS:
        lo, hi, _ = aci(preds, y_te, cal, ALPHA, g)
        out[f"ACI γ={g}"] = (lo, hi)
    return out, cap


def main():
    os.makedirs(os.path.dirname(FIG), exist_ok=True)
    os.makedirs(os.path.dirname(CSV), exist_ok=True)
    series, shift_at = load_series({"dataset": "entsoe"})
    a, b = chronological_split(len(series))
    shift = shift_at - b

    cov, width, infinite, preds = {k: [] for k in COLORS}, {k: [] for k in COLORS}, {k: [] for k in COLORS}, []
    for seed in SEEDS:
        out, cap = run_seed(seed, series, a, b)
        preds.append(out["pred"])
        for k in COLORS:
            lo, hi = out[k]
            w = hi - lo
            fin = np.isfinite(w)
            cov[k].append(rolling_coverage(hits(out["y"], lo, hi), WINDOW))
            width[k].append(np.where(fin, w, cap))          # capped: infinite -> 2 x max cal score
            infinite[k].append(~fin)
        print(f"seed {seed} done")
    y_te = out["y"]

    t = START + pd.to_timedelta(np.arange(b, b + len(y_te)), unit="h")
    lockdown = START + pd.Timedelta(hours=int(shift_at))
    df = pd.DataFrame({"time_utc": t, "load_mw": y_te, "lstm_pred_mean": np.mean(preds, axis=0)})
    for k in COLORS:
        tag = k.replace("γ=", "g").replace(" ", "_").lower()
        with warnings.catch_warnings():                      # first WINDOW-1 steps are all NaN
            warnings.simplefilter("ignore", RuntimeWarning)
            df[f"{tag}_rolling_cov"] = np.nanmean(cov[k], axis=0)
        df[f"{tag}_width_capped"] = np.mean(width[k], axis=0)
        df[f"{tag}_frac_infinite"] = np.mean(infinite[k], axis=0)
    df.to_csv(CSV, index=False)

    plt.rcParams.update({
        "font.size": 12, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.labelsize": 12,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK2,
        "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True})
    fig, ax = plt.subplots(3, 1, figsize=(12, 10), sharex=True,
                           gridspec_kw=dict(height_ratios=[1.1, 1.3, 1.0]))

    daily = df.set_index("time_utc")["load_mw"].resample("D").mean()
    ax[0].plot(df.time_utc, df.load_mw / 1000, color="#b9b8b3", lw=0.6, label="hourly load")
    ax[0].plot(daily.index, daily / 1000, color=INK, lw=2, label="daily mean")
    ax[0].set_ylabel("Italian load (GW)")
    ax[0].set_title("Italian electricity load around the March 2020 COVID-19 lockdown")
    ax[0].legend(loc="lower left", frameon=False)

    for k, c in COLORS.items():
        ax[1].plot(df.time_utc, df[f"{k.replace('γ=', 'g').replace(' ', '_').lower()}_rolling_cov"],
                   color=c, lw=2, label=k)
    ax[1].axhline(1 - ALPHA, color=INK, ls="--", lw=1.2)
    ax[1].text(df.time_utc.iloc[0], 1 - ALPHA + 0.01, "target 0.90", ha="left", va="bottom", fontsize=10)
    lowest = np.nanmin([df[c].min() for c in df.columns if c.endswith("_rolling_cov")])
    ax[1].set_ylim(min(0.5, np.floor(lowest * 10) / 10), 1.02)
    ax[1].set_ylabel(f"rolling coverage\n(window {WINDOW} h)")
    ax[1].set_title("LSTM forecaster: coverage after the lockdown (mean over 5 seeds)")


    for k, c in COLORS.items():
        tag = k.replace("γ=", "g").replace(" ", "_").lower()
        w = df.set_index("time_utc")[f"{tag}_width_capped"].resample("D").mean()
        ax[2].plot(w.index, w / 1000, color=c, lw=2, label=k)
    ax[2].set_ylabel("interval width (GW,\ndaily mean, capped)")
    ax[2].set_title("Interval width: ACI widens after the lockdown, Split CP cannot")
    handles, labels = ax[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.025))

    for a_ in ax:
        a_.axvline(lockdown, color=SHIFT, lw=1.5)
    ax[0].text(lockdown, ax[0].get_ylim()[1], " lockdown (Mar 9, 2020)", color=SHIFT, va="top", fontsize=10)
    ax[2].xaxis.set_major_locator(mdates.MonthLocator())
    ax[2].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.text(0.5, 0.0, "Infinite ACI intervals are capped at 2 x the largest calibration score, a lower "
             "bound on their true width.", ha="center", fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIG, dpi=160, bbox_inches="tight", facecolor="white")
    print("saved", FIG, "and", CSV)


if __name__ == "__main__":
    main()

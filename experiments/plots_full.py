"""Figures from the full sweep (results/summary.csv).

Run from the repo root:
    python -m experiments.plots_full

Writes four PNGs to results/figures/full/. Every point is a mean over the shift conditions
of a dataset (ar1 and uci: 2 types x 2 speeds x 2 severities; entsoe: the one observed
lockdown), after averaging over the 5 seeds. The midpoint figures from experiments/plots.py
are left untouched.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.plots import GAMMA_COLORS, SPLIT_COLOR, INK, INK2   # also applies the shared style

SUMMARY = "results/summary.csv"
FIG_DIR = "results/figures/full"
ALPHA = 0.1
DATASETS = ["ar1", "uci", "entsoe"]
DATASET_TITLES = {"ar1": "Synthetic AR(1)", "uci": "UCI electricity", "entsoe": "ENTSO-E Italy (COVID lockdown)"}
GAMMAS = [0.001, 0.005, 0.01, 0.05, 0.1]
POINT_MODELS = ["lstm", "gru", "mlp", "chronos"]          # models that have a post-shift oracle

# One color and marker per model, the same in every figure (identity is never color-alone).
MODELS = ["lstm", "gru", "mlp", "cqr", "chronos"]
MODEL_STYLE = {"lstm": ("#6250d6", "o", "LSTM"), "gru": ("#1baf7a", "s", "GRU"),
               "mlp": ("#eda100", "^", "MLP"), "cqr": ("#e87ba4", "D", "LSTM-CQR"),
               "chronos": ("#008300", "v", "Chronos")}
COND = ["dataset", "shift_type", "speed", "severity"]


def load():
    s = pd.read_csv(SUMMARY)
    s["is_aci"] = s["method"].isin(["ACI", "ACI CQR"])
    s["is_split"] = s["method"].isin(["Split CP", "Split CQR"])
    # Post-shift oracle width per condition, averaged over the point models, used to put
    # widths of every model and dataset on one scale.
    oracle = (s[s.method == "Oracle"].groupby(COND)["width_mean"].mean().rename("oracle_width"))
    s = s.join(oracle, on=COND)
    s["width_rel"] = s["width_mean"] / s["oracle_width"]
    s["width_capped_rel"] = s["width_capped_mean"] / s["oracle_width"]
    s["cap_inflation"] = s["width_capped_mean"] / s["width_mean"]
    return s


def _by(s, keys, cols):
    """Mean over conditions (and seeds) of `cols`, per `keys`."""
    return s.groupby(keys)[cols].mean().reset_index()


CAP_NOTE = ("Infinite intervals are capped at 2 × the largest calibration score, which does not grow with the shift, "
            "so capped widths are a lower bound on the true cost (a width below the oracle can still be 'cheating').")


def _note(fig, y=0.005):
    fig.text(0.5, y, CAP_NOTE, ha="center", va="bottom", fontsize=9.5, color=INK2, wrap=True)


def _row(figsize, **kw):
    fig, axes = plt.subplots(1, 3, figsize=figsize, **kw)
    return fig, dict(zip(DATASETS, axes))


def _model_legend(fig, y=0.0):
    handles = [plt.Line2D([], [], color=c, marker=m, lw=2, ms=7, label=n)
               for c, m, n in (MODEL_STYLE[k] for k in MODELS)]
    fig.legend(handles=handles, loc="lower center", ncol=len(MODELS), frameon=False,
               bbox_to_anchor=(0.5, y))


def coverage(s):
    """Post-shift coverage of Split vs ACI at each gamma, one line per model."""
    fig, axes = _row((16, 5.2), sharey=True)
    labels = ["Split"] + [f"γ={g}" for g in GAMMAS]
    x = np.arange(len(labels))
    for ds, ax in axes.items():
        d = s[s.dataset == ds]
        for m in MODELS:
            col, mk, name = MODEL_STYLE[m]
            dm = d[d.model == m]
            split = dm[dm.is_split].post_cov_mean.mean()
            aci = _by(dm[dm.is_aci], "gamma", ["post_cov_mean"]).set_index("gamma").post_cov_mean
            ax.plot(x, [split, *aci.reindex(GAMMAS)], color=col, marker=mk, ms=7, lw=1.8, alpha=0.9)
        ax.axhline(1 - ALPHA, color=INK, ls="--", lw=1.3)
        ax.set_xticks(x, labels, rotation=30, ha="right")
        ax.set_ylim(0.3, 1.0)
        ax.set_title(DATASET_TITLES[ds], fontsize=13)
    axes["ar1"].set_ylabel("post-shift coverage")
    axes["ar1"].text(len(labels) - 1, 1 - ALPHA + 0.012, "target 0.90", ha="right", fontsize=10.5)
    fig.suptitle("Post-shift coverage: ACI reaches the target, Split conformal does not",
                 fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    _model_legend(fig)
    return fig


def infinite_intervals(s):
    """How often ACI emits an infinite interval, and how much that hides in the mean width."""
    aci = s[s.is_aci]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharex=True)
    for j, ds in enumerate(DATASETS):
        d = aci[aci.dataset == ds]
        for i, (col, ylabel) in enumerate([("frac_infinite_mean", "share of post-shift steps\nwith an infinite interval"),
                                           ("cap_inflation", "capped width ÷ finite-only width")]):
            ax = axes[i, j]
            for m in MODELS:
                c, mk, _ = MODEL_STYLE[m]
                r = _by(d[d.model == m], "gamma", [col])
                ax.plot(r.gamma, r[col], color=c, marker=mk, ms=7, lw=1.8)
            ax.set_xscale("log")
            ax.set_xticks(GAMMAS, [str(g) for g in GAMMAS])
            ax.minorticks_off()
            if i == 0:
                ax.set_title(DATASET_TITLES[ds], fontsize=13)
                ax.set_ylim(0, 0.62)
            else:
                ax.axhline(1.0, color=INK2, ls=":", lw=1)
                ax.set_xlabel("ACI γ")
            if j == 0:
                ax.set_ylabel(ylabel)
    fig.suptitle("Fast γ buys coverage with infinite intervals; the finite-only width hides the cost",
                 fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    _model_legend(fig, y=0.035)
    _note(fig)
    return fig


def tradeoff(s):
    """Recovery from the coverage trough vs width relative to the oracle, finite-only vs capped."""
    aci = s[s.is_aci]
    fig, axes = _row((16, 5.4))
    placed = {}
    for ds, ax in axes.items():
        r = _by(aci[aci.dataset == ds], "gamma", ["width_rel", "width_capped_rel", "recovery_trough_mean"])
        r = r.set_index("gamma").reindex(GAMMAS)
        for k, (g, row) in enumerate(r.iterrows()):
            col = GAMMA_COLORS[g]
            ax.annotate("", (row.width_capped_rel, row.recovery_trough_mean),
                        (row.width_rel, row.recovery_trough_mean),
                        arrowprops=dict(arrowstyle="->", color=col, lw=1.5, alpha=0.8), zorder=2)
            ax.scatter(row.width_rel, row.recovery_trough_mean, s=70, facecolor="white",
                       edgecolor=col, linewidth=2, zorder=3)
            ax.scatter(row.width_capped_rel, row.recovery_trough_mean, s=85, color=col,
                       edgecolor="white", linewidth=1.5, zorder=4)
            placed.setdefault(ds, []).append((g, row.width_capped_rel, row.recovery_trough_mean))
        ax.axvline(1.0, color=INK2, ls=":", lw=1.2)
        ax.margins(x=0.15, y=0.18)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("post-shift width ÷ oracle width")
        ax.set_title(DATASET_TITLES[ds], fontsize=13)
    axes["ar1"].set_ylabel("recovery time from trough (steps)")
    axes["ar1"].text(1.0, 0.97, " oracle", color=INK2, fontsize=10, va="top",
                     transform=axes["ar1"].get_xaxis_transform())
    fig.suptitle("Recovery speed vs width cost: hollow = finite steps only, filled = infinite steps capped "
                 "(mean over models and conditions)", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    _note(fig)
    # gamma labels right of the filled points, pushed apart vertically where points cluster
    gap = 17                                                  # minimum label spacing in pixels
    for ds, ax in axes.items():
        pts = sorted(placed[ds], key=lambda p: ax.transData.transform((p[1], p[2]))[1])
        ys = []
        for g, x, y in pts:
            py = ax.transData.transform((x, y))[1]
            ys.append(max(py, ys[-1] + gap) if ys else py)
        for (g, x, y), ly in zip(pts, ys):
            dy = (ly - ax.transData.transform((x, y))[1]) * 72 / fig.dpi
            ax.annotate(f"γ={g}", (x, y), textcoords="offset points", xytext=(11, dy - 4),
                        fontsize=10.5, zorder=5,
                        arrowprops=dict(arrowstyle="-", color="0.6", lw=0.8, shrinkA=0, shrinkB=5)
                        if abs(dy) > 6 else None)
    return fig


def model_comparison(s):
    """ACI at gamma=0.05: width cost and recovery per model."""
    d = s[s.is_aci & (s.gamma == 0.05)]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    x = np.arange(len(MODELS))
    for j, ds in enumerate(DATASETS):
        r = _by(d[d.dataset == ds], "model", ["width_capped_rel", "recovery_trough_mean"]).set_index("model")
        for i, (col, ylabel) in enumerate([("width_capped_rel", "capped width ÷ oracle width"),
                                           ("recovery_trough_mean", "recovery time from trough (steps)")]):
            ax = axes[i, j]
            vals = [r.loc[m, col] for m in MODELS]
            ax.bar(x, vals, color=[MODEL_STYLE[m][0] for m in MODELS], width=0.7)
            for xi, v in zip(x, vals):
                ax.text(xi, v, f"{v:.2f}" if i == 0 else f"{v:.0f}", ha="center", va="bottom", fontsize=10.5)
            ax.set_xticks(x, [MODEL_STYLE[m][2] for m in MODELS])
            ax.grid(axis="x", visible=False)
            ax.margins(y=0.15)
            if i == 0:
                ax.set_title(DATASET_TITLES[ds], fontsize=13)
                ax.axhline(1.0, color=INK2, ls=":", lw=1.2)
            if j == 0:
                ax.set_ylabel(ylabel)
    fig.suptitle("Model comparison at ACI γ=0.05 (mean over shift conditions)", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    _note(fig)
    return fig


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    s = load()
    for name, fn in [("coverage", coverage), ("infinite_intervals", infinite_intervals),
                     ("tradeoff_capped", tradeoff), ("model_comparison", model_comparison)]:
        path = f"{FIG_DIR}/{name}.png"
        fn(s).savefig(path, bbox_inches="tight", facecolor="white")
        print("saved", path)


if __name__ == "__main__":
    main()

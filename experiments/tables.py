"""Build every results table for the final report from results/summary.csv.

From the repo root:
    python -m experiments.tables

The .tex tables need \\usepackage{booktabs,graphicx} and are scaled to \\linewidth.

Writes to results/tables/:
    t1_main_lstm.{csv,tex}          LSTM: Split CP vs ACI (every gamma) vs Oracle, per dataset
    t2_gamma_all_models.{csv,tex}   gamma effect averaged over the four point forecasters
    t3_models.{csv,tex}             forecaster comparison (Split CP and ACI at gamma = 0.05)
    t4_shift_types.{csv,tex}        LSTM results by shift type, speed and severity (AR(1), UCI)
    t5_cqr.{csv,tex}                residual-score LSTM vs conformalized quantile regression
    t6_entsoe.{csv,tex}             ENTSO-E (observed COVID lockdown), every model and method
    a1_full_lstm.csv                appendix: every LSTM row of summary.csv with oracle ratios
    key_numbers.md                  headline numbers quoted in the report and slides

Conventions
- Every number is a mean over 5 seeds. Rows that pool several shift conditions average the
  per-condition means (each condition weighted equally).
- Recovery is measured from the post-shift coverage trough: steps until rolling coverage
  (window 100) stays >= 0.88 for 50 steps. It is averaged over runs that recovered;
  "unrec." counts runs that never did.
- Width ratios divide by the post-shift oracle width of the same dataset, model, condition
  and seed set. "finite" ratios skip infinite intervals; "capped" ratios replace each infinite
  width by 2 x the largest calibration score, which does not grow with the shift, so capped
  ratios are a lower bound on the true cost. The CQR model has no oracle of its own; its
  ratios use the LSTM oracle for the same series.
"""
import os

import numpy as np
import pandas as pd

SUMMARY = "results/summary.csv"
OUT = "results/tables"
GAMMAS = [0.001, 0.005, 0.01, 0.05, 0.1]
DATASETS = ["ar1", "uci", "entsoe"]
DNAME = {"ar1": "Synthetic AR(1)", "uci": "UCI electricity", "entsoe": "ENTSO-E Italy (COVID)"}
MODELS = ["lstm", "gru", "mlp", "cqr", "chronos"]
MNAME = {"lstm": "LSTM", "gru": "GRU", "mlp": "MLP", "cqr": "LSTM-CQR", "chronos": "Chronos"}
POINT = ["lstm", "gru", "mlp", "chronos"]
COND = ["shift_type", "speed", "severity"]


# ----------------------------------------------------------------------------- loading
def load():
    d = pd.read_csv(SUMMARY)
    d["method"] = d["method"].replace({"Split CQR": "Split CP", "ACI CQR": "ACI"})
    d["is_cqr"] = d["model"] == "cqr"
    # oracle widths per (dataset, model, condition); CQR borrows the LSTM oracle
    orc = d[d.method == "Oracle"][["dataset", "model", *COND, "width_mean", "width_capped_mean"]]
    orc = orc.rename(columns={"width_mean": "oracle_w", "width_capped_mean": "oracle_wc"})
    lstm_orc = orc[orc.model == "lstm"].assign(model="cqr")
    orc = pd.concat([orc, lstm_orc], ignore_index=True)
    d = d.merge(orc, on=["dataset", "model", *COND], how="left")
    d["ratio_finite"] = d["width_mean"] / d["oracle_w"]
    d["ratio_capped"] = d["width_capped_mean"] / d["oracle_wc"]
    # shared reference: oracle width averaged over the four point forecasters, per condition
    # (same reference as experiments/plots_full.py), so widths are comparable across models
    shared = (d[(d.method == "Oracle") & d.model.isin(POINT)].groupby(["dataset", *COND])["width_mean"]
              .mean().rename("shared_oracle"))
    d = d.join(shared, on=["dataset", *COND])
    d["ratio_capped_shared"] = d["width_capped_mean"] / d["shared_oracle"]
    return d


def pool(df):
    """Average per-condition means; sum unrecovered runs."""
    rec = df["recovery_trough_mean"]
    return pd.Series(dict(
        coverage=df["post_cov_mean"].mean(),
        finite_cov=df["finite_cov_mean"].mean(),
        pct_inf=100 * df["frac_infinite_mean"].mean(),
        recovery=rec.mean() if rec.notna().any() else np.nan,
        unrec=int(df["n_unrecovered_trough"].sum()),
        runs=int(df["n_seeds"].sum()),
        ratio_finite=df["ratio_finite"].mean(),
        ratio_capped=df["ratio_capped"].mean(),
        ratio_capped_shared=df["ratio_capped_shared"].mean(),
        width_tv=df["width_tv_mean"].mean(),
        streak=df["streak_mean"].mean(),
    ))


def method_rows(df):
    """Rows in report order: Split CP, ACI per gamma, Oracle."""
    rows = [("Split CP", df[df.method == "Split CP"])]
    rows += [(f"ACI $\\gamma={g:g}$", df[(df.method == "ACI") & np.isclose(df.gamma, g)]) for g in GAMMAS]
    if (df.method == "Oracle").any():
        rows.append(("Oracle (reference)", df[df.method == "Oracle"]))
    return rows


# ----------------------------------------------------------------------------- formatting
def f_pct(x, nd=1):
    return "--" if pd.isna(x) else f"{100 * x:.{nd}f}"


def f_num(x, nd=0):
    return "--" if pd.isna(x) else f"{x:.{nd}f}"


def f_ratio(x):
    return "--" if pd.isna(x) else f"{x:.2f}"


def f_unrec(u, n):
    return f"{int(u)}/{int(n)}"


def latex(path, caption, label, header, rows, colspec, groups=None, notes=None, small=True):
    """Write a booktabs table. rows: list of lists of strings, or ("group", title) markers."""
    lines = ["\\begin{table}[t]", "\\centering"]
    if small:
        lines.append("\\small")
    lines += [f"\\caption{{{caption}}}", f"\\label{{{label}}}",
              "\\resizebox{\\linewidth}{!}{%", f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    ncol = len(header)
    first = True
    for r in rows:
        if isinstance(r, tuple) and r[0] == "group":
            if not first:
                lines.append("\\midrule")
            lines.append(f"\\multicolumn{{{ncol}}}{{l}}{{\\textit{{{r[1]}}}}} \\\\")
        else:
            lines.append(" & ".join(r) + " \\\\")
        first = False
    lines += ["\\bottomrule", "\\end{tabular}}"]
    if notes:
        lines.append(f"\\par\\vspace{{2pt}}{{\\footnotesize {notes}}}")
    lines.append("\\end{table}")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


METRIC_HEADER = ["Coverage (\\%)", "Finite cov. (\\%)", "Infinite (\\%)", "Recovery", "Unrec.",
                 "W/O finite", "W/O capped"]


def metric_cells(p):
    return [f_pct(p.coverage), f_pct(p.finite_cov), f_num(p.pct_inf, 1), f_num(p.recovery),
            f_unrec(p.unrec, p.runs), f_ratio(p.ratio_finite), f_ratio(p.ratio_capped)]


NOTE = ("Means over 5 seeds per condition, pooled over conditions. Coverage is post-shift (target 90\\%). "
        "Finite cov.\\ counts only steps with a finite interval. Infinite = share of post-shift steps "
        "with an infinite interval. Recovery = steps from the coverage trough until rolling coverage "
        "(window 100) stays $\\ge 0.88$ for 50 steps, averaged over recovered runs; Unrec.\\ = runs that never "
        "recovered. W/O = post-shift width divided by the post-shift oracle width; capped replaces "
        "infinite widths by $2\\times$ the largest calibration score (a lower bound on the true cost).")


# ----------------------------------------------------------------------------- tables
def t1_main(d):
    out, rows = [], []
    for ds in DATASETS:
        rows.append(("group", DNAME[ds]))
        x = d[(d.dataset == ds) & (d.model == "lstm")]
        for name, sub in method_rows(x):
            p = pool(sub)
            rows.append([name, *metric_cells(p)])
            out.append(dict(dataset=ds, method=name.replace("$\\gamma=", "gamma=").replace("$", ""), **p))
    latex(f"{OUT}/t1_main_lstm.tex",
          "Main results with the LSTM forecaster. Split conformal loses coverage after the shift and "
          "never recovers on injected shifts; ACI restores 90\\% coverage, recovering faster as $\\gamma$ grows, "
          "but a growing share of its post-shift intervals is infinite.",
          "tab:main", ["Method", *METRIC_HEADER], rows, "lrrrrrrr", notes=NOTE)
    pd.DataFrame(out).to_csv(f"{OUT}/t1_main_lstm.csv", index=False)


def t2_gamma(d):
    out, rows = [], []
    for ds in DATASETS:
        rows.append(("group", DNAME[ds]))
        x = d[(d.dataset == ds) & d.model.isin(POINT)]
        for name, sub in method_rows(x):
            p = pool(sub)
            rows.append([name, *metric_cells(p)])
            out.append(dict(dataset=ds, method=name.replace("$\\gamma=", "gamma=").replace("$", ""), **p))
    latex(f"{OUT}/t2_gamma_all_models.tex",
          "Effect of the ACI step size $\\gamma$, averaged over the four point forecasters "
          "(LSTM, GRU, MLP, Chronos). The pattern does not depend on the forecaster.",
          "tab:gamma", ["Method", *METRIC_HEADER], rows, "lrrrrrrr", notes=NOTE)
    pd.DataFrame(out).to_csv(f"{OUT}/t2_gamma_all_models.csv", index=False)


def t3_models(d, g=0.05):
    out, rows = [], []
    header = ["Forecaster", "Split cov. (\\%)", "ACI cov. (\\%)", "Finite cov. (\\%)", "Infinite (\\%)",
              "Recovery", "Unrec.", "W/O own", "W/O shared"]
    for ds in DATASETS:
        rows.append(("group", DNAME[ds]))
        for m in MODELS:
            x = d[(d.dataset == ds) & (d.model == m)]
            sp = pool(x[x.method == "Split CP"])
            ac = pool(x[(x.method == "ACI") & np.isclose(x.gamma, g)])
            name = MNAME[m] + ("$^\\dagger$" if m == "cqr" else "")
            rows.append([name, f_pct(sp.coverage), f_pct(ac.coverage), f_pct(ac.finite_cov),
                         f_num(ac.pct_inf, 1), f_num(ac.recovery), f_unrec(ac.unrec, ac.runs),
                         f_ratio(ac.ratio_capped), f_ratio(ac.ratio_capped_shared)])
            out.append(dict(dataset=ds, model=m, split_cov=sp.coverage, aci_cov=ac.coverage,
                            finite_cov=ac.finite_cov, pct_inf=ac.pct_inf, recovery=ac.recovery,
                            unrec=ac.unrec, runs=ac.runs, ratio_capped=ac.ratio_capped,
                            ratio_capped_shared=ac.ratio_capped_shared,
                            ratio_finite=ac.ratio_finite))
    latex(f"{OUT}/t3_models.tex",
          f"Forecaster comparison with ACI at $\\gamma={g:g}$. Chronos (zero-shot) has the fewest infinite "
          "intervals and the narrowest intervals on every dataset (shared reference), although its overhead "
          "relative to its own oracle is similar to the other forecasters; LSTM, GRU and MLP behave alike; "
          "conformalized quantile regression does not consistently reduce the cost.",
          "tab:models", header, rows, "lrrrrrrrr",
          notes=NOTE + " Both width columns are capped. W/O own divides by the same forecaster's oracle "
                       "(the overhead of adapting); W/O shared divides by the oracle averaged over the four point "
                       "forecasters (absolute width, comparable across forecasters). $^\\dagger$LSTM-CQR uses split CQR and ACI on CQR intervals; its ratios use the LSTM oracle. "
                       "Chronos was pretrained on data that includes UCI electricity.")
    pd.DataFrame(out).to_csv(f"{OUT}/t3_models.csv", index=False)


def t4_shift_types(d, g=0.05):
    out, rows = [], []
    header = ["Shift", "Speed", "Sev.", "Split cov. (\\%)", "ACI cov. (\\%)", "Finite cov. (\\%)",
              "Infinite (\\%)", "Recovery", "W/O capped"]
    for ds in ["ar1", "uci"]:
        rows.append(("group", DNAME[ds]))
        x = d[(d.dataset == ds) & (d.model == "lstm")]
        for st in ["mean", "variance"]:
            for sp in ["abrupt", "gradual"]:
                for sev in [2.0, 4.0]:
                    c = x[(x.shift_type == st) & (x.speed == sp) & np.isclose(x.severity, sev)]
                    s = pool(c[c.method == "Split CP"])
                    a = pool(c[(c.method == "ACI") & np.isclose(c.gamma, g)])
                    rows.append([st, sp, f"{sev:g}", f_pct(s.coverage), f_pct(a.coverage),
                                 f_pct(a.finite_cov), f_num(a.pct_inf, 1), f_num(a.recovery),
                                 f_ratio(a.ratio_capped)])
                    out.append(dict(dataset=ds, shift_type=st, speed=sp, severity=sev,
                                    split_cov=s.coverage, aci_cov=a.coverage, finite_cov=a.finite_cov,
                                    pct_inf=a.pct_inf, recovery=a.recovery, unrec=a.unrec,
                                    ratio_capped=a.ratio_capped))
    latex(f"{OUT}/t4_shift_types.tex",
          f"LSTM results by shift type, speed and severity (ACI at $\\gamma={g:g}$). Variance shifts and "
          "larger severities hurt Split conformal most.",
          "tab:shifts", header, rows, "lllrrrrrr", notes=NOTE)
    pd.DataFrame(out).to_csv(f"{OUT}/t4_shift_types.csv", index=False)


def t5_cqr(d):
    out, rows = [], []
    header = ["Method", "Score", "Coverage (\\%)", "Finite cov. (\\%)", "Infinite (\\%)", "Recovery",
              "W/O capped"]
    for ds in DATASETS:
        rows.append(("group", DNAME[ds]))
        for label, gsel in [("Split", None), ("ACI $\\gamma=0.01$", 0.01), ("ACI $\\gamma=0.05$", 0.05)]:
            for m, score in [("lstm", "residual"), ("cqr", "CQR")]:
                x = d[(d.dataset == ds) & (d.model == m)]
                sub = x[x.method == "Split CP"] if gsel is None else x[(x.method == "ACI") & np.isclose(x.gamma, gsel)]
                p = pool(sub)
                rows.append([label, score, f_pct(p.coverage), f_pct(p.finite_cov), f_num(p.pct_inf, 1),
                             f_num(p.recovery), f_ratio(p.ratio_capped)])
                out.append(dict(dataset=ds, method=label.replace("$\\gamma=", "gamma=").replace("$", ""),
                                score=score, **p))
    latex(f"{OUT}/t5_cqr.tex",
          "Residual-score LSTM versus conformalized quantile regression (LSTM quantile head). Learning "
          "the interval does not prevent the post-shift collapse or the infinite intervals.",
          "tab:cqr", header, rows, "llrrrrr", notes=NOTE)
    pd.DataFrame(out).to_csv(f"{OUT}/t5_cqr.csv", index=False)


def t6_entsoe(d):
    out, rows = [], []
    x = d[d.dataset == "entsoe"]
    header = ["Forecaster", "Method", "Coverage (\\%)", "Finite cov. (\\%)", "Infinite (\\%)",
              "Recovery", "W/O capped"]
    for m in MODELS:
        rows.append(("group", MNAME[m]))
        for name, sub in method_rows(x[x.model == m]):
            p = pool(sub)
            rows.append(["", name, f_pct(p.coverage), f_pct(p.finite_cov), f_num(p.pct_inf, 1),
                         f_num(p.recovery), f_ratio(p.ratio_capped)])
            out.append(dict(model=m, method=name.replace("$\\gamma=", "gamma=").replace("$", ""), **p))
    latex(f"{OUT}/t6_entsoe.tex",
          "ENTSO-E Italy around the observed March 2020 COVID lockdown (no injected shift). The real "
          "shift is milder than the injected ones: Split conformal loses less coverage and ACI produces "
          "few infinite intervals.",
          "tab:entsoe", header, rows, "llrrrrr", notes=NOTE)
    pd.DataFrame(out).to_csv(f"{OUT}/t6_entsoe.csv", index=False)


def a1_full(d):
    cols = ["dataset", "shift_type", "speed", "severity", "method", "gamma", "post_cov_mean",
            "finite_cov_mean", "frac_infinite_mean", "recovery_trough_mean", "n_unrecovered_trough",
            "width_mean", "width_capped_mean", "oracle_w", "ratio_finite", "ratio_capped",
            "width_tv_mean", "streak_mean"]
    d[d.model == "lstm"][cols].sort_values(["dataset", "shift_type", "speed", "severity", "method", "gamma"]) \
        .to_csv(f"{OUT}/a1_full_lstm.csv", index=False)


def key_numbers(d):
    L = []
    t1 = pd.read_csv(f"{OUT}/t1_main_lstm.csv")
    t2 = pd.read_csv(f"{OUT}/t2_gamma_all_models.csv")
    t3 = pd.read_csv(f"{OUT}/t3_models.csv")
    t4 = pd.read_csv(f"{OUT}/t4_shift_types.csv")

    def g(t, ds, meth):
        return t[(t.dataset == ds) & (t.method == meth)].iloc[0]

    L.append("# Key numbers (from results/summary.csv)\n")
    L.append(f"Runs: {int(d[d.method.isin(['Split CP'])].n_seeds.sum())} trained/scored configurations "
             f"(dataset x model x condition x seed); every number is a mean over 5 seeds.\n")
    L.append("## 1. Split conformal breaks after the shift (LSTM)")
    for ds in DATASETS:
        s = g(t1, ds, "Split CP")
        L.append(f"- {DNAME[ds]}: post-shift coverage {100*s.coverage:.1f}% (target 90%); "
                 f"never recovered in {int(s.unrec)}/{int(s.runs)} runs.")
    L.append("\n## 2. ACI restores coverage, faster with larger gamma (LSTM)")
    for ds in DATASETS:
        lo, hi = g(t1, ds, "ACI gamma=0.001"), g(t1, ds, "ACI gamma=0.1")
        L.append(f"- {DNAME[ds]}: coverage {100*lo.coverage:.1f}% -> {100*hi.coverage:.1f}%; recovery from trough "
                 f"{lo.recovery:.0f} -> {hi.recovery:.0f} steps (gamma 0.001 -> 0.1); "
                 f"unrecovered runs {int(lo.unrec)} -> {int(hi.unrec)}.")
    L.append("\n## 3. ACI reaches 90% partly through infinite intervals")
    for ds in DATASETS:
        a, b = g(t2, ds, "ACI gamma=0.05"), g(t2, ds, "ACI gamma=0.1")
        L.append(f"- {DNAME[ds]} (avg over 4 point models): {a.pct_inf:.1f}% of post-shift intervals infinite at "
                 f"gamma=0.05, {b.pct_inf:.1f}% at gamma=0.1; coverage on finite intervals only "
                 f"{100*a.finite_cov:.1f}% / {100*b.finite_cov:.1f}%.")
    L.append("\n## 4. Counting infinite intervals, speed costs width")
    for ds in DATASETS:
        a, b = g(t2, ds, "ACI gamma=0.001"), g(t2, ds, "ACI gamma=0.1")
        L.append(f"- {DNAME[ds]}: width / oracle, finite-only {a.ratio_finite:.2f} -> {b.ratio_finite:.2f}; "
                 f"capped {a.ratio_capped:.2f} -> {b.ratio_capped:.2f} (gamma 0.001 -> 0.1). "
                 f"Capped is a lower bound.")
    L.append("\n## 5. Forecaster comparison (ACI gamma=0.05)")
    L.append("Shared oracle = oracle width averaged over the 4 point models (absolute, comparable across "
             "forecasters; same as the model_comparison figure). Own = that forecaster's own oracle (adaptation overhead).")
    for ds in DATASETS:
        x = t3[t3.dataset == ds].set_index("model")
        parts = ", ".join(f"{MNAME[m]} {x.loc[m,'pct_inf']:.1f}% inf, capped width {x.loc[m,'ratio_capped_shared']:.2f}x "
                          f"shared oracle ({x.loc[m,'ratio_capped']:.2f}x own)" for m in MODELS)
        L.append(f"- {DNAME[ds]}: {parts}")
    L.append("\n## 6. Shift types (LSTM, Split CP coverage)")
    for ds in ["ar1", "uci"]:
        x = t4[t4.dataset == ds]
        for st in ["mean", "variance"]:
            v = x[x.shift_type == st].split_cov.mean()
            L.append(f"- {DNAME[ds]} {st} shifts: {100*v:.1f}%")
        for sev in [2.0, 4.0]:
            v = x[np.isclose(x.severity, sev)].split_cov.mean()
            L.append(f"- {DNAME[ds]} severity {sev:g}: {100*v:.1f}%")
    L.append("\n## Caveats")
    L.append("- Capped width replaces infinite widths by 2 x the largest calibration score; the cap does not grow "
             "with the shift, so capped ratios are a lower bound (on AR(1) they can fall below 1).")
    L.append("- Chronos-T5 Small was pretrained on data that includes UCI electricity; its UCI results may be optimistic.")
    L.append("- ENTSO-E has one observed shift; its five seeds vary only model initialisation / sampling.")
    with open(f"{OUT}/key_numbers.md", "w") as f:
        f.write("\n".join(L) + "\n")


def main():
    os.makedirs(OUT, exist_ok=True)
    d = load()
    t1_main(d)
    t2_gamma(d)
    t3_models(d)
    t4_shift_types(d)
    t5_cqr(d)
    t6_entsoe(d)
    a1_full(d)
    key_numbers(d)
    for f in sorted(os.listdir(OUT)):
        print("wrote", os.path.join(OUT, f))


if __name__ == "__main__":
    main()

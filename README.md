# ACI Regime Shifts

How quickly does Adaptive Conformal Inference (ACI) recover its target coverage after time-series regime shifts, and at what interval-width cost? We also test whether a learned-uncertainty score (CQR) or a pretrained forecaster (Chronos) reduces the need for online adaptation.

ML II, Fall 2026, Rutgers University

## Team and Ownership

| Member | Role | Owns |
|---|---|---|
| Anish Shirodkar | Project lead; modeling and methods | `models/`, `conformal/`, `metrics/`; repo and code reviews |
| Anand Patel | Data engineering | `data/` (AR(1) generator, UCI and ENTSO-E loaders), Chronos pipeline |
| Santanu Agarwal | Experiment infrastructure | `experiments/` (configs, runner, seeding), `results/`, plotting |

## Structure

- `data/` — synthetic AR(1) generator with controlled shifts; UCI Electricity and ENTSO-E loaders
- `models/` — LSTM, GRU, fixed-window MLP, and LSTM quantile (CQR) forecasters
- `conformal/` — Split Conformal, ACI, CQR (split and ACI), and post-shift oracle reference
- `metrics/` — coverage, rolling coverage, recovery time (including trough-based), interval width and instability, miscoverage streaks
- `experiments/` — configs, experiment runner, and check scripts
- `results/` — one JSON per run (not committed)
- `tests/` — unit tests for conformal methods, metrics, and forecasters
- `notebooks/` — exploration and plots

## Workflow

1. Never push directly to `main`.
2. Work on your own branch (`anish`, `anand`, `santanu`).
3. Pull `main` before starting new work: `git checkout main && git pull` (or merge `main` into your branch).
4. Push your branch and open a pull request into `main`; Anish reviews and merges.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running

```bash
python -m experiments.first_result
python -m experiments.midpoint_sweep
python -m experiments.runner --quick --datasets ar1
python -m experiments.aggregate
python -m experiments.check_models
python -m unittest discover -s tests -v
```

## Milestones

- Oct 20: Split Conformal visibly breaking on an injected shift (AR(1))
- Oct 27: ACI implemented and validated
- Nov 2: Midpoint check-in
- Dec 1: Final report and public repo

## Chronos forecasts

Open the [Colab notebook](experiments/chronos_colab.ipynb) in a GPU runtime to export
one-step median forecasts from Amazon Chronos-T5 Small. Each target uses the previous
512 observations. The notebook saves each completed run in Google Drive and reuses
valid caches after a restart. Extract the downloaded archive under `results/` so the forecasts
land in `results/chronos/`. Then evaluate the saved predictions with:

```bash
python -m experiments.runner --quick --models chronos --datasets ar1 uci entsoe
```

Omit `--quick` in both steps for the full seed grid. The evaluation step uses the cached
forecasts and runs without a GPU or the Chronos package.

To generate the same caches on a local NVIDIA GPU, install a CUDA-enabled
PyTorch build for your GPU and `chronos-forecasting`, then run:

```bash
python -u -m experiments.chronos_cache --quick
```

The script reports GPU progress and resumes from valid files in `results/chronos/`.

For UCI runs saved before seasonal scaling was introduced, use `--force` to regenerate
the existing run records with the corrected shift size.

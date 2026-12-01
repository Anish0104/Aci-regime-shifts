# Anand Patel's contributions to ACI Regime Shifts

I own data engineering and the Chronos forecasting pipeline. My work covers controlled shifts, hourly electricity data, dataset checks, forecast export, and the report's Data section. This summary reflects the repository and working tree on November 30, 2026.

## Initial data pipeline

- Added [controlled shift injection](../data/shifts.py) for hourly electricity, covering mean and variance shifts at abrupt or gradual speeds. The default onset is a quarter of the way into the test segment. Shifts preserve earlier observations and leave the input array intact. Variance perturbations are reproducible from a seed.
- Added a test-segment onset check to the existing [AR(1) generator](../data/synthetic.py). Created the [synthetic shift figure](../data/synthetic_cases.png) and its [plotting script](../data/plot_synthetic.py) to illustrate all four shift cases.
- Built the [UCI loader](../data/uci.py), which sums the 370 client loads at 15-minute resolution, averages them by hour, and retains 2012–2014 in the source's Portuguese clock convention. Verified **26,304 finite hourly values**.
- Built the [ENTSO-E loader](../data/entsoe.py) for Italian hourly load from Open Power System Data. It checks duplicate timestamps and finite values, counts missing hours before interpolating interior gaps, and rejects boundary gaps. The study window had **zero missing hours**.
- Added a shared [raw download cache](../data/_download.py), [offline data tests](../data/test_data.py), and [loader documentation](../data/README.md).

Merged into `main` through [PR #2](https://github.com/Anish0104/Aci-regime-shifts/pull/2). The contribution commit is [`f9b7c9c`](https://github.com/Anish0104/Aci-regime-shifts/commit/f9b7c9c).

## Corrected severity scaling and verified the lockdown split

Changed the electricity shift scale to the population standard deviation of `y[t] - y[t-24]`, using only pairs whose two observations fall within the first 60%. The AR(1) scale and shift behavior were preserved by this fix. I updated the tests to verify the mean offset, gradual ramp, and seeded variance noise using the new scale.

| UCI measurement | Previous | Corrected |
| --- | ---: | ---: |
| Training scale | 84,219 kW | 12,739 kW |
| Severity-2 abrupt mean offset | 168,438 kW | 25,478 kW |

Verified on the actual Italian dataset that `load_entsoe()` returns `(series, shift_at)`. The March 9, 2020 00:00 UTC marker is at zero-based index **10,392** of **12,408** hourly observations. The test segment starts at **9,926**, placing the marker **466 hours into test**. I wired the observed event into the runner with `--datasets entsoe`.

The severity fix is in [`a2cc796`](https://github.com/Anish0104/Aci-regime-shifts/commit/a2cc796), and the runner integration is in [`3acedd1`](https://github.com/Anish0104/Aci-regime-shifts/commit/3acedd1). Both are on [`anand`](https://github.com/Anish0104/Aci-regime-shifts/tree/anand).

## Chronos and report

- Built a [Chronos-T5 Small wrapper](../models/chronos.py) with a no-op `fit()` and median one-step forecasts from the preceding 512 observations.
- Created the [Colab GPU notebook](../experiments/chronos_colab.ipynb) and [forecast export script](../experiments/chronos_cache.py) for AR(1), UCI, and ENTSO-E. Added runner support for scoring calibration and test forecasts from `results/chronos/` without a GPU. The cache verifies model, context length, dataset fingerprint, and target alignment before scoring.
- Verified the full export-to-scoring path with mock inference against the project's three series. The checks covered 2,000 AR(1), 10,522 UCI, and 4,964 ENTSO-E calibration and test forecasts for one configuration per dataset. All 21 local unit tests passed across the data and methods suites.
- Ran real Chronos inference on an RTX 5060 Laptop GPU using PyTorch 2.11.0 with CUDA 12.8. The five-seed sweep saved 85 verified caches with 525,700 forecasts across AR(1), UCI, and ENTSO-E. The runner scored 510 evaluations and aggregated them into 102 rows, each with five seeds. [Forecast caches](../results/chronos) · [Score summary](../results/chronos_summary.csv)
- Wrote the report's [Data section](../report/data.md), documenting sources, shift construction, chronological splits, and leakage checks. It records that UCI Electricity appears in the Chronos pretraining corpus.

## Corrected UCI experiment

Completed the LSTM sweep with corrected seasonal scaling. The sweep evaluated 40 runs across five seeds, four shift cases, and severities 2 and 4. Each run evaluated Split Conformal and five ACI learning rates, for 240 evaluations. I reused fitted LSTMs across conditions within a seed after checking that every training window and target matched exactly.

| Method | Mean post-shift coverage | Runs recovered or never below threshold | Mean recovery time among recovered runs | Mean finite interval width |
| --- | ---: | ---: | ---: | ---: |
| Split Conformal | 42.57% | 0/40 | — | 22.66 MW |
| ACI, γ = 0.01 | 89.80% | 40/40 | 160.6 hours | 82.39 MW |

These means pool the same 40 run configurations for each method. The target coverage is 90%. The runner checks recovery against 88% trailing coverage for 50 consecutive hours in a 100-hour rolling window. ACI at γ = 0.01 had the shortest mean recovery time among the tested rates.

See the [complete summary CSV](../results/uci_lstm_summary.csv), the [UCI results figure](../results/figures/uci_lstm_results.png), and its [plotting script](../experiments/plot_uci_results.py).

## Figures and experiment scope

- Prepared the [data verification figure](../results/figures/data_verification.png) and its [regeneration script](../experiments/plot_data_results.py). The figure shows the UCI scaling correction, shift locations in all three datasets, and Italian load around the lockdown. Also drafted a handoff prompt for Anish covering the implementation and pending runs.
- Chronos seeds 0–4 are complete. The ENTSO-E seed variation measures forecast sampling on a single observed lockdown. The [local CUDA exporter](../experiments/chronos_cache.py) reuses existing valid caches.

# Key numbers (from results/summary.csv)

Runs: 425 trained/scored configurations (dataset x model x condition x seed); every number is a mean over 5 seeds.

## 1. Split conformal breaks after the shift (LSTM)
- Synthetic AR(1): post-shift coverage 52.1% (target 90%); never recovered in 40/40 runs.
- UCI electricity: post-shift coverage 42.6% (target 90%); never recovered in 40/40 runs.
- ENTSO-E Italy (COVID): post-shift coverage 81.0% (target 90%); never recovered in 2/5 runs.

## 2. ACI restores coverage, faster with larger gamma (LSTM)
- Synthetic AR(1): coverage 78.1% -> 89.9%; recovery from trough 285 -> 43 steps (gamma 0.001 -> 0.1); unrecovered runs 16 -> 0.
- UCI electricity: coverage 88.3% -> 90.0%; recovery from trough 225 -> 22 steps (gamma 0.001 -> 0.1); unrecovered runs 5 -> 0.
- ENTSO-E Italy (COVID): coverage 88.0% -> 90.0%; recovery from trough 517 -> 27 steps (gamma 0.001 -> 0.1); unrecovered runs 0 -> 0.

## 3. ACI reaches 90% partly through infinite intervals
- Synthetic AR(1) (avg over 4 point models): 41.0% of post-shift intervals infinite at gamma=0.05, 47.4% at gamma=0.1; coverage on finite intervals only 77.6% / 75.3%.
- UCI electricity (avg over 4 point models): 44.3% of post-shift intervals infinite at gamma=0.05, 50.8% at gamma=0.1; coverage on finite intervals only 75.9% / 73.6%.
- ENTSO-E Italy (COVID) (avg over 4 point models): 5.0% of post-shift intervals infinite at gamma=0.05, 11.0% at gamma=0.1; coverage on finite intervals only 89.5% / 88.7%.

## 4. Counting infinite intervals, speed costs width
- Synthetic AR(1): width / oracle, finite-only 0.71 -> 0.74; capped 0.73 -> 0.86 (gamma 0.001 -> 0.1). Capped is a lower bound.
- UCI electricity: width / oracle, finite-only 1.07 -> 1.24; capped 1.07 -> 2.53 (gamma 0.001 -> 0.1). Capped is a lower bound.
- ENTSO-E Italy (COVID): width / oracle, finite-only 0.99 -> 1.03; capped 0.99 -> 1.20 (gamma 0.001 -> 0.1). Capped is a lower bound.

## 5. Forecaster comparison (ACI gamma=0.05)
Shared oracle = oracle width averaged over the 4 point models (absolute, comparable across forecasters; same as the model_comparison figure). Own = that forecaster's own oracle (adaptation overhead).
- Synthetic AR(1): LSTM 45.1% inf, capped width 0.88x shared oracle (0.83x own), GRU 45.6% inf, capped width 0.88x shared oracle (0.83x own), MLP 43.5% inf, capped width 0.87x shared oracle (0.84x own), LSTM-CQR 49.0% inf, capped width 0.98x shared oracle (0.91x own), Chronos 29.8% inf, capped width 0.72x shared oracle (0.88x own)
- UCI electricity: LSTM 46.9% inf, capped width 2.40x shared oracle (1.98x own), GRU 47.5% inf, capped width 2.39x shared oracle (2.05x own), MLP 41.7% inf, capped width 1.84x shared oracle (1.96x own), LSTM-CQR 45.7% inf, capped width 2.39x shared oracle (1.98x own), Chronos 40.9% inf, capped width 1.51x shared oracle (2.18x own)
- ENTSO-E Italy (COVID): LSTM 9.8% inf, capped width 1.58x shared oracle (1.13x own), GRU 3.3% inf, capped width 1.33x shared oracle (1.10x own), MLP 6.1% inf, capped width 1.03x shared oracle (1.10x own), LSTM-CQR 4.9% inf, capped width 1.37x shared oracle (0.98x own), Chronos 0.7% inf, capped width 0.49x shared oracle (1.09x own)

## 6. Shift types (LSTM, Split CP coverage)
- Synthetic AR(1) mean shifts: 56.7%
- Synthetic AR(1) variance shifts: 47.6%
- Synthetic AR(1) severity 2: 69.2%
- Synthetic AR(1) severity 4: 35.1%
- UCI electricity mean shifts: 60.4%
- UCI electricity variance shifts: 24.8%
- UCI electricity severity 2: 52.0%
- UCI electricity severity 4: 33.2%

## Caveats
- Capped width replaces infinite widths by 2 x the largest calibration score; the cap does not grow with the shift, so capped ratios are a lower bound (on AR(1) they can fall below 1).
- Chronos-T5 Small was pretrained on data that includes UCI electricity; its UCI results may be optimistic.
- ENTSO-E has one observed shift; its five seeds vary only model initialisation / sampling.

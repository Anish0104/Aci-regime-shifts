"""Generate and resume Chronos forecasts on a CUDA GPU."""
import argparse
from pathlib import Path
from time import monotonic
from zipfile import BadZipFile

import numpy as np
import torch

from data.splits import chronological_split, make_windows
from experiments.configs import expand_grid
from experiments.runner import load_series, set_seed
from models.chronos import (
    CACHE_DIR, CONTEXT_LENGTH, MODEL_ID, ChronosForecaster, load_cached, series_digest,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="use seed 0 only")
    parser.add_argument("--datasets", nargs="+", default=["ar1", "uci", "entsoe"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    args = parser.parse_args()
    grid = {"dataset": args.datasets, "model": ["chronos"]}
    model = ChronosForecaster(batch_size=args.batch_size)
    cuda_checked = False
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    configs = expand_grid(quick=args.quick, grid=grid)
    print(f"Checking {len(configs)} Chronos cases in {args.cache_dir}", flush=True)
    for index, cfg in enumerate(configs, start=1):
        run_id = cfg["run_id"]
        print(f"[{index}/{len(configs)}] Preparing {run_id}", flush=True)
        series, _ = load_series(cfg)
        first_target, _ = chronological_split(len(series))
        try:
            load_cached(run_id, series, first_target, cache_dir=args.cache_dir)
        except (OSError, ValueError, KeyError, EOFError, BadZipFile):
            pass
        else:
            print(f"Using cached {run_id}", flush=True)
            continue
        if not cuda_checked:
            try:
                torch.ones(1, device="cuda").item()
            except (AssertionError, RuntimeError) as error:
                raise SystemExit(
                    f"CUDA check failed with PyTorch {torch.__version__}: {error}\n"
                    "Install a CUDA-enabled PyTorch build that supports your GPU."
                ) from error
            print(f"Using {torch.cuda.get_device_name()} with PyTorch {torch.__version__}",
                  flush=True)
            cuda_checked = True
        set_seed(cfg["seed"])
        X, _ = make_windows(series[first_target - CONTEXT_LENGTH:], CONTEXT_LENGTH)
        print(f"Forecasting {len(X):,} targets", flush=True)
        started = last_update = monotonic()

        def show_progress(done, total):
            nonlocal last_update
            now = monotonic()
            if done == total or now - last_update >= 10:
                print(f"  {done:,}/{total:,} forecasts ({done / total:.0%})"
                      f" · {now - started:.0f}s elapsed", flush=True)
                last_update = now

        predictions = model.predict(X, on_progress=show_progress)
        path = args.cache_dir / f"{run_id}.npz"
        temporary = path.with_suffix(".npz.tmp")
        with temporary.open("wb") as file:
            np.savez_compressed(file, predictions=predictions, series_digest=series_digest(series),
                                first_target=first_target, model=MODEL_ID, context=CONTEXT_LENGTH)
        temporary.replace(path)
        load_cached(run_id, series, first_target, cache_dir=args.cache_dir)
        print(f"Saved {path.name} ({len(predictions)} forecasts)", flush=True)
    print(f"All {len(configs)} requested Chronos cases are cached.", flush=True)


if __name__ == "__main__":
    main()

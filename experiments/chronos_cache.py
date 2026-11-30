"""Generate runner-ready Chronos predictions on a Colab GPU."""
import argparse
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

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
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    for cfg in expand_grid(quick=args.quick, grid=grid):
        run_id = cfg["run_id"]
        series, _ = load_series(cfg)
        first_target, _ = chronological_split(len(series))
        try:
            load_cached(run_id, series, first_target, cache_dir=args.cache_dir)
        except (OSError, ValueError, KeyError, EOFError, BadZipFile):
            pass
        else:
            print(f"Using cached {run_id}", flush=True)
            continue
        set_seed(cfg["seed"])
        X, _ = make_windows(series[first_target - CONTEXT_LENGTH:], CONTEXT_LENGTH)
        predictions = model.predict(X)
        path = args.cache_dir / f"{run_id}.npz"
        temporary = path.with_suffix(".npz.tmp")
        with temporary.open("wb") as file:
            np.savez_compressed(file, predictions=predictions, series_digest=series_digest(series),
                                first_target=first_target, model=MODEL_ID, context=CONTEXT_LENGTH)
        temporary.replace(path)
        load_cached(run_id, series, first_target, cache_dir=args.cache_dir)
        print(f"Saved {path.name} ({len(predictions)} forecasts)", flush=True)


if __name__ == "__main__":
    main()

"""Zero-shot one-step forecasts from Amazon Chronos-T5 Small."""
import hashlib
from pathlib import Path

import numpy as np


MODEL_ID = "amazon/chronos-t5-small"
CONTEXT_LENGTH = 512
CACHE_DIR = Path(__file__).resolve().parents[1] / "results" / "chronos"


class ChronosForecaster:
    def __init__(self, device="cuda", batch_size=16, num_samples=20):
        self.device = device
        self.batch_size = batch_size
        self.num_samples = num_samples
        self.pipeline = None

    def fit(self, X, y):
        return self

    def predict(self, X, *, on_progress=None):
        """Return the sample median for each row of historical observations."""
        import torch
        from chronos import ChronosPipeline

        X = np.asarray(X)
        if X.ndim != 2 or not X.shape[1]:
            raise ValueError("X must contain rows of historical observations")
        if self.pipeline is None:
            self.pipeline = ChronosPipeline.from_pretrained(
                MODEL_ID, device_map=self.device,
                torch_dtype=torch.bfloat16 if self.device.startswith("cuda") else torch.float32,
            )
        forecasts = np.empty(len(X), dtype=np.float32)
        for start in range(0, len(X), self.batch_size):
            end = start + self.batch_size
            context = torch.tensor(X[start:end, -CONTEXT_LENGTH:], dtype=torch.float32)
            samples = self.pipeline.predict(context, prediction_length=1, num_samples=self.num_samples)
            forecasts[start:end] = np.median(samples.float().cpu().numpy()[:, :, 0], axis=1)
            if on_progress is not None:
                on_progress(min(end, len(X)), len(X))
        return forecasts


def series_digest(series):
    """Fingerprint the float32 observations consumed by the forecasting model."""
    return hashlib.sha256(np.asarray(series, dtype="<f4").tobytes()).hexdigest()


def load_cached(run_id, series, first_target, *, cache_dir=CACHE_DIR):
    """Load forecasts after checking the exact series and target alignment."""
    path = cache_dir / f"{run_id}.npz"
    with np.load(path, allow_pickle=False) as cache:
        if (cache["model"].item() != MODEL_ID or cache["context"].item() != CONTEXT_LENGTH
                or cache["first_target"].item() != first_target
                or cache["series_digest"].item() != series_digest(series)):
            raise ValueError(f"Chronos cache does not match the run: {path}")
        forecasts = cache["predictions"]
    if forecasts.shape != (len(series) - first_target,) or not np.isfinite(forecasts).all():
        raise ValueError(f"Chronos cache has invalid predictions: {path}")
    return forecasts

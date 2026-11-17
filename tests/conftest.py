import numpy as np
import pandas as pd
import pytest


def make_bars(days: int = 10, freq: str = "5min", seed: int = 0, drift: float = 0.0) -> pd.DataFrame:
    """Synthetic regular-hours OHLCV bars in New York time."""
    rng = np.random.default_rng(seed)
    frames = []
    price = 100.0
    for day in pd.bdate_range("2026-01-05", periods=days):
        idx = pd.date_range(
            day + pd.Timedelta(hours=9, minutes=30),
            day + pd.Timedelta(hours=15, minutes=55),
            freq=freq,
            tz="America/New_York",
        )
        steps = rng.normal(drift, 0.1, len(idx))
        close = price + np.cumsum(steps)
        open_ = np.concatenate([[price], close[:-1]])
        high = np.maximum(open_, close) + 0.05
        low = np.minimum(open_, close) - 0.05
        frames.append(
            pd.DataFrame(
                {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": 1000.0},
                index=idx,
            )
        )
        price = float(close[-1])
    return pd.concat(frames)


@pytest.fixture
def bars() -> pd.DataFrame:
    return make_bars()

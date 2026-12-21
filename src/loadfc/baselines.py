"""Seasonal naive baselines.

Load is very periodic, so these are strong: "same hour last week" is hard to
beat on a lot of hours.

The baseline gets to see the real series up to `horizon` hours before each
target, same as the model's lag_168h feature (that value really is known a week
later). SeasonalNaive.validate_for_horizon() refuses a period shorter than the
horizon, since that would be reading the future.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class SeasonalNaive:
    """Predict the observed value one seasonal period earlier."""

    def __init__(self, period_hours: int = 168, name: str | None = None) -> None:
        self.period_hours = period_hours
        self.name = name or f"seasonal_naive_{period_hours}h"
        self._history: pd.Series | None = None

    def validate_for_horizon(self, horizon: int) -> None:
        """Refuse to use a lag the forecaster could not have observed."""
        if self.period_hours < horizon:
            raise ValueError(
                f"{self.name} reads {self.period_hours}h back, which is inside the "
                f"{horizon}h forecast horizon; that value is not observable at issue time"
            )

    def fit(self, history: pd.Series) -> SeasonalNaive:
        """Store the observed series the forecast reads back into."""
        self._history = history.sort_index()
        return self

    def predict(self, index: pd.DatetimeIndex) -> np.ndarray:
        if self._history is None:
            raise RuntimeError("call fit before predict")
        wanted = pd.DatetimeIndex(index) - pd.Timedelta(hours=self.period_hours)
        # copy=True: reindex can hand back a read-only view, and the
        # fallback below writes into it.
        values = self._history.reindex(wanted).to_numpy(dtype=float, copy=True)

        missing = np.isnan(values)
        if missing.any():
            # Only reachable at the very start of a series, before one full
            # period of history exists.
            values[missing] = float(self._history.mean())
        return values


def build(name: str) -> SeasonalNaive:
    """Look up a baseline by name."""
    if name == "seasonal_naive_weekly":
        return SeasonalNaive(period_hours=168, name="seasonal naive (1 week)")
    if name == "seasonal_naive_daily":
        return SeasonalNaive(period_hours=24, name="seasonal naive (1 day)")
    raise ValueError(f"unknown baseline {name!r}")


BASELINES: tuple[str, ...] = ("seasonal_naive_weekly", "seasonal_naive_daily")

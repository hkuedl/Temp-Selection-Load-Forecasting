"""Recency-L48: calendar, recent temperatures, and exact 48-hour load lags.

Shukla, Hong & Hyndman, Functional Data Analysis for Peak Shape Forecasting,
Section 2.1.2, Equation (4)."""

from __future__ import annotations

from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted


def _array(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64)


def _times(seq: Mapping[str, Any]) -> tuple[pd.DatetimeIndex, tuple[int, int]]:
    key = "forecast_time" if "forecast_time" in seq else "datetime_pred"
    values = np.asarray(seq[key])
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or not values.size:
        raise ValueError(f"forecast_time must be nonempty with shape (N, pred_len); got {values.shape}")
    dates = pd.DatetimeIndex(pd.to_datetime(values.reshape(-1), errors="raise"))
    return dates, values.shape


def _matrix(value, shape: tuple[int, int], name: str) -> np.ndarray:
    arr = _array(value)
    if arr.ndim == 1 and shape[1] == 1:
        arr = arr[:, None]
    if arr.shape != shape:
        raise ValueError(f"{name} must have shape {shape}; got {arr.shape}")
    return arr


class _CalendarTemperatureOLS(BaseEstimator):
    BACKEND = "sklearn"
    use_fut_temp = False

    def __init__(self, pred_len: int, *, use_his_temp: bool = False):
        if use_his_temp:
            raise ValueError(
                "Recency-L48 builds its own temperature history; set use_his_temp_restricted and "
                "use_his_temp_unrestricted to False"
            )
        self.pred_len = int(pred_len)
        self.use_his_temp = False
        self.scaler = StandardScaler()
        self.regressor = LinearRegression(fit_intercept=True, n_jobs=1)

    @classmethod
    def from_seq(cls, seq, *, use_his_temp: bool = False):
        _, shape = _times(seq)
        return cls(shape[1], use_his_temp=use_his_temp)

    def _calendar(self, seq):
        dates, shape = _times(seq)
        
        weekday = (dates.dayofweek.to_numpy() + 1) % 7
        hour_index = dates.hour.to_numpy()
        month = np.eye(12)[dates.month.to_numpy() - 1]
        week = np.eye(7)[weekday]
        hour = np.eye(24)[hour_index]
        week_hour = np.eye(168)[weekday * 24 + hour_index]
        trend = np.asarray((dates - self.trend_origin_) / pd.Timedelta(hours=1))[:, None]
        return np.concatenate([trend, month, week, hour, week_hour], axis=1), month, hour, shape

    def design_matrix(self, seq, temp_input=None) -> np.ndarray:
        """Build calendar and temperature features with fixed category levels."""
        check_is_fitted(self, "trend_origin_")
        base, month, hour, shape = self._calendar(seq)
        if not self.use_fut_temp:
            return base
        t = _matrix(temp_input, shape, "temp_input").reshape(-1, 1)
        powers = [t, t ** 2, t ** 3]
        return np.concatenate(
            [base, *powers, *(month * p for p in powers), *(hour * p for p in powers)],
            axis=1,
        )

    def fit(
        self, seq_train, y_train, *, temp_input_train=None,
        seq_val=None, y_val=None, temp_input_val=None,
        early_stopping=False, patience=20, desc="Train Recency-L48",
    ) -> dict[str, float]:
        
        del patience, desc
        dates, shape = _times(seq_train)
        y = _matrix(y_train, shape, "y_train").reshape(-1)
        self.trend_origin_ = dates.min()
        x = self.design_matrix(seq_train, temp_input_train)
        x_scaled = self.scaler.fit_transform(x)
        self.regressor.fit(x_scaled, y)
        train_loss = float(np.mean((self.regressor.predict(x_scaled) - y) ** 2))
        val_loss = float("nan")
        if seq_val is not None and y_val is not None:
            _, val_shape = _times(seq_val)
            y_val_arr = _matrix(y_val, val_shape, "y_val")
            val_loss = float(np.mean((self.predict(seq_val, temp_input_val) - y_val_arr) ** 2))
        return {"train_loss": train_loss, "val_loss": val_loss}

    def predict(self, seq, temp_input=None) -> np.ndarray:
        check_is_fitted(self.regressor)
        _, shape = _times(seq)
        
        predictions = []
        for start in range(0, shape[0], 4096):
            stop = start + 4096
            key = "forecast_time" if "forecast_time" in seq else "datetime_pred"
            chunk = {key: seq[key][start:stop]}
            t = temp_input[start:stop] if temp_input is not None else None
            x = self.scaler.transform(self.design_matrix(chunk, t))
            predictions.append(self.regressor.predict(x))
        return np.concatenate(predictions).reshape(shape).astype(np.float32)

    def __call__(self, seq, temp_input=None):
        return self.predict(seq, temp_input)

    def save(self, path: str) -> None:
        joblib.dump(self, path)


class RestrictedModel(_CalendarTemperatureOLS):
    """Calendar-only regression."""


class UnrestrictedModel(_CalendarTemperatureOLS):
    """Standalone Recency-L48 regression."""

    use_fut_temp = True
    use_load_lag_48 = True

    def design_matrix(self, seq, temp_input=None):
        vanilla = super().design_matrix(seq, temp_input)
        _, month, hour, shape = self._calendar(seq)
        recent = _array(seq['recency_temperature'])
        if recent.shape != (*shape, 6):
            raise ValueError(f'recency_temperature must have shape {(*shape, 6)}')
        blocks = [vanilla]
        
        for t in recent.reshape(-1, 6).T:
            powers = [t[:, None] ** degree for degree in (1, 2, 3)]
            blocks.extend([*powers, *(month * p for p in powers), *(hour * p for p in powers)])
        if self.use_load_lag_48:
            blocks.append(_matrix(seq['load_lag_48'], shape, 'load_lag_48').reshape(-1, 1))
        return np.concatenate(blocks, axis=1)

    def predict(self, seq, temp_input=None):
        check_is_fitted(self.regressor)
        _, shape = _times(seq)
        key = 'forecast_time' if 'forecast_time' in seq else 'datetime_pred'
        predictions = []
        for start in range(0, shape[0], 4096):
            stop = start + 4096
            chunk = {k: seq[k][start:stop] for k in (key, 'recency_temperature')}
            if self.use_load_lag_48:
                chunk['load_lag_48'] = seq['load_lag_48'][start:stop]
            t = temp_input[start:stop] if temp_input is not None else None
            x = self.scaler.transform(self.design_matrix(chunk, t))
            predictions.append(self.regressor.predict(x))
        return np.concatenate(predictions).reshape(shape).astype(np.float32)

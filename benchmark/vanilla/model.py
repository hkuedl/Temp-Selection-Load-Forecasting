"""Standardized Vanilla OLS with calendar and cubic temperature interactions.

The design scaler is fitted on the supplied training data (train+val in the
standalone pipeline). Temperature inputs are supplied explicitly."""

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


class _VanillaOLS(BaseEstimator):
    BACKEND = "sklearn"
    use_fut_temp = False

    def __init__(self, pred_len: int, *, use_his_temp: bool = False):
        if use_his_temp:
            raise ValueError(
                "Vanilla does not use historical temperature; set use_his_temp_restricted and "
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
        early_stopping=False, patience=20, desc="Train Vanilla",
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


class RestrictedModel(_VanillaOLS):
    """Calendar-only regression."""


class UnrestrictedModel(_VanillaOLS):
    """Calendar features and cubic temperature interactions."""

    use_fut_temp = True

    def temp_gradient(self, seq, temp_input, *, device=None, batch_size=2048):
        """Differentiate predictions with respect to the supplied temperature."""
        check_is_fitted(self.regressor)
        _, month, hour, shape = self._calendar(seq)
        t = _matrix(temp_input, shape, "temp_input").reshape(-1, 1)
        derivs = [np.ones_like(t), 2 * t, 3 * t ** 2]
        dx = np.concatenate(
            [*derivs, *(month * d for d in derivs), *(hour * d for d in derivs)], axis=1,
        )
        coef = self.regressor.coef_[212:] / self.scaler.scale_[212:]
        return (dx @ coef).reshape(shape).astype(np.float32)

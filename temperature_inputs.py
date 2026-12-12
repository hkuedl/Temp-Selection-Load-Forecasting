"""Temperature transformations and synthetic forecasts.
Callers provide seeded NumPy generators; this module creates no RNG or training state."""

from __future__ import annotations

from typing import Any, Mapping, Optional

import numpy as np
import torch


def denormalize_load_np(data_module: Any, values) -> np.ndarray:
    tensor = torch.from_numpy(np.asarray(values)).float()
    return data_module.denormalize_load(tensor).detach().cpu().numpy()


def denormalize_temperature_np(data_module: Any, values) -> np.ndarray:
    """Convert standardized temperature to Celsius while preserving shape."""
    tensor = torch.from_numpy(np.asarray(values)).float()
    flat = tensor.detach().cpu().numpy().reshape(-1, 1)
    celsius = data_module.temp_scaler.inverse_transform(flat).astype(np.float32)
    return celsius.reshape(tensor.shape)


def normalize_temperature_np(data_module: Any, values_celsius) -> np.ndarray:
    values = np.asarray(values_celsius, dtype=np.float32)
    normalized = data_module.temp_scaler.transform(values.reshape(-1, 1)).astype(np.float32)
    return normalized.reshape(values.shape)


def build_synthetic_forecast_temperature(
    data_module: Any,
    true_temperature_normalized,
    rng: np.random.Generator,
    *,
    error_variance: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Add zero-mean Gaussian noise and return (forecast temperature, Celsius error)."""
    true_celsius = denormalize_temperature_np(data_module, true_temperature_normalized)
    forecast_error = rng.normal(
        loc=0.0,
        scale=float(np.sqrt(error_variance)),
        size=true_celsius.shape,
    ).astype(np.float32)
    forecast = normalize_temperature_np(data_module, true_celsius + forecast_error)
    return forecast, forecast_error


def resolve_temperature_input(
    data_module: Any,
    sequence: Mapping[str, np.ndarray],
    temperature_mode: str,
    *,
    rng: Optional[np.random.Generator] = None,
    error_variance: float = 1.0,
) -> np.ndarray:
    """Select true, external forecast, or synthetic forecast temperature inputs."""
    if temperature_mode == "true":
        return sequence["temp_true"]
    if temperature_mode == "forecast":
        return sequence["temp_fut"]
    if temperature_mode == "synthetic_forecast":
        forecast, _ = build_synthetic_forecast_temperature(
            data_module,
            sequence["temp_true"],
            rng,
            error_variance=error_variance,
        )
        return forecast
    raise ValueError(f"未知 temperature_mode: {temperature_mode!r}")

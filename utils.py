import argparse
import os
import random
from typing import Any, Dict, Mapping, Optional, Union

# Set before the first CUDA context for deterministic cuBLAS/GEMM.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torchmetrics.metric import Metric
from torchmetrics.functional.regression.mape import (
    _mean_absolute_percentage_error_compute,
    _mean_absolute_percentage_error_update,
)


def str2bool(v):
    if isinstance(v, bool):
        return v
    v = str(v).lower()
    if v in ('yes', 'true', 't', 'y', '1'):
        return True
    if v in ('no', 'false', 'f', 'n', '0'):
        return False
    raise argparse.ArgumentTypeError('布尔值格式错误！')


def cli_number(v):
    """Preserve integer-valued CLI inputs as int so -1 and -1.0 yield identical fingerprints."""
    if isinstance(v, bool):
        raise argparse.ArgumentTypeError('布尔值不能作为数值')
    number = float(v)
    if number.is_integer():
        return int(number)
    return number


def _mase_naive1_scale(y: Union[np.ndarray, torch.Tensor], eps: float) -> float:
    """One-step naive MAE, mean(|y_t - y_(t-1)|), used as the MASE denominator."""
    if torch.is_tensor(y):
        y = y.detach().cpu().numpy()
    y = np.asarray(y, dtype=np.float64).ravel()
    if y.size < 2:
        return float(eps)
    return float(np.mean(np.abs(np.diff(y))) + eps)


def compute_metrics(
    predictions,
    targets,
    eps: float = 1e-8,
    training_series: Optional[Union[np.ndarray, torch.Tensor]] = None,
    mask: Optional[Union[np.ndarray, torch.Tensor]] = None,
):
    """Compute RMSE, MAPE, MAE, and MASE for (N, pred_len) arrays.
    A mask restricts evaluated points, while the MASE denominator uses the full
    training_series in the same units. Without training_series, use the selected
    targets instead. Empty selections return NaN metrics."""
    if torch.is_tensor(predictions):
        predictions = predictions.detach().cpu().numpy()
    if torch.is_tensor(targets):
        targets = targets.detach().cpu().numpy()

    assert predictions.shape == targets.shape, f"Shape mismatch: {predictions.shape} vs {targets.shape}"

    if mask is not None:
        if torch.is_tensor(mask):
            mask = mask.detach().cpu().numpy()
        mask = np.asarray(mask, dtype=bool)
        assert mask.shape == predictions.shape, (
            f"mask 形状须与 predictions 一致 {predictions.shape}，当前 {mask.shape}"
        )
        predictions = predictions[mask]
        targets = targets[mask]

    if predictions.size == 0:
        nan = float("nan")
        return {"rmse": nan, "mae": nan, "mape": nan, "mase": nan}

    rmse = float(np.sqrt(np.mean((predictions - targets) ** 2)))
    mae = float(np.mean(np.abs(predictions - targets)))
    mape = float(np.mean(np.abs((predictions - targets) / (targets + eps))) * 100)

    scale_series = training_series if training_series is not None else targets
    scale = _mase_naive1_scale(scale_series, eps)
    mase = mae / scale

    return {
        "rmse": rmse,
        "mae": mae,
        "mape": mape,
        "mase": float(mase),
    }


def season_calendar_masks(forecast_times: Union[np.ndarray, torch.Tensor]) -> Dict[str, np.ndarray]:
    """Calendar masks aligned with forecast_times: spring Jan 1-Apr 10,
    summer Apr 11-Oct 31, autumn Nov 1-Dec 31, inclusive and independent of year."""
    ft = np.asarray(forecast_times)
    if torch.is_tensor(ft):
        ft = ft.detach().cpu().numpy()
    dt = _forecast_times_to_datetime64_axis(ft)
    flat = dt.ravel()
    if np.dtype(flat.dtype).kind == "M" and np.isnat(flat).any():
        raise ValueError("forecast_times 中存在无法解析的时间 (NaT)")
    idx = pd.DatetimeIndex(flat)
    m = idx.month.to_numpy(dtype=np.int32).reshape(ft.shape)
    d = idx.day.to_numpy(dtype=np.int32).reshape(ft.shape)
    spring = (np.isin(m, (1, 2, 3))) | ((m == 4) & (d <= 10))
    summer = ((m == 4) & (d >= 11)) | (np.isin(m, (5, 6, 7, 8, 9, 10)))
    autumn = np.isin(m, (11, 12))
    return {"spring": spring, "summer": summer, "autumn": autumn}


def _to_numpy(x: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def forecast_hours_int_to_datetime64(ft: np.ndarray) -> np.ndarray:
    return np.asarray(ft, dtype=np.int64).astype("datetime64[h]")


def _forecast_times_to_datetime64_axis(ft: np.ndarray) -> np.ndarray:
    """Interpret integer times as epoch hours; parse strings with pandas."""
    ft = np.asarray(ft)
    if np.issubdtype(ft.dtype, np.integer):
        return forecast_hours_int_to_datetime64(ft)
    if ft.dtype.kind in ("U", "S") or ft.dtype == object:
        return (
            pd.to_datetime(ft.ravel(), errors="coerce")
            .to_numpy(dtype="datetime64[ns]")
            .reshape(ft.shape)
        )
    return np.asarray(ft, dtype="datetime64[ns]")


def plot_predictions(
    predictions,
    targets,
    start_idx=0,
    num_to_plot=200,
    title="Model Prediction vs. Actual Values",
    forecast_times: Optional[np.ndarray] = None,
    subsample_step: int = 24,
    save_path: Optional[str] = None,
    extra_predictions: Optional[Mapping[str, Any]] = None,
    prediction_label: str = "Predicted Values",
):
    """Flatten (N, L) arrays before subsampling; default stride 24 preserves historical behavior.
    start_idx addresses the subsampled sequence. Optional forecast_times provide
    the time axis, and extra_predictions must have the same shape as targets."""
    P = _to_numpy(predictions)
    T = _to_numpy(targets)
    if P.shape != T.shape:
        raise ValueError(f"形状不一致: pred {P.shape} vs target {T.shape}")

    extra_flat: Dict[str, np.ndarray] = {}
    if extra_predictions:
        for label, arr in extra_predictions.items():
            A = _to_numpy(arr)
            if A.shape != T.shape:
                raise ValueError(f"extra_predictions[{label!r}] 形状须与 targets 一致 {T.shape}，当前 {A.shape}")
            extra_flat[label] = A

    step = int(subsample_step) if int(subsample_step) > 0 else 1
    flat_preds = P.flatten()[::step]
    flat_targets = T.flatten()[::step]
    for label in extra_flat:
        extra_flat[label] = extra_flat[label].flatten()[::step]

    if forecast_times is not None:
        Ft = np.asarray(forecast_times)
        if Ft.shape != P.shape:
            raise ValueError(
                f"forecast_times 形状须与 predictions 一致 {P.shape}，当前 {Ft.shape}"
            )
        flat_time = Ft.flatten()[::step]
        flat_time_dt64 = _forecast_times_to_datetime64_axis(flat_time)
        use_datetime_x = True
    else:
        flat_time = None
        use_datetime_x = False

    time_axis = np.arange(len(flat_preds))

    end_idx = start_idx + num_to_plot
    if end_idx > len(flat_preds):
        end_idx = len(flat_preds)
        print("Warning: num_to_plot exceeds data length. Plotting until the end.")
    if start_idx >= len(flat_preds):
        print("Warning: start_idx exceeds the sequence length; skipping the plot.")
        return

    preds_slice = flat_preds[start_idx:end_idx]
    targets_slice = flat_targets[start_idx:end_idx]
    extra_slices = {label: arr[start_idx:end_idx] for label, arr in extra_flat.items()}

    pred_styles = [
        ("#ff7f0e", "--", 2.0),
        ("#2ca02c", "--", 2.0),
        ("#d62728", "-.", 2.5),
        ("#9467bd", ":", 2.0),
    ]

    def _plot_series(x, label, values, style_idx):
        color, linestyle, linewidth = pred_styles[style_idx % len(pred_styles)]
        plt.plot(x, values, label=label, color=color, linestyle=linestyle, linewidth=linewidth)

    plt.style.use("seaborn-v0_8-whitegrid")
    plt.figure(figsize=(20, 7))

    if use_datetime_x:
        x = pd.to_datetime(np.asarray(flat_time_dt64)[start_idx:end_idx])
        plt.plot(x, targets_slice, label="Actual Values", color="blue", linewidth=2)
        _plot_series(x, prediction_label, preds_slice, 0)
        for idx, (label, values) in enumerate(extra_slices.items(), start=1):
            _plot_series(x, label, values, idx)
        ax = plt.gca()
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d %H:%M"))
        plt.xlabel("Time", fontsize=12)
        plt.gcf().autofmt_xdate()
    else:
        time_slice = time_axis[start_idx:end_idx]
        plt.plot(time_slice, targets_slice, label="Actual Values", color="blue", linewidth=2)
        _plot_series(time_slice, prediction_label, preds_slice, 0)
        for idx, (label, values) in enumerate(extra_slices.items(), start=1):
            _plot_series(time_slice, label, values, idx)
        plt.xlabel("Time Step", fontsize=12)

    plt.title(title, fontsize=16)
    plt.ylabel("Value", fontsize=12)
    plt.legend(fontsize=12)
    plt.tight_layout()
    if save_path:
        d = os.path.dirname(save_path)
        if d:
            os.makedirs(d, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Figure saved to {save_path}")
    plt.show()


def slice_points_by_time(
    points_df: pd.DataFrame,
    *,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    time_col: str = "time",
) -> pd.DataFrame:
    """Select an inclusive time interval from a test-point table."""
    df = points_df.sort_values(time_col).copy()
    df[time_col] = pd.to_datetime(df[time_col])
    if start_date is not None:
        df = df[df[time_col] >= pd.Timestamp(start_date)]
    if end_date is not None:
        df = df[df[time_col] <= pd.Timestamp(end_date)]
    if df.empty:
        full = pd.to_datetime(points_df[time_col])
        raise ValueError(
            f"时间范围 [{start_date}, {end_date}] 内没有样本；"
            f"数据范围为 [{full.min()}, {full.max()}]"
        )
    return df.reset_index(drop=True)


def _format_time_axis(ax, times: pd.Series) -> None:
    span_days = (times.max() - times.min()).days
    if span_days <= 31:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d %H:%M"))
    else:
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.figure.autofmt_xdate()


def plot_train_val_loss_curves(
    histories: Mapping[str, pd.DataFrame],
    *,
    save_path: Optional[str] = None,
    figsize=(12, 4),
    show: bool = True,
):
    """Plot histories mapping labels to DataFrames with epoch, train_loss, and val_loss columns."""

    plt.style.use("seaborn-v0_8-whitegrid")
    n = len(histories)
    fig, axes = plt.subplots(1, n, figsize=figsize, sharey=False)
    if n == 1:
        axes = [axes]

    for ax, (label, hist) in zip(axes, histories.items()):
        df = hist.copy()
        ax.plot(df["epoch"], df["train_loss"], color="tab:blue", linewidth=1.5, label="train")
        ax.plot(df["epoch"], df["val_loss"], color="tab:orange", linewidth=1.5, label="val")
        best_idx = int(df["val_loss"].idxmin())
        best_epoch = int(df.loc[best_idx, "epoch"])
        best_val = float(df.loc[best_idx, "val_loss"])
        ax.axvline(best_epoch, color="tab:green", linestyle="--", linewidth=1.0, alpha=0.8)
        ax.scatter([best_epoch], [best_val], color="tab:green", zorder=3, s=36)
        ax.set_title(f"{label} (best val @ epoch {best_epoch})")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss (MSE)")
        ax.legend(loc="upper right")

    fig.tight_layout()
    if save_path:
        d = os.path.dirname(save_path)
        if d:
            os.makedirs(d, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Figure saved to {save_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig, axes


def plot_model_load_timeseries(
    points_df: pd.DataFrame,
    *,
    prediction_col: str,
    model_label: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    actual_col: str = "actual_denorm",
    time_col: str = "time",
    save_path: Optional[str] = None,
    figsize=(14, 4),
    show: bool = True,
):

    plot_df = slice_points_by_time(
        points_df, start_date=start_date, end_date=end_date, time_col=time_col
    )
    t = plot_df[time_col]
    t_start, t_end = t.min(), t.max()

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(t, plot_df[actual_col], color="tab:blue", linewidth=1.5, label="Actual")
    ax.plot(
        t,
        plot_df[prediction_col],
        color="tab:orange",
        linewidth=1.2,
        linestyle="--",
        label=model_label,
    )
    ax.set_title(f"{model_label} vs Actual ({t_start:%Y-%m-%d} ~ {t_end:%Y-%m-%d})")
    ax.set_xlabel("Time")
    ax.set_ylabel("Load (denorm)")
    ax.legend(loc="upper right")
    _format_time_axis(ax, t)
    fig.tight_layout()

    if save_path:
        d = os.path.dirname(save_path)
        if d:
            os.makedirs(d, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Figure saved to {save_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig, ax, plot_df


def plot_models_load_timeseries(
    points_df: pd.DataFrame,
    model_configs,
    *,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    actual_col: str = "actual_denorm",
    time_col: str = "time",
    title: Optional[str] = None,
    save_path: Optional[str] = None,
    figsize=(14, 5),
    show: bool = True,
):
    """Plot actual load and forecasts described by (prediction_column, label) pairs."""
    if not model_configs:
        raise ValueError("model_configs 不能为空")

    plot_df = slice_points_by_time(
        points_df, start_date=start_date, end_date=end_date, time_col=time_col
    )
    t = plot_df[time_col]
    t_start, t_end = t.min(), t.max()

    pred_styles = [
        ("tab:orange", "--", 1.2),
        ("tab:green", "-.", 1.2),
        ("tab:red", ":", 1.3),
        ("tab:purple", "--", 1.1),
    ]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(t, plot_df[actual_col], color="tab:blue", linewidth=1.6, label="Actual")

    for idx, (prediction_col, model_label) in enumerate(model_configs):
        color, linestyle, linewidth = pred_styles[idx % len(pred_styles)]
        ax.plot(
            t,
            plot_df[prediction_col],
            color=color,
            linewidth=linewidth,
            linestyle=linestyle,
            label=model_label,
        )

    ax.set_title(
        title
        if title is not None
        else f"Load Forecast Comparison ({t_start:%Y-%m-%d} ~ {t_end:%Y-%m-%d})"
    )
    ax.set_xlabel("Time")
    ax.set_ylabel("Load (denorm)")
    ax.legend(loc="upper right")
    _format_time_axis(ax, t)
    fig.tight_layout()

    if save_path:
        d = os.path.dirname(save_path)
        if d:
            os.makedirs(d, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Figure saved to {save_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig, ax, plot_df


def _align_twin_yaxis(ax_left, ax_right, left_y=0.0, right_y=0.0, pad_ratio=0.05):
    """Place right_y and left_y at the same vertical screen coordinate."""
    left_min, left_max = ax_left.get_ylim()
    if left_max <= left_min:
        return
    frac = (left_y - left_min) / (left_max - left_min)
    frac = float(np.clip(frac, 1e-3, 1.0 - 1e-3))

    d_min, d_max = ax_right.dataLim.y0, ax_right.dataLim.y1
    d_min = float(min(d_min, right_y))
    d_max = float(max(d_max, right_y))
    if np.isclose(d_min, d_max):
        d_min -= 1e-3
        d_max += 1e-3

    span_lo = (right_y - d_min) / frac
    span_hi = (d_max - right_y) / (1.0 - frac)
    half = max(span_lo, span_hi) * (1.0 + pad_ratio)
    ax_right.set_ylim(right_y - frac * half, right_y + (1.0 - frac) * half)


def plot_discriminator_shap_waterfalls(
    shap_pack: Mapping[str, Any],
    *,
    times=None,
    decisions=None,
    probs=None,
    error_types=None,
    should_use=None,
    max_display: int = 15,
    save_dir: Optional[str] = None,
    prefix: str = "shap_waterfall",
    show: bool = True,
):
    """Plot SHAP waterfalls explaining temperature-use decisions at selected test points."""
    try:
        import shap
    except ImportError as e:
        raise ImportError("需要安装 shap：pip install shap") from e

    explanation = shap_pack["explanation"]
    indices = np.asarray(shap_pack["point_indices"]).reshape(-1)
    n = int(indices.size)
    figs = []

    for i in range(n):
        idx = int(indices[i])
        title_bits = [f"test_idx={idx}"]
        if times is not None:
            title_bits.append(f"time={pd.Timestamp(np.asarray(times).reshape(-1)[i])}")
        if error_types is not None:
            title_bits.append(str(np.asarray(error_types).reshape(-1)[i]))
        if decisions is not None:
            d = bool(np.asarray(decisions).reshape(-1)[i])
            title_bits.append(f"gate={'use_temp' if d else 'restricted'}")
        if should_use is not None:
            s = bool(np.asarray(should_use).reshape(-1)[i])
            title_bits.append(f"should={'use_temp' if s else 'restricted'}")
        if probs is not None:
            title_bits.append(f"prob={float(np.asarray(probs).reshape(-1)[i]):.3f}")

        plt.figure()
        shap.plots.waterfall(explanation[i], max_display=int(max_display), show=False)
        fig = plt.gcf()
        fig.suptitle("SHAP: " + " | ".join(title_bits), fontsize=11, y=1.02)
        fig.tight_layout()

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            path = os.path.join(save_dir, f"{prefix}_idx{idx}.png")
            fig.savefig(path, dpi=150, bbox_inches="tight")
            print(f"Figure saved to {path}")
        if show:
            plt.show()
        else:
            plt.close(fig)
        figs.append(fig)

    return figs


def plot_discriminator_shap_summary(
    shap_pack: Mapping[str, Any],
    *,
    save_path: Optional[str] = None,
    max_display: int = 20,
    show: bool = True,
):
    """Plot a SHAP beeswarm summary for selected test points."""
    try:
        import shap
    except ImportError as e:
        raise ImportError("需要安装 shap：pip install shap") from e

    explanation = shap_pack["explanation"]
    plt.figure()
    shap.plots.beeswarm(explanation, max_display=int(max_display), show=False)
    fig = plt.gcf()
    fig.suptitle("SHAP summary: discriminator use-temperature decision", fontsize=11, y=1.02)
    fig.tight_layout()
    if save_path:
        d = os.path.dirname(save_path)
        if d:
            os.makedirs(d, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Figure saved to {save_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_discriminator_gate_and_mse_delta(
    points_df: pd.DataFrame,
    *,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    time_col: str = "time",
    gate_col: str = "use_temperature",
    mse_delta_col: str = "mse_delta_denorm",
    discriminator_name: Optional[str] = None,
    save_path: Optional[str] = None,
    figsize=(14, 6),
    show: bool = True,
):
    """Show temperature-use decisions above MSE_R - MSE_U; positive differences favor U."""

    plot_df = slice_points_by_time(
        points_df, start_date=start_date, end_date=end_date, time_col=time_col
    )
    t = plot_df[time_col]
    t_start, t_end = t.min(), t.max()
    gate = plot_df[gate_col].astype(float).to_numpy()
    mse_delta = plot_df[mse_delta_col].to_numpy(dtype=np.float64)
    disc_label = (discriminator_name or "discriminator").upper()

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax_gate, ax_mse) = plt.subplots(
        2, 1, figsize=figsize, sharex=True, gridspec_kw={"height_ratios": [1, 2]}
    )

    ax_gate.step(t, gate, where="post", color="tab:green", linewidth=1.2, label=f"{disc_label} gate")
    ax_gate.fill_between(t, 0, gate, step="post", color="tab:green", alpha=0.25)
    ax_gate.set_ylim(-0.05, 1.05)
    ax_gate.set_yticks([0, 1])
    ax_gate.set_yticklabels(["0 (restricted)", "1 (use temp)"])
    ax_gate.set_ylabel("Gate")
    ax_gate.set_title(
        f"{disc_label} Gate vs Actual MSE Delta ({t_start:%Y-%m-%d} ~ {t_end:%Y-%m-%d})"
    )
    ax_gate.legend(loc="upper right", fontsize=9)

    ax_mse.plot(
        t,
        mse_delta,
        color="tab:blue",
        linewidth=1.0,
        alpha=0.9,
        label="MSE_R - MSE_U (denorm)",
    )
    ax_mse.axhline(0.0, color="tab:red", linestyle="--", linewidth=1.0, label="MSE delta = 0")
    ax_mse.fill_between(
        t,
        0,
        1,
        where=gate.astype(bool),
        color="tab:green",
        alpha=0.12,
        transform=ax_mse.get_xaxis_transform(),
        label=f"{disc_label}: use temperature",
    )
    ax_mse.set_ylabel("Restricted MSE - Unrestricted MSE")
    ax_mse.set_xlabel("Time")
    ax_mse.legend(loc="upper right", fontsize=9)
    _format_time_axis(ax_mse, t)

    fig.tight_layout()
    if save_path:
        d = os.path.dirname(save_path)
        if d:
            os.makedirs(d, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Figure saved to {save_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig, (ax_gate, ax_mse), plot_df


def save_forecast_csv(
    path: str,
    forecast_times: np.ndarray,
    predictions: Union[np.ndarray, torch.Tensor],
    targets: Union[np.ndarray, torch.Tensor],
) -> None:
    """Flatten aligned (N, L) arrays into time, prediction, and actual columns."""
    P = _to_numpy(predictions)
    T = _to_numpy(targets)
    Ft = np.asarray(forecast_times)
    if Ft.shape != P.shape or T.shape != P.shape:
        raise ValueError("forecast_times / predictions / targets 形状须一致 [N, pred_len]")
    ft_dt = _forecast_times_to_datetime64_axis(Ft).reshape(-1)
    df = pd.DataFrame(
        {
            "time": pd.to_datetime(ft_dt),
            "prediction": P.reshape(-1),
            "actual": T.reshape(-1),
        }
    )
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Saved CSV: {path}")


_ACTIVE_SEED = 42


def get_active_seed() -> int:
    return int(_ACTIVE_SEED)


def seed_worker(worker_id: int) -> None:
    """Seed each DataLoader worker independently for reproducibility."""
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def dataloader_generator(seed: Optional[int] = None) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(int(get_active_seed() if seed is None else seed))
    return g


def reproducible_dataloader_kwargs(seed: Optional[int] = None) -> dict:
    """Fix DataLoader shuffle order and worker RNG initialization."""
    return {
        "worker_init_fn": seed_worker,
        "generator": dataloader_generator(seed),
    }


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy, and torch at the start of each training stage.
    Set CUBLAS_WORKSPACE_CONFIG before the first torch import/CUDA context.
    Deterministic cuDNN may slow LSTM training; unsupported nondeterministic
    operators must raise instead of silently weakening reproducibility."""
    global _ACTIVE_SEED
    seed = int(seed)
    _ACTIVE_SEED = seed
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    # Match batch thread settings; interop threads can only be set before parallel work starts.
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    cudnn_conv = getattr(torch.backends.cudnn, "conv", None)
    if cudnn_conv is not None and hasattr(cudnn_conv, "fp32_precision"):
        cudnn_conv.fp32_precision = "ieee"
    elif hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = False
    cuda_matmul = getattr(getattr(torch.backends, "cuda", None), "matmul", None)
    if cuda_matmul is not None and hasattr(cuda_matmul, "fp32_precision"):
        cuda_matmul.fp32_precision = "ieee"
    elif cuda_matmul is not None and hasattr(cuda_matmul, "allow_tf32"):
        cuda_matmul.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")
    if hasattr(torch, "use_deterministic_algorithms"):
        # Fail on nondeterministic operators instead of warning and silently changing reproducibility.
        torch.use_deterministic_algorithms(True)

class MeanAbsolutePercentageError(Metric):
    r"""Compute `Mean Absolute Percentage Error`_ (MAPE).

    .. math:: \text{MAPE} = \frac{1}{n}\sum_{i=1}^n\frac{|   y_i - \hat{y_i} |}{\max(\epsilon, | y_i |)}

    Where :math:`y` is a tensor of target values, and :math:`\hat{y}` is a tensor of predictions.

    As input to ``forward`` and ``update`` the metric accepts the following input:

    - ``preds`` (:class:`~torch.Tensor`): Predictions from model
    - ``target`` (:class:`~torch.Tensor`): Ground truth values

    As output of ``forward`` and ``compute`` the metric returns the following output:

    - ``mean_abs_percentage_error`` (:class:`~torch.Tensor`): A tensor with the mean absolute percentage error over
      state

    Args:
        kwargs: Additional keyword arguments, see :ref:`Metric kwargs` for more info.

    Note:
        MAPE output is a non-negative floating point. Best result is ``0.0`` . But it is important to note that,
        bad predictions, can lead to arbitarily large values. Especially when some ``target`` values are close to 0.
        This `MAPE implementation returns`_ a very large number instead of ``inf``.

    Example:
        >>> from torch import tensor
        >>> from torchmetrics.regression import MeanAbsolutePercentageError
        >>> target = tensor([1, 10, 1e6])
        >>> preds = tensor([0.9, 15, 1.2e6])
        >>> mean_abs_percentage_error = MeanAbsolutePercentageError()
        >>> mean_abs_percentage_error(preds, target)
        tensor(0.2667)
    """
    is_differentiable: bool = True
    higher_is_better: bool = False
    full_state_update: bool = False
    plot_lower_bound: float = 0.0

    sum_abs_per_error: torch.Tensor
    total: torch.Tensor

    def __init__(
        self,
        epsilon=1e-6,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        
        self.epsilon = epsilon
        self.add_state("sum_abs_per_error", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        """Update state with predictions and targets."""
        sum_abs_per_error, num_obs = _mean_absolute_percentage_error_update(preds, target, epsilon=self.epsilon)

        self.sum_abs_per_error += sum_abs_per_error
        self.total += num_obs

    def compute(self) -> torch.Tensor:
        """Compute mean absolute percentage error over state."""
        return _mean_absolute_percentage_error_compute(self.sum_abs_per_error, self.total)

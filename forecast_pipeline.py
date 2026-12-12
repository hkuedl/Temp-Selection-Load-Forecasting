"""Train and cache restricted/unrestricted forecasting models."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import joblib
import pandas as pd
import torch

from model_registry import build_forecast_model_kw
from upstream_cache_identity import build_upstream_cache_identity, cache_identity_matches


@dataclass
class BackboneResult:
    """Forecasting models and their training histories."""

    restricted_model: Any
    unrestricted_model: Any
    restricted_history: pd.DataFrame
    unrestricted_history: pd.DataFrame
    loaded_from_cache: bool
    cache_path: str

    def histories_for_plot(self, model_tag: str) -> dict[str, pd.DataFrame]:
        return {
            f"restricted_{model_tag}": self.restricted_history,
            f"unrestricted_{model_tag}": self.unrestricted_history,
        }


def build_forecast_train_kwargs(
    args: Any,
    model_tag: str,
    *,
    use_his_temp: bool,
    device: torch.device,
) -> dict[str, Any]:
    return {
        "use_his_temp": use_his_temp,
        "model_kw": build_forecast_model_kw(model_tag, args),
        "patience": args.patience,
        "early_stopping": True,
        "device": device,
        # Statistical baselines ignore neural training parameters.
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "batch_size": args.batch_size,
        "num_epochs": args.num_epochs,
    }


def backbone_cache_path(cache_dir: str, cache_fingerprint: str, model_tag: str) -> str:
    return os.path.join(cache_dir, f"_cache_backbone_v2_{cache_fingerprint}_{model_tag}.joblib")


def _move_forecast_model(model: Any, device: str | torch.device) -> Any:
    return model.to(device) if isinstance(model, torch.nn.Module) else model


def _save_backbones(result: BackboneResult, cache_identity: dict[str, Any]) -> None:
    joblib.dump(
        {
            "restricted_model": _move_forecast_model(result.restricted_model, "cpu"),
            "unrestricted_model": _move_forecast_model(result.unrestricted_model, "cpu"),
            "restricted_history": result.restricted_history,
            "unrestricted_history": result.unrestricted_history,
            "cache_identity": cache_identity,
        },
        result.cache_path,
    )


def train_or_load_backbones(
    *,
    args: Any,
    seed: int,
    model_tag: str,
    train_seq,
    val_seq,
    train_temp_input,
    val_temp_input,
    device: torch.device,
    cache_dir: str,
    cache_fingerprint: str,
) -> BackboneResult:
    """Load a matching cache or train R/U models in the original fixed order."""
    # Import lazily to honor notebook reload(trainer).
    from trainer import train_model

    path = backbone_cache_path(cache_dir, cache_fingerprint, model_tag)
    force_retrain = bool(args.force_retrain)
    identity = build_upstream_cache_identity(args, seed)

    if os.path.exists(path) and not force_retrain:
        payload = joblib.load(path)
        if cache_identity_matches(payload.get("cache_identity"), identity):
            result = BackboneResult(
                restricted_model=_move_forecast_model(payload["restricted_model"], device),
                unrestricted_model=_move_forecast_model(payload["unrestricted_model"], device),
                restricted_history=payload["restricted_history"],
                unrestricted_history=payload["unrestricted_history"],
                loaded_from_cache=True,
                cache_path=path,
            )
            print(f"[cache] Loaded backbone; skipping training: {path}")
            return result
        print(f"[cache] Backbone cache parameters or runtime mismatch; retraining: {path}")

    if force_retrain and os.path.exists(path):
        print(f"[cache] force_retrain=True; ignoring backbone cache: {path}")

    restricted_model, restricted_history = train_model(
        train_seq,
        val_seq,
        model_name=model_tag,
        unrestricted=False,
        desc=f"Train restricted {model_tag.upper()} (early stop, patience={args.patience})",
        **build_forecast_train_kwargs(
            args, model_tag, use_his_temp=args.use_his_temp_restricted, device=device
        ),
    )
    unrestricted_model, unrestricted_history = train_model(
        train_seq,
        val_seq,
        model_name=model_tag,
        unrestricted=True,
        temp_input_train=train_temp_input,
        temp_input_val=val_temp_input,
        desc=f"Train unrestricted {model_tag.upper()} (early stop, patience={args.patience})",
        **build_forecast_train_kwargs(
            args, model_tag, use_his_temp=args.use_his_temp_unrestricted, device=device
        ),
    )
    result = BackboneResult(
        restricted_model=restricted_model,
        unrestricted_model=unrestricted_model,
        restricted_history=restricted_history,
        unrestricted_history=unrestricted_history,
        loaded_from_cache=False,
        cache_path=path,
    )
    _save_backbones(result, identity)
    result.restricted_model = _move_forecast_model(result.restricted_model, device)
    result.unrestricted_model = _move_forecast_model(result.unrestricted_model, device)
    print(f"[cache] Saved trained backbone: {path}")
    return result

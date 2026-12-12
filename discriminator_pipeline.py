"""Train or load temperature discriminators and apply test-set gates."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import torch

from upstream_cache_identity import build_upstream_cache_identity, cache_identity_matches


@dataclass
class DiscriminatorResult:
    """Discriminator outputs reused by rule extraction and evaluation."""

    disc_pack: dict[str, Any]
    pred_r_val: np.ndarray
    pred_u_val: np.ndarray
    disc_labels_val: np.ndarray
    disc_features_val: np.ndarray
    disc_sample_weight: np.ndarray | None
    pred_r_test: np.ndarray
    pred_u_test: np.ndarray
    disc_features_test: np.ndarray
    gate_pack: dict[str, np.ndarray]
    pred_pack: dict[str, np.ndarray]
    loaded_from_cache: bool
    cache_path: str

    def test_summary(self, threshold: float) -> dict[str, float]:
        return {
            "disc_threshold": float(threshold),
            "gate_use_temperature_ratio": float(self.pred_pack["use_temperature"].mean()),
            "mean_prob_use_temperature": float(self.pred_pack["prob_use_temperature"].mean()),
            "oracle_positive_ratio_val": float(self.disc_labels_val.mean()),
        }


def discriminator_cache_path(cache_dir: str, cache_fingerprint: str, disc_tag: str) -> str:
    return os.path.join(cache_dir, f"_cache_disc_v2_{cache_fingerprint}_{disc_tag}.joblib")


def _train_description(args: Any, disc_tag: str) -> str:
    if disc_tag == "xgboost":
        text = f"Train discriminator (XGBOOST, n_estimators={args.xgb_n_estimators}, full val)"
    elif disc_tag == "random_forest":
        text = f"Train discriminator (RANDOM_FOREST, n_estimators={args.rf_n_estimators}, full val)"
    else:
        raise ValueError(f"Unsupported discriminator: {disc_tag!r}")
    if args.disc_use_sample_weight:
        mode = getattr(args, "disc_weight_mode", "log")
        text += f", weight_mode={mode}"
        if mode == "log":
            text += f", alpha={args.disc_weight_alpha:g}"
        elif mode == "cost_sensitive":
            text += f", lambda={getattr(args, 'disc_weight_lambda', 1.0):g}"
    return text


def _train_discriminator(
    *,
    args: Any,
    seed: int,
    device: torch.device,
    disc_tag: str,
    features: np.ndarray,
    labels: np.ndarray,
    sample_weight: np.ndarray | None,
) -> dict[str, Any]:
    # Import lazily to honor notebook reload(trainer).
    from trainer import train_discriminator

    return train_discriminator(
        features,
        labels,
        discriminator_name=disc_tag,
        xgb_n_estimators=args.xgb_n_estimators,
        xgb_max_depth=args.xgb_max_depth,
        xgb_learning_rate=args.xgb_learning_rate,
        xgb_subsample=args.xgb_subsample,
        xgb_colsample_bytree=args.xgb_colsample_bytree,
        xgb_reg_lambda=args.xgb_reg_lambda,
        rf_n_estimators=args.rf_n_estimators,
        rf_max_depth=args.rf_max_depth,
        rf_min_samples_split=args.rf_min_samples_split,
        rf_min_samples_leaf=args.rf_min_samples_leaf,
        rf_max_features=args.rf_max_features,
        rf_bootstrap=args.rf_bootstrap,
        rf_max_samples=args.rf_max_samples,
        rf_n_jobs=args.rf_n_jobs,
        rf_class_weight=None if args.rf_class_weight == "none" else args.rf_class_weight,
        random_state=seed,
        device=device,
        sample_weight=sample_weight,
        desc=_train_description(args, disc_tag),
    )


def run_discriminator_pipeline(
    *,
    args: Any,
    seed: int,
    device: torch.device,
    disc_tag: str,
    val_seq,
    test_seq,
    restricted_model: Any,
    unrestricted_model: Any,
    val_temperature: np.ndarray,
    test_temperature: np.ndarray,
    use_his_temp: bool,
    cache_dir: str,
    cache_fingerprint: str,
) -> DiscriminatorResult:
    from trainer import (
        apply_discriminator_gate,
        build_discriminator_features,
        build_log_sample_weights,
        build_oracle_cost_sensitive_labels,
        build_oracle_use_temperature_labels,
        predict_discriminator,
        predict_model,
    )

    pred_r_val, _, _ = predict_model(
        restricted_model, val_seq, device=device, batch_size=args.eval_batch_size
    )
    pred_u_val, _, _ = predict_model(
        unrestricted_model,
        val_seq,
        temp_input=val_temperature,
        device=device,
        batch_size=args.eval_batch_size,
    )
    disc_labels_val = build_oracle_use_temperature_labels(
        pred_r_val, pred_u_val, val_seq["load_target"]
    )
    disc_features_val = build_discriminator_features(
        val_seq,
        val_temperature,
        pred_r=pred_r_val,
        pred_u=pred_u_val,
        use_his_temp=use_his_temp,
    )
    disc_sample_weight = None
    if args.disc_use_sample_weight:
        # Legacy callers without a weight mode retain logarithmic weighting.
        weight_mode = getattr(args, "disc_weight_mode", "log")
        if weight_mode == "cost_sensitive":
            weight_lambda = float(getattr(args, "disc_weight_lambda", 1.0))
            if not np.isfinite(weight_lambda) or not 0.0 <= weight_lambda <= 1.0:
                raise ValueError("disc_weight_lambda 必须是 [0, 1] 内的有限数")
            cost_pack = build_oracle_cost_sensitive_labels(
                pred_r_val, pred_u_val, val_seq["load_target"]
            )
            disc_sample_weight = cost_pack["sample_weight"]
            # Equal R/U errors must not give the estimator all-zero sample weights.
            if not np.any(disc_sample_weight > 0):
                disc_sample_weight = np.ones_like(disc_sample_weight)
            disc_sample_weight = (
                (1.0 - weight_lambda) + weight_lambda * disc_sample_weight
            ).astype(np.float32)
        elif weight_mode == "log":
            disc_sample_weight = build_log_sample_weights(
                pred_r_val, pred_u_val, val_seq["load_target"], alpha=args.disc_weight_alpha
            )
        else:
            raise ValueError(f"未知 disc_weight_mode: {weight_mode}")
        print(
            f"[sample_weight] mode={weight_mode}, "
            f"mean={disc_sample_weight.mean():.6g}, "
            f"p50={np.median(disc_sample_weight):.6g}, "
            f"p99={np.quantile(disc_sample_weight, 0.99):.6g}, "
            f"max={disc_sample_weight.max():.6g}"
        )

    path = discriminator_cache_path(cache_dir, cache_fingerprint, disc_tag)
    identity = build_upstream_cache_identity(args, seed)
    disc_pack = None
    loaded_from_cache = False
    if os.path.exists(path) and not args.force_retrain:
        cached_pack = joblib.load(path)
        if cache_identity_matches(cached_pack.get("cache_identity"), identity):
            disc_pack = cached_pack
            loaded_from_cache = True
            print(f"[cache] Loaded discriminator; skipping training: {path}")
        else:
            print(f"[cache] Discriminator cache parameters or runtime mismatch; retraining: {path}")
    if disc_pack is None:
        if args.force_retrain and os.path.exists(path):
            print(f"[cache] force_retrain=True; ignoring discriminator cache: {path}")
        disc_pack = _train_discriminator(
            args=args,
            seed=seed,
            device=device,
            disc_tag=disc_tag,
            features=disc_features_val,
            labels=disc_labels_val,
            sample_weight=disc_sample_weight,
        )
        disc_pack["cache_identity"] = identity
        joblib.dump(disc_pack, path)
        print(f"[cache] Saved trained discriminator: {path}")

    pred_r_test, _, _ = predict_model(
        restricted_model, test_seq, device=device, batch_size=args.eval_batch_size
    )
    pred_u_test, _, _ = predict_model(
        unrestricted_model,
        test_seq,
        temp_input=test_temperature,
        device=device,
        batch_size=args.eval_batch_size,
    )
    disc_features_test = build_discriminator_features(
        test_seq,
        test_temperature,
        pred_r=pred_r_test,
        pred_u=pred_u_test,
        use_his_temp=use_his_temp,
    )
    gate_pack = predict_discriminator(
        disc_pack,
        disc_features_test,
        device=device,
        batch_size=args.eval_batch_size,
        threshold=args.disc_threshold,
    )
    pred_pack = apply_discriminator_gate(
        pred_r=pred_r_test, pred_u=pred_u_test, gate_pack=gate_pack
    )
    return DiscriminatorResult(
        disc_pack=disc_pack,
        pred_r_val=pred_r_val,
        pred_u_val=pred_u_val,
        disc_labels_val=disc_labels_val,
        disc_features_val=disc_features_val,
        disc_sample_weight=disc_sample_weight,
        pred_r_test=pred_r_test,
        pred_u_test=pred_u_test,
        disc_features_test=disc_features_test,
        gate_pack=gate_pack,
        pred_pack=pred_pack,
        loaded_from_cache=loaded_from_cache,
        cache_path=path,
    )

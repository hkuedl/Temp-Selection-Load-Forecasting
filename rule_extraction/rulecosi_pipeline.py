"""Post-hoc RuleCOSI+ extraction, caching, and prediction gating."""

from __future__ import annotations

import os
import hashlib
from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd


SUPPORTED_DISCRIMINATORS = {"random_forest", "xgboost"}


@dataclass
class RuleCOSIResult:
    """Rule extraction results; optional outputs remain None when extraction is disabled or unsupported."""

    pack: dict[str, Any] | None = None
    val_gate_pack: dict[str, np.ndarray] | None = None
    gate_pack: dict[str, np.ndarray] | None = None
    pred_pack: dict[str, np.ndarray] | None = None
    rules_df: pd.DataFrame | None = None
    outdir: str | None = None
    tag: str | None = None
    cache_path: str | None = None
    loaded_from_cache: bool = False
    skipped_reason: str | None = None

    @property
    def enabled(self) -> bool:
        return self.pack is not None

    def test_summary(self, *, discriminator_name: str, base_gate: dict[str, np.ndarray]) -> dict[str, Any]:
        if not self.enabled or self.gate_pack is None or self.rules_df is None or self.outdir is None:
            raise RuntimeError("RuleCOSI+ 未运行，不能生成摘要")
        return {
            "base_discriminator": discriminator_name,
            "n_rules": len(self.rules_df),
            "gate_use_temperature_ratio": float(self.gate_pack["use_temperature"].mean()),
            "rule_forest_agreement_ratio": float(
                (self.gate_pack["use_temperature"] == base_gate["use_temperature"]).mean()
            ),
            "rules_path": os.path.join(self.outdir, "rules.csv"),
        }


def rulecosi_tag(args: Any) -> str:
    method = str(getattr(args, "rulecosi_method", "original"))
    if method == "sequence_consistent+pc":
        return (
            f"sc_pc_v1_a{args.rulecosi_conf_threshold:g}"
            f"b{args.rulecosi_cov_threshold:g}"
            f"c{args.rulecosi_confidence_level:g}"
            f"_sel{args.rulecosi_sc_select_order}"
            f"_eq{int(bool(args.rulecosi_sc_equivalent_prune))}_strict_complexity"
        )
    if method == "utility_aware":
        return (
            f"ua_v1_a{args.rulecosi_conf_threshold:g}"
            f"b{args.rulecosi_cov_threshold:g}"
            f"c{args.rulecosi_confidence_level:g}"
            f"_sel{args.rulecosi_sc_select_order}"
            f"_eq{int(bool(args.rulecosi_sc_equivalent_prune))}"
        )
    if method == "sequence_consistent":
        return (
            f"sc_v1_a{args.rulecosi_conf_threshold:g}"
            f"b{args.rulecosi_cov_threshold:g}"
            f"c{args.rulecosi_confidence_level:g}"
            f"_sel{args.rulecosi_sc_select_order}"
            f"_eq{int(bool(args.rulecosi_sc_equivalent_prune))}"
        )
    return (
        f"rc_a{args.rulecosi_conf_threshold:g}"
        f"b{args.rulecosi_cov_threshold:g}"
        f"c{args.rulecosi_confidence_level:g}"
        f"_{args.rulecosi_rule_order}"
    )


def _expected_config(
    args: Any, seed: int, source_upstream_cache_fingerprint: str
) -> dict[str, Any]:
    """Bind rule-cache identity to both rule parameters and the fitted upstream models.
    Different backbone/discriminator cache keys can produce different candidates and rule order."""
    source_fingerprint = str(source_upstream_cache_fingerprint)
    method = str(getattr(args, "rulecosi_method", "original"))
    if method == "sequence_consistent+pc":
        from copy import copy
        sc_args = copy(args)
        sc_args.rulecosi_method = "sequence_consistent"
        config = _expected_config(sc_args, seed, source_fingerprint)
        config.update(
            method="sequence_consistent+pc", method_version="sc_pc_v1",
            pc_strategy="complexity", pc_constraint="strict",
            pc_error="MAPE_original_load_units_eps_1e-8",
            pc_delta_tolerance_pp=1e-10, pc_mape_tolerance_pp=1e-6,
        )
        return config
    if method == "utility_aware":
        return {
            "method": "utility_aware",
            "method_version": "ua_v1",
            "gain_weight_scheme": "1_plus_abs_gain_over_mean_abs_gain",
            "gain_error": "MAPE_original_load_units_eps_1e-8",
            "conf_threshold": float(args.rulecosi_conf_threshold),
            "cov_threshold": float(args.rulecosi_cov_threshold),
            "c": float(args.rulecosi_confidence_level),
            "selection_order": str(args.rulecosi_sc_select_order),
            "equivalent_prune": bool(args.rulecosi_sc_equivalent_prune),
            "random_state": int(seed),
            "source_upstream_cache_fingerprint": source_fingerprint,
            "upstream_identity_schema": 2,
            "hash_stable_order": 1,
        }
    if method == "sequence_consistent":
        return {
            "method": "sequence_consistent",
            "method_version": "sc_v1",
            "conf_threshold": float(args.rulecosi_conf_threshold),
            "cov_threshold": float(args.rulecosi_cov_threshold),
            "c": float(args.rulecosi_confidence_level),
            "selection_order": str(args.rulecosi_sc_select_order),
            "equivalent_prune": bool(args.rulecosi_sc_equivalent_prune),
            "random_state": int(seed),
            "source_upstream_cache_fingerprint": source_fingerprint,
            "upstream_identity_schema": 2,
            "hash_stable_order": 1,
        }
    return {
        "conf_threshold": float(args.rulecosi_conf_threshold),
        "cov_threshold": float(args.rulecosi_cov_threshold),
        "c": float(args.rulecosi_confidence_level),
        "rule_order": str(args.rulecosi_rule_order),
        "random_state": int(seed),
        "source_upstream_cache_fingerprint": source_fingerprint,
        "upstream_identity_schema": 2,
        "hash_stable_order": 1,
    }


def _cache_matches(
    pack: dict[str, Any], *, disc_tag: str, feature_names: list[str], config: dict[str, Any]
) -> bool:
    cached_config = pack.get("config", {})
    return (
        pack.get("discriminator_name") == str(disc_tag).lower()
        and pack.get("feature_names") == feature_names
        and all(cached_config.get(key) == value for key, value in config.items())
    )


def _physical_context(data_module: Any) -> dict[str, Any]:
    return {
        "load_mean": float(data_module.load_scaler.mean_[0]),
        "load_scale": float(data_module.load_scaler.scale_[0]),
        "temp_mean": float(data_module.temp_scaler.mean_[0]),
        "temp_scale": float(data_module.temp_scaler.scale_[0]),
        "load_unit": "原始负荷单位",
    }


def run_rulecosi_pipeline(
    *,
    args: Any,
    seed: int,
    disc_tag: str,
    disc_pack: dict[str, Any],
    disc_labels_val: np.ndarray,
    disc_features_val: np.ndarray,
    disc_features_test: np.ndarray,
    val_seq: dict[str, Any],
    use_his_temp: bool,
    pred_r_test: np.ndarray,
    pred_u_test: np.ndarray,
    base_gate_pack: dict[str, np.ndarray],
    data_module: Any,
    cache_dir: str,
    cache_fingerprint: str,
    source_upstream_cache_fingerprint: str,
    pred_r_val: np.ndarray | None = None,
    pred_u_val: np.ndarray | None = None,
) -> RuleCOSIResult:
    n_classes = int(np.unique(disc_labels_val).size)
    if not args.use_rulecosi or disc_tag not in SUPPORTED_DISCRIMINATORS or n_classes != 2:
        reason = (
            f"use_rulecosi={args.use_rulecosi}, discriminator={disc_tag}, "
            f"n_val_classes={n_classes}"
        )
        print(f"RuleCOSI+ skipped: {reason}")
        return RuleCOSIResult(skipped_reason=reason)

    # Import lazily to honor notebook module reloads.
    from .rulecosi_gating import (
        compact_rulecosi_for_inference,
        export_rulecosi_rules,
        predict_rulecosi_gate,
        train_sequence_consistent_rulecosi_gate,
        train_rulecosi_gate,
        train_utility_aware_rulecosi_gate,
    )
    from trainer import apply_discriminator_gate, build_discriminator_feature_names

    feature_names = build_discriminator_feature_names(
        val_seq,
        use_his_temp=use_his_temp,
        calendar_encoding=args.calendar_encoding,
        use_holiday=args.use_holiday,
    )
    tag = rulecosi_tag(args)
    method = str(getattr(args, "rulecosi_method", "original"))
    config = _expected_config(args, seed, source_upstream_cache_fingerprint)
    gain_weights = None
    gain_summary = None
    pc_values = None
    if method == "sequence_consistent+pc":
        if pred_r_val is None or pred_u_val is None:
            raise ValueError("sequence_consistent+pc 需要验证集 pred_r_val 和 pred_u_val，不能用测试集预测代替")
        from temperature_inputs import denormalize_load_np
        from .rulecosi_gating import _standardize_apply
        from .performance_constrained_rulecosi import pc_validation_fingerprint

        pc_values = tuple(denormalize_load_np(data_module, a) for a in
                          (val_seq["load_target"], pred_r_val, pred_u_val))
        config["pc_validation_sha256"] = pc_validation_fingerprint(
            _standardize_apply(disc_features_val, disc_pack["feature_mean"], disc_pack["feature_scale"]),
            disc_labels_val, *pc_values,
        )
    if method == "utility_aware":
        if pred_r_val is None or pred_u_val is None:
            raise ValueError("utility_aware 需要验证集预测 pred_r_val 和 pred_u_val，不能使用测试集预测代替")
        from temperature_inputs import denormalize_load_np
        from .utility_aware_rulecosi import build_gain_weights

        gain_weights, gain_summary = build_gain_weights(
            denormalize_load_np(data_module, val_seq["load_target"]),
            denormalize_load_np(data_module, pred_r_val),
            denormalize_load_np(data_module, pred_u_val),
        )
        config["gain_weights_sha256"] = hashlib.sha256(
            gain_weights.astype("<f8").tobytes()
        ).hexdigest()
    outdir = os.path.join(cache_dir, f"rulecosi_{tag}")
    os.makedirs(outdir, exist_ok=True)
    cache_prefix = "_cache_rulecosi_sc" if method == "sequence_consistent" else "_cache_rulecosi"
    if method == "utility_aware":
        cache_prefix = "_cache_rulecosi_ua"
    if method == "sequence_consistent+pc":
        cache_prefix = "_cache_rulecosi_sc_pc"
    cache_path = os.path.join(outdir, f"{cache_prefix}_{cache_fingerprint}.joblib")
    pack = None
    loaded_from_cache = False

    if os.path.exists(cache_path) and not args.force_retrain:
        try:
            cached_pack = joblib.load(cache_path)
            if _cache_matches(
                cached_pack,
                disc_tag=disc_tag,
                feature_names=list(feature_names),
                config=config,
            ):
                pack = cached_pack
                loaded_from_cache = True
                print(f"[cache] Loaded RuleCOSI+; skipping extraction: {cache_path}")
            else:
                print(f"[cache] RuleCOSI+ cache configuration mismatch; extracting again: {cache_path}")
        except Exception as exc:
            print(f"[cache] Cannot read RuleCOSI+ cache; extracting again: {exc}")

    if args.force_retrain and os.path.exists(cache_path):
        print(f"[cache] force_retrain=True; ignoring RuleCOSI+ cache: {cache_path}")

    if pack is None:
        if method == "utility_aware":
            pack = train_utility_aware_rulecosi_gate(
                disc_pack,
                disc_features_val,
                disc_labels_val,
                gain_weights=gain_weights,
                discriminator_name=disc_tag,
                feature_names=feature_names,
                conf_threshold=args.rulecosi_conf_threshold,
                cov_threshold=args.rulecosi_cov_threshold,
                c=args.rulecosi_confidence_level,
                selection_order=args.rulecosi_sc_select_order,
                equivalent_prune=args.rulecosi_sc_equivalent_prune,
                random_state=seed,
            )
            pack["config"].update(config)
            pack["gain_weight_summary"] = gain_summary
        elif method == "sequence_consistent+pc":
            from .performance_constrained_rulecosi import simplify_sequence_consistent_gate
            # Extract with the unchanged SC implementation; no write to the SC directory.
            baseline = train_sequence_consistent_rulecosi_gate(
                disc_pack, disc_features_val, disc_labels_val,
                discriminator_name=disc_tag, feature_names=feature_names,
                conf_threshold=args.rulecosi_conf_threshold,
                cov_threshold=args.rulecosi_cov_threshold,
                c=args.rulecosi_confidence_level,
                selection_order=args.rulecosi_sc_select_order,
                equivalent_prune=args.rulecosi_sc_equivalent_prune,
                random_state=seed,
            )
            compact_rulecosi_for_inference(baseline)
            pack = simplify_sequence_consistent_gate(
                baseline, disc_features_val, disc_labels_val, *pc_values,
            )
            pack["config"].update(config)
        elif method == "sequence_consistent":
            pack = train_sequence_consistent_rulecosi_gate(
                disc_pack,
                disc_features_val,
                disc_labels_val,
                discriminator_name=disc_tag,
                feature_names=feature_names,
                conf_threshold=args.rulecosi_conf_threshold,
                cov_threshold=args.rulecosi_cov_threshold,
                c=args.rulecosi_confidence_level,
                selection_order=args.rulecosi_sc_select_order,
                equivalent_prune=args.rulecosi_sc_equivalent_prune,
                random_state=seed,
            )
        else:
            pack = train_rulecosi_gate(
                disc_pack,
                disc_features_val,
                disc_labels_val,
                discriminator_name=disc_tag,
                feature_names=feature_names,
                conf_threshold=args.rulecosi_conf_threshold,
                cov_threshold=args.rulecosi_cov_threshold,
                c=args.rulecosi_confidence_level,
                rule_order=args.rulecosi_rule_order,
                random_state=seed,
            )

    # Cache inference-only rules; compact extraction bitmaps and forest state on old-cache hits too.
    compacted = compact_rulecosi_for_inference(pack)
    if not loaded_from_cache or compacted:
        joblib.dump(pack, cache_path, compress=3)
        message = "Saved" if not loaded_from_cache else "Compacted and rewritten"
        print(f"[cache] {message} RuleCOSI+ inference model: {cache_path}")

    if method == "sequence_consistent+pc":
        from .performance_constrained_rulecosi import export_pc_diagnostics
        export_pc_diagnostics(pack, outdir)
    rules_df = export_rulecosi_rules(pack, outdir, physical_context=_physical_context(data_module))
    val_gate_pack = predict_rulecosi_gate(pack, disc_features_val)
    gate_pack = predict_rulecosi_gate(pack, disc_features_test)
    prob = np.clip(gate_pack["prob_use_temperature"], 1e-6, 1.0 - 1e-6)
    gate_pack["logits"] = np.log(prob / (1.0 - prob)).astype(np.float32)
    pred_pack = apply_discriminator_gate(
        pred_r=pred_r_test,
        pred_u=pred_u_test,
        gate_pack=gate_pack,
    )
    result = RuleCOSIResult(
        pack=pack,
        val_gate_pack=val_gate_pack,
        gate_pack=gate_pack,
        pred_pack=pred_pack,
        rules_df=rules_df,
        outdir=outdir,
        tag=tag,
        cache_path=cache_path,
        loaded_from_cache=loaded_from_cache,
    )
    print("=== RuleCOSI+ Gate Summary (test) ===")
    print(pd.DataFrame([result.test_summary(discriminator_name=disc_tag, base_gate=base_gate_pack)]).to_string(index=False))
    return result

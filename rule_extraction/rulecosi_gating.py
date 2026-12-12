"""RuleCOSI+ adapter for the tree-based temperature discriminator.

The adapter deliberately receives an already fitted discriminator rather than
training another ensemble.  This keeps RuleCOSI+ a post-hoc explanation of the
RandomForest/XGBoost gate trained in :mod:`trainer` and guarantees that both
models see the same standardized feature space.
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
import pandas as pd


SUPPORTED_DISCRIMINATORS = {"random_forest", "xgboost"}


def compact_rulecosi_for_inference(rulecosi_pack: dict[str, Any]) -> bool:
    """Discard RuleCOSI extraction state that is unnecessary for inference.

    RuleCOSI keeps one full-sample coverage bitset for every extracted tree
    condition in ``_rule_heuristics._cond_cov_dict``. That is useful while
    rules are combined, but the fitted decision list only needs
    ``simplified_ruleset_`` to run ``predict`` / ``predict_proba``. Retaining
    the extraction state makes an otherwise small inference artifact tens of
    megabytes large.

    The operation is deliberately in-place: callers should invoke it only
    after ``fit`` has completed. ``X_`` is reduced to an empty array rather
    than set to ``None`` because the upstream RuleCOSI ``predict`` method uses
    ``X_.shape[1]`` to validate the incoming feature count.
    """
    model = rulecosi_pack.get("model")
    if model is None or getattr(model, "_inference_compact_v1", False):
        return False

    x_fit = getattr(model, "X_", None)
    if x_fit is not None and getattr(x_fit, "ndim", 0) == 2:
        model.X_ = np.empty((0, x_fit.shape[1]), dtype=np.float32)
    else:
        model.X_ = np.empty(
            (0, len(rulecosi_pack.get("feature_names", []))), dtype=np.float32
        )
    model.y_ = np.empty(0, dtype=np.int64)

    # These fields are only required to extract/combine rules. The final
    # ordered rules are embedded in simplified_ruleset_ and are retained.
    for attr in (
        "base_ensemble",
        "base_ensemble_",
        "_rule_extractor",
        "_rule_heuristics",
        "_global_condition_map",
        "original_rulesets_",
        "_good_combinations",
        "_bad_combinations",
        "gain_weights_",
    ):
        if hasattr(model, attr):
            setattr(model, attr, None)
    model._inference_compact_v1 = True
    return True


def _standardize_apply(features, feature_mean, feature_scale) -> np.ndarray:
    x = np.asarray(features, dtype=np.float32)
    mean = np.asarray(feature_mean, dtype=np.float32)
    scale = np.asarray(feature_scale, dtype=np.float32)
    return ((x - mean) / scale).astype(np.float32)


def _require_rulecosi():
    try:
        from rulecosi import RuleCOSIClassifier
    except ImportError as exc:
        raise ImportError(
            "未安装 RuleCOSI+。请在当前 Python 环境执行：\n"
            "pip install 'git+https://github.com/jobregon1212/rulecosi.git'"
        ) from exc
    return RuleCOSIClassifier


def _unwrap_base_ensemble(disc_pack: dict[str, Any], discriminator_name: str):
    name = str(discriminator_name).lower()
    if name not in SUPPORTED_DISCRIMINATORS:
        raise ValueError(
            f"RuleCOSI+ 仅支持 {sorted(SUPPORTED_DISCRIMINATORS)}，当前为 {name!r}"
        )
    wrapper = disc_pack["model"]
    base_ensemble = getattr(wrapper, "model", None)
    if base_ensemble is None:
        raise RuntimeError("判别器基础集成模型不存在；请先完成 train_discriminator")
    return base_ensemble


def train_rulecosi_gate(
    disc_pack: dict[str, Any],
    features,
    labels,
    *,
    discriminator_name: str,
    feature_names: list[str],
    conf_threshold: float = 0.5,
    cov_threshold: float = 0.01,
    c: float = 0.25,
    rule_order: str = "supp",
    random_state: int = 42,
    verbose: int = 0,
) -> dict[str, Any]:
    """Extract a RuleCOSI+ decision list from a fitted RF or XGBoost gate."""
    _require_rulecosi()
    from .sequence_consistent_rulecosi import HashStableRuleCOSIClassifier
    x = _standardize_apply(features, disc_pack["feature_mean"], disc_pack["feature_scale"])
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    if x.shape[1] != len(feature_names):
        raise ValueError(f"特征名数 {len(feature_names)} 与特征维度 {x.shape[1]} 不一致")

    base_ensemble = _unwrap_base_ensemble(disc_pack, discriminator_name)
    n_estimators = int(getattr(base_ensemble, "n_estimators", 0))

    extractor = HashStableRuleCOSIClassifier(
        base_ensemble=base_ensemble,
        n_estimators=n_estimators,
        cov_threshold=float(cov_threshold),
        conf_threshold=float(conf_threshold),
        c=float(c),
        rule_order=str(rule_order),
        # The upstream XGBoost extractor calls column_names.to_list(); Index also supports RF.
        column_names=pd.Index(feature_names),
        random_state=int(random_state),
        verbose=int(verbose),
    )
    extractor.fit(x, y)
    return {
        "model": extractor,
        "feature_mean": np.asarray(disc_pack["feature_mean"], dtype=np.float32),
        "feature_scale": np.asarray(disc_pack["feature_scale"], dtype=np.float32),
        "feature_names": list(feature_names),
        "discriminator_name": str(discriminator_name).lower(),
        "config": {
            "conf_threshold": float(conf_threshold),
            "cov_threshold": float(cov_threshold),
            "c": float(c),
            "rule_order": str(rule_order),
            "random_state": int(random_state),
        },
    }


def train_sequence_consistent_rulecosi_gate(
    disc_pack: dict[str, Any],
    features,
    labels,
    *,
    discriminator_name: str,
    feature_names: list[str],
    conf_threshold: float = 0.5,
    cov_threshold: float = 0.01,
    c: float = 0.25,
    selection_order: str = "conf",
    equivalent_prune: bool = True,
    random_state: int = 42,
    verbose: int = 0,
) -> dict[str, Any]:
    """Extract a sequence-consistent RuleCOSI+ decision list.

    The upstream ``RuleCOSIClassifier`` remains untouched.  The local subclass
    reuses its extraction/combination machinery while replacing only the final
    ruleset simplification with residual-set selection and generalization.
    """
    from .sequence_consistent_rulecosi import make_sequence_consistent_classifier

    x = _standardize_apply(features, disc_pack["feature_mean"], disc_pack["feature_scale"])
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    if x.shape[1] != len(feature_names):
        raise ValueError(f"特征名数 {len(feature_names)} 与特征维度 {x.shape[1]} 不一致")

    base_ensemble = _unwrap_base_ensemble(disc_pack, discriminator_name)
    n_estimators = int(getattr(base_ensemble, "n_estimators", 0))

    extractor = make_sequence_consistent_classifier(
        selection_order=str(selection_order),
        equivalent_prune=bool(equivalent_prune),
        base_ensemble=base_ensemble,
        n_estimators=n_estimators,
        cov_threshold=float(cov_threshold),
        conf_threshold=float(conf_threshold),
        c=float(c),
        # Do not let upstream code reorder the sequence-consistent decision list.
        rule_order="conf",
        column_names=pd.Index(feature_names),
        random_state=int(random_state),
        verbose=int(verbose),
    )
    extractor.fit(x, y)

    return {
        "model": extractor,
        "feature_mean": np.asarray(disc_pack["feature_mean"], dtype=np.float32),
        "feature_scale": np.asarray(disc_pack["feature_scale"], dtype=np.float32),
        "feature_names": list(feature_names),
        "discriminator_name": str(discriminator_name).lower(),
        "config": {
            "method": "sequence_consistent",
            "method_version": "sc_v1",
            "conf_threshold": float(conf_threshold),
            "cov_threshold": float(cov_threshold),
            "c": float(c),
            "selection_order": str(selection_order),
            "equivalent_prune": bool(equivalent_prune),
            "random_state": int(random_state),
        },
    }


def train_utility_aware_rulecosi_gate(
    disc_pack: dict[str, Any],
    features,
    labels,
    *,
    gain_weights,
    discriminator_name: str,
    feature_names: list[str],
    conf_threshold: float = 0.5,
    cov_threshold: float = 0.01,
    c: float = 0.25,
    selection_order: str = "supp",
    equivalent_prune: bool = True,
    random_state: int = 42,
    verbose: int = 0,
) -> dict[str, Any]:
    """Scheme 2; keep caller-supplied labels and use fit-only gain weights."""
    from .utility_aware_rulecosi import UtilityAwareRuleCOSIClassifier

    x = _standardize_apply(features, disc_pack["feature_mean"], disc_pack["feature_scale"])
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    if x.shape[1] != len(feature_names):
        raise ValueError(f"特征名数 {len(feature_names)} 与特征维度 {x.shape[1]} 不一致")
    base_ensemble = _unwrap_base_ensemble(disc_pack, discriminator_name)
    n_estimators = int(getattr(base_ensemble, "n_estimators", 0))
    extractor = UtilityAwareRuleCOSIClassifier(
        sc_selection_order=str(selection_order),
        sc_equivalent_prune=bool(equivalent_prune),
        base_ensemble=base_ensemble,
        n_estimators=n_estimators,
        cov_threshold=float(cov_threshold),
        conf_threshold=float(conf_threshold),
        c=float(c),
        rule_order="conf",
        column_names=pd.Index(feature_names),
        random_state=int(random_state),
        verbose=int(verbose),
    )
    extractor.fit(x, y, gain_weights=gain_weights)
    return {
        "model": extractor,
        "feature_mean": np.asarray(disc_pack["feature_mean"], dtype=np.float32),
        "feature_scale": np.asarray(disc_pack["feature_scale"], dtype=np.float32),
        "feature_names": list(feature_names),
        "discriminator_name": str(discriminator_name).lower(),
        "config": {
            "method": "utility_aware",
            "method_version": "ua_v1",
            "gain_weight_scheme": "1_plus_abs_gain_over_mean_abs_gain",
            "gain_error": "MAPE_original_load_units_eps_1e-8",
            "conf_threshold": float(conf_threshold),
            "cov_threshold": float(cov_threshold),
            "c": float(c),
            "selection_order": str(selection_order),
            "equivalent_prune": bool(equivalent_prune),
            "random_state": int(random_state),
        },
    }


def _first_matching_rule_ids(extractor, x: np.ndarray) -> np.ndarray:
    """Return 1-based first-fired rule IDs; the final default rule must match all."""
    ids = np.zeros(x.shape[0], dtype=np.int32)
    rules = extractor.simplified_ruleset_.rules
    for rule_id, rule in enumerate(rules, start=1):
        _, matched = rule.predict(x, proba=False)
        take = (ids == 0) & np.asarray(matched, dtype=bool)
        ids[take] = rule_id
    if np.any(ids == 0):
        raise RuntimeError("RuleCOSI+ 决策列表未覆盖全部样本，默认规则缺失")
    return ids


def predict_rulecosi_gate(rulecosi_pack: dict[str, Any], features) -> dict[str, np.ndarray]:
    """Predict the temperature gate with the extracted ordered rule list."""
    x = _standardize_apply(features, rulecosi_pack["feature_mean"], rulecosi_pack["feature_scale"])
    model = rulecosi_pack["model"]
    labels = np.asarray(model.predict(x), dtype=np.int64).reshape(-1)
    proba = np.asarray(model.predict_proba(x), dtype=np.float32)
    classes = np.asarray(model.classes_, dtype=np.int64)
    positive = np.flatnonzero(classes == 1)
    prob_use_temperature = proba[:, positive[0]] if positive.size else np.zeros(len(labels), dtype=np.float32)
    return {
        "use_temperature": labels == 1,
        "prob_use_temperature": prob_use_temperature.astype(np.float32),
        "rule_id": _first_matching_rule_ids(model, x),
    }


_OP_SYMBOLS = {
    "le": "≤",
    "lt": "<",
    "ge": "≥",
    "gt": ">",
    "eq": "=",
    "ne": "≠",
}
_WEEKDAY_NAMES = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]


def _scalar(value) -> float:
    return float(np.asarray(value).reshape(-1)[0])


def _physical_threshold(rulecosi_pack: dict[str, Any], feature_index: int, value: float) -> float:
    """Undo the discriminator-level standardization for one split threshold."""
    mean = np.asarray(rulecosi_pack["feature_mean"], dtype=np.float64).reshape(-1)
    scale = np.asarray(rulecosi_pack["feature_scale"], dtype=np.float64).reshape(-1)
    return float(value * scale[feature_index] + mean[feature_index])


def _calendar_subject(feature_name: str) -> str | None:
    if feature_name.startswith("cal_hour_"):
        return f"预测时刻为 {feature_name.removeprefix('cal_hour_')}:00"
    if feature_name.startswith("cal_weekday_"):
        index = int(feature_name.removeprefix("cal_weekday_"))
        return f"预测日为 {_WEEKDAY_NAMES[index]}" if 0 <= index < 7 else None
    if feature_name == "cal_is_holiday":
        return "预测日为休息日"
    return None


def _render_binary_condition(subject: str, op, threshold: float) -> str | None:
    """Convert a condition over a one-hot feature back to a business statement.

    ``None`` denotes a tautology and is omitted from the rendered rule.
    """
    accepts_zero = bool(op(0.0, threshold))
    accepts_one = bool(op(1.0, threshold))
    if accepts_zero and accepts_one:
        return None
    if accepts_one:
        return subject
    if accepts_zero:
        if subject == "预测日为休息日":
            return "预测日不是休息日"
        return subject.replace("为", "不为", 1)
    return f"[不可满足：{subject}]"


def _render_physical_condition(condition, rulecosi_pack: dict[str, Any], physical_context: dict[str, Any]) -> str | None:
    feature_index = int(condition.att_index)
    feature_name = rulecosi_pack["feature_names"][feature_index]
    threshold = _physical_threshold(rulecosi_pack, feature_index, float(condition.value))
    subject = _calendar_subject(feature_name)
    if subject is not None:
        return _render_binary_condition(subject, condition.op, threshold)

    op_name = condition.op.__name__
    op_symbol = _OP_SYMBOLS.get(op_name, op_name)
    load_mean = float(physical_context["load_mean"])
    load_scale = float(physical_context["load_scale"])
    temp_mean = float(physical_context["temp_mean"])
    temp_scale = float(physical_context["temp_scale"])
    load_unit = str(physical_context.get("load_unit", "原始负荷单位"))

    if feature_name.startswith("load_hist_"):
        value = threshold * load_scale + load_mean
        index = feature_name.removeprefix("load_hist_")
        return f"历史负荷[{index}] {op_symbol} {value:.3f} {load_unit}"
    if feature_name.startswith("temp_hist_"):
        value = threshold * temp_scale + temp_mean
        index = feature_name.removeprefix("temp_hist_")
        return f"历史温度[{index}] {op_symbol} {value:.2f} ℃"
    if feature_name.startswith("temp_fut"):
        value = threshold * temp_scale + temp_mean
        return f"预测温度 {op_symbol} {value:.2f} ℃"
    if feature_name.startswith("pred_delta_u_minus_r"):
        # Both predictions share the load scaler, so the mean cancels in their difference.
        value = threshold * load_scale
        return f"含温预测 − 不含温预测 {op_symbol} {value:.3f} {load_unit}"
    if feature_name == "hour":
        return f"预测小时 {op_symbol} {threshold:.2f}"
    if feature_name == "weekday":
        return f"预测星期索引(周一=0) {op_symbol} {threshold:.2f}"
    return f"{feature_name} {op_symbol} {threshold:.4f}"


def export_rulecosi_physical_rules(
    rulecosi_pack: dict[str, Any],
    out_dir: str,
    *,
    physical_context: dict[str, Any],
) -> pd.DataFrame:
    """Export an ordered RuleCOSI+ list in load/temperature/calendar semantics."""
    model = rulecosi_pack["model"]
    rows = []
    method = str(rulecosi_pack.get("config", {}).get("method", "original"))
    title = (
        "Sequence-Consistent RuleCOSI+ 物理语义规则（固定顺序首条命中即停止）"
        if method == "sequence_consistent"
        else "RuleCOSI+ 物理语义规则（按顺序首条命中即停止）"
    )
    if method == "utility_aware":
        title = "Utility-Aware RuleCOSI+ 物理语义规则（增益加权支持度，固定顺序首条命中即停止）"
    if method == "sequence_consistent+pc":
        title = "SC-PC 物理语义规则（验证 MAPE 严格约束，固定顺序首条命中即停止）"
    text_lines = [
        title,
        "说明：负荷与预测差使用数据原始负荷单位；温度为摄氏度；已省略恒真日历条件。",
        "",
    ]
    sc_stats = {
        int(row["rule_id"]): row
        for row in getattr(model, "sequence_consistent_stats_", [])
    }
    for rule_id, rule in enumerate(model.simplified_ruleset_.rules, start=1):
        rendered = [
            value for _, condition in sorted(rule.A, key=lambda item: item[1].att_index)
            if (value := _render_physical_condition(condition, rulecosi_pack, physical_context)) is not None
        ]
        is_default = len(rule.A) == 0
        if method == "sequence_consistent+pc":
            is_default = bool(rulecosi_pack["sc_pc_entries"][rule_id - 1]["is_original_default"])
        conditions = " 且 ".join(rendered) if rendered else ("默认规则" if is_default else "恒真条件")
        label = int(_scalar(rule.y))
        decision = "使用温度（unrestricted 预测）" if label == 1 else "不使用温度（restricted 预测）"
        row = {
            "rule_id": rule_id,
            "coverage": float(rule.cov),
            "confidence": float(rule.conf),
            "support": float(rule.supp),
            "samples": ",".join(np.asarray(rule.n_samples).astype(str)),
            "is_default_rule": is_default,
            "physical_conditions": conditions,
            "decision_label": label,
            "decision": decision,
        }
        if rule_id in sc_stats:
            row["first_hit_count"] = int(sc_stats[rule_id]["first_hit_count"])
            row["statistics_scope"] = "final_train_first_hit"
            if method == "sequence_consistent+pc":
                row["statistics_scope"] = "pc_validation_first_hit"
                row["is_unconditional"] = len(rule.A) == 0
            if "gain_weighted_support" in sc_stats[rule_id]:
                row["gain_weighted_support"] = float(sc_stats[rule_id]["gain_weighted_support"])
        rows.append(row)
        text_lines.append(
            f"r_{rule_id}（覆盖率={rule.cov:.4f}，置信度={rule.conf:.4f}）：\n"
            f"若 {conditions}，则 {decision}。\n"
        )
    physical_df = pd.DataFrame(rows)
    physical_df.to_csv(
        os.path.join(out_dir, "rules_physical.csv"), index=False, encoding="utf-8-sig"
    )
    with open(os.path.join(out_dir, "rules_physical.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(text_lines))
    return physical_df


def export_rulecosi_rules(
    rulecosi_pack: dict[str, Any],
    out_dir: str,
    *,
    physical_context: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Write original normalized rules and, when supplied, physical semantic rules."""
    os.makedirs(out_dir, exist_ok=True)
    model = rulecosi_pack["model"]
    ruleset = model.simplified_ruleset_
    rules_df = ruleset.print_rules(return_object="dataframe")
    if rulecosi_pack.get("config", {}).get("method") == "sequence_consistent+pc":
        rules_df["is_default_rule"] = [r["is_original_default"] for r in rulecosi_pack["sc_pc_entries"]]
        rules_df["is_unconditional"] = [len(r.A) == 0 for r in ruleset.rules]
    if rulecosi_pack.get("config", {}).get("method") == "utility_aware":
        rules_df["gain_weighted_support"] = [
            float(rule.gain_weighted_supp) for rule in ruleset.rules
        ]
    rules_df.to_csv(os.path.join(out_dir, "rules.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(out_dir, "rules.txt"), "w", encoding="utf-8") as f:
        f.write(ruleset.print_rules(return_object="string"))
    if physical_context is not None:
        export_rulecosi_physical_rules(
            rulecosi_pack, out_dir, physical_context=physical_context
        )
    summary = {
        "discriminator_name": rulecosi_pack["discriminator_name"],
        "n_rules": int(len(ruleset.rules)),
        "combination_time_seconds": float(model.combination_time_),
        "n_combinations": int(model.n_combinations_),
        "train_accuracy": float(ruleset.accuracy_score),
        "train_f1_macro": float(ruleset.f1_score),
        "config": rulecosi_pack["config"],
        "feature_names": rulecosi_pack["feature_names"],
    }
    if hasattr(model, "sequence_consistent_audit_"):
        summary["sequence_consistent_audit"] = model.sequence_consistent_audit_
    if "gain_weight_summary" in rulecosi_pack:
        summary["gain_weight_summary"] = rulecosi_pack["gain_weight_summary"]
    if "pc_summary" in rulecosi_pack:
        summary["performance_constrained_simplification"] = rulecosi_pack["pc_summary"]
    with open(os.path.join(out_dir, "rulecosi_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return rules_df

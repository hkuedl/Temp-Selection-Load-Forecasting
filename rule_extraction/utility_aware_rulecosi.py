"""Utility-aware Proposed: scheme-2 gain support, with unchanged generalization.

Only validation/fit-set errors may supply weights. Targets and forecasts passed
to ``build_gain_weights`` must already be in original load units (MAPE scale).
"""

from __future__ import annotations

import sys

import numpy as np

from .sequence_consistent_rulecosi import SequenceConsistentRuleCOSIClassifier


def build_gain_weights(targets, pred_r, pred_u):
    """Return w=1+|APE_R-APE_U|/mean(|APE_R-APE_U|), or ones at zero gain."""
    y, pr, pu = [np.asarray(a, dtype=np.float64).reshape(-1)
                 for a in (targets, pred_r, pred_u)]
    if y.size == 0 or y.shape != pr.shape or y.shape != pu.shape:
        raise ValueError("Utility-aware 权重需要等长、非空的拟合集真值及 R/U 预测")
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ape_r = np.abs((pr - y) / (y + 1e-8)) * 100.0
        ape_u = np.abs((pu - y) / (y + 1e-8)) * 100.0
        abs_gain = np.abs(ape_r - ape_u)
        mean_abs_gain = float(abs_gain.mean())
    if not np.isfinite(mean_abs_gain):
        raise ValueError("Utility-aware 拟合集 MAPE 增益包含非有限数")
    weights = (np.ones(y.size, dtype=np.float64) if mean_abs_gain == 0.0
               else 1.0 + abs_gain / mean_abs_gain)
    return weights, {
        "scheme": "1_plus_abs_gain_over_mean_abs_gain",
        "error": "MAPE_original_load_units_eps_1e-8",
        "scope": "full_validation_fit_set",
        "n_fit": int(y.size),
        "mean_abs_gain_mape_pp": mean_abs_gain,
        "weight_sum": float(weights.sum()),
        "mean_weight": float(weights.mean()),
        "max_weight": float(weights.max()),
        "zero_gain_fallback": bool(mean_abs_gain == 0.0),
    }


class UtilityAwareRuleCOSIClassifier(SequenceConsistentRuleCOSIClassifier):
    """Change only the primary residual selection key of the current Proposed."""

    def fit(self, X, y, *, gain_weights):
        if self.sc_selection_order != "supp":
            raise ValueError("utility_aware（方案二）要求 rulecosi_sc_select_order='supp'")
        if self.percent_training is not None:
            raise ValueError("utility_aware 要求使用完整规则拟合集，不能设置 percent_training")
        weights = np.asarray(gain_weights, dtype=np.float64).reshape(-1).copy()
        if (weights.size != len(y) or weights.size == 0
                or not np.isfinite(weights).all() or np.any(weights <= 0)):
            raise ValueError("gain_weights 必须与拟合标签等长，且为有限正数")
        self.gain_weights_ = weights
        self.gain_weight_total_ = float(weights.sum())
        if not np.isfinite(self.gain_weight_total_):
            raise ValueError("gain_weights 的总和必须为有限数")
        super().fit(X, y)
        self.sequence_consistent_audit_.update(
            method="utility_aware", utility_aware_version="ua_v1"
        )
        return self

    def _sc_refresh_rule_on_residual(self, rule, residual_mask):
        remainder = super()._sc_refresh_rule_on_residual(rule, residual_mask)
        correct_bits = rule.heuristics_dict["cov_set"][rule.class_index] & residual_mask
        n = len(self.gain_weights_)
        # The inherited heuristics use PythonIntArray: packbits (big bit order)
        # followed by int.from_bytes(..., sys.byteorder). Invert that mapping.
        correct = np.unpackbits(np.frombuffer(
            int(correct_bits).to_bytes((n + 7) // 8, byteorder=sys.byteorder),
            dtype=np.uint8,
        ))[:n].astype(bool)
        rule.gain_weighted_supp = float(
            self.gain_weights_[correct].sum() / self.gain_weight_total_
        )
        return remainder

    def _sc_selection_key(self, rule):
        original = super()._sc_selection_key(rule)
        return (float(rule.gain_weighted_supp),) + original[1:]

    def _sc_refresh_final_statistics(self):
        # Export the final first-hit weighted support, including the default;
        # this runs after selection/generalization/pruning and changes no gates.
        super()._sc_refresh_final_statistics()
        remaining = np.ones(len(self.y_), dtype=bool)
        for rule, stats in zip(self.simplified_ruleset_.rules,
                               self.sequence_consistent_stats_):
            _, matched = rule.predict(self.X_, proba=False)
            matched = np.asarray(matched, dtype=bool)
            correct = remaining & matched & (self.y_ == self.classes_[rule.class_index])
            rule.gain_weighted_supp = float(
                self.gain_weights_[correct].sum() / self.gain_weight_total_
            )
            stats["gain_weighted_support"] = rule.gain_weighted_supp
            remaining &= ~matched

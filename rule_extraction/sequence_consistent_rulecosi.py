"""Sequence-consistent post-processing for RuleCOSI+ decision lists.

The upstream RuleCOSI+ package is deliberately not modified. This module
subclasses its classifier, retains tree-rule extraction/combination/prediction,
and replaces only the ruleset simplification stage.
"""

from __future__ import annotations

import numpy as np

from rulecosi import RuleCOSIClassifier
from rulecosi._rulecosi import _statistical_error_estimate


def condition_order_key(item) -> tuple:
    """Order conditions by content, independently of hashes, condition IDs, or process startup settings."""
    cond = item[1] if isinstance(item, tuple) and len(item) >= 2 and hasattr(item[1], "att_index") else item
    op_name = getattr(getattr(cond, "op", None), "__name__", "")
    return (
        int(cond.att_index),
        str(op_name),
        float(cond.value),
        str(getattr(cond, "str", "")),
    )


class HashStableRuleCOSIClassifier(RuleCOSIClassifier):
    """Replace set-order-dependent upstream choices with stable sorting."""

    def _simplify_conditions(self, conditions):
        grouped: dict[tuple, list] = {}
        for item in conditions:
            cond = item[1] if isinstance(item, tuple) else item
            grouped.setdefault((int(cond.att_index), cond.op.__name__), []).append(item)
        kept = []
        for ( _att_index, op_name), members in grouped.items():
            if len(members) == 1 or op_name not in {"lt", "le", "gt", "ge"}:
                kept.extend(members)
                continue
            if op_name in {"lt", "le"}:
                edge = min(
                    members,
                    key=lambda item: (float(item[1].value), condition_order_key(item)),
                )
            else:
                edge = max(
                    members,
                    key=lambda item: (float(item[1].value), condition_order_key(item)),
                )
            kept.append(edge)
        return frozenset(kept)

    def _remove_opposite_conditions(self, conditions, class_index):
        grouped: dict[int, list] = {}
        for item in conditions:
            cond = item[1]
            grouped.setdefault(int(cond.att_index), []).append(item)
        kept = []
        for members in grouped.values():
            if len(members) == 1:
                kept.extend(members)
                continue
            scored = []
            for item in members:
                cond_id, cond = item[0], item[1]
                support = self._rule_heuristics.get_conditions_heuristics(
                    {(cond_id, cond)}
                )[0]["supp"][class_index]
                scored.append((float(support), condition_order_key(item), item))
            kept.append(max(scored, key=lambda row: (row[0], row[1]))[2])
        return frozenset(kept)

    def _simplify_rulesets(self, ruleset):
        """Use upstream pessimistic-error simplification with content-based condition tie-breaking."""
        for rule in list(ruleset.rules):
            rule.A = self._simplify_conditions(set(rule.A))
            rule.update_string_representation()
            base_line_error = self._compute_pessimistic_error(rule.A, rule.class_index)
            min_error = 0
            while min_error <= base_line_error and len(rule.A) > 0 and base_line_error > 0:
                errors = [
                    (
                        cond,
                        self._compute_pessimistic_error(
                            rule.A.difference({cond}), rule.class_index
                        ),
                        cond[1].str,
                    )
                    for cond in sorted(rule.A, key=condition_order_key)
                ]
                min_error_tup = min(
                    errors,
                    key=lambda tup: (tup[1], tup[2], condition_order_key(tup[0])),
                )
                min_error = min_error_tup[1]
                if min_error <= base_line_error:
                    base_line_error = min_error
                    min_error = 0
                    rule.A = frozenset(set(rule.A).difference({min_error_tup[0]}))
                    rule.update_string_representation()

        self._rule_heuristics.compute_rule_heuristics(ruleset, recompute=True)
        ruleset.rules[:] = [
            rule
            for rule in ruleset.rules
            if 0 < len(rule.A)
            and rule.cov > self.cov_threshold
            and rule.conf > self.conf_threshold
        ]
        self._rule_heuristics.compute_rule_heuristics(ruleset, sequential_covering=True)
        self._sort_ruleset(ruleset)

    def _sort_ruleset(self, ruleset):
        if len(ruleset.rules) == 0:
            return
        primary_first = list(reversed(self._sorting_list))

        def key(rule):
            class_key = ()
            if self.sort_by_class is not None:
                class_key = (self.sort_by_class.index(rule.y.item()),)
            metrics = tuple(-float(getattr(rule, attr)) for attr in primary_first)
            return class_key + metrics + (-len(rule.A), str(rule.str))

        ruleset.rules.sort(key=key)


class SequenceConsistentRuleCOSIClassifier(HashStableRuleCOSIClassifier):
    """RuleCOSI+ whose final list is built and evaluated on residual samples."""

    sequence_consistent_version_ = "sc_v1"

    def __init__(
        self,
        *args,
        sc_selection_order: str = "conf",
        sc_equivalent_prune: bool = True,
        **kwargs,
    ):
        if sc_selection_order not in {"conf", "cov", "supp"}:
            raise ValueError(f"Unsupported sequence-consistent selection order: {sc_selection_order!r}")
        super().__init__(*args, **kwargs)
        self.sc_selection_order = sc_selection_order
        self.sc_equivalent_prune = bool(sc_equivalent_prune)
        self.sequence_consistent_trace_ = []
        self.sequence_consistent_audit_ = {}
        self.sequence_consistent_stats_ = []
        self._sc_current_selected = []

    def fit(self, X, y):
        self.sequence_consistent_trace_ = []
        self.sequence_consistent_audit_ = {
            "method": "sequence_consistent",
            "version": self.sequence_consistent_version_,
            "selection_order": self.sc_selection_order,
            "equivalent_prune": self.sc_equivalent_prune,
            "n_prediction_equivalent_removed": 0,
        }
        super().fit(X, y)
        if self.sc_equivalent_prune:
            self._sc_prediction_equivalent_prune()
        self._sc_refresh_final_statistics()
        return self

    def _sequential_covering_pruning(self, ruleset):
        """Filter candidates without fixing an order before our residual loop."""
        self._rule_heuristics.compute_rule_heuristics(ruleset, recompute=True)
        ruleset.rules[:] = [
            rule for rule in ruleset
            if rule.cov > self.cov_threshold and rule.conf > self.conf_threshold
        ]

    def _sc_refresh_rule_on_residual(self, rule, residual_mask):
        """Set cov/conf/supp on a residual bitset and return its remainder."""
        full_heuristics, _ = self._rule_heuristics.get_conditions_heuristics(rule.A)
        rule.set_heuristics(full_heuristics)
        return self._rule_heuristics.set_rule_heuristics(rule, residual_mask)

    def _sc_residual_bool(self):
        """Return the current residual set as a NumPy mask for generalization."""
        remaining = np.ones(self.X_.shape[0], dtype=bool)
        for rule in self._sc_current_selected:
            _, matched = rule.predict(self.X_, proba=False)
            remaining &= ~np.asarray(matched, dtype=bool)
        return remaining

    def _sc_rule_array_stats(self, rule, residual_bool):
        """Metrics on D_rem, retaining |D| as the coverage denominator."""
        _, matched = rule.predict(self.X_, proba=False)
        first_hit = np.asarray(matched, dtype=bool) & residual_bool
        n_total = int(self.X_.shape[0])
        n_hit = int(first_hit.sum())
        class_value = self.classes_[rule.class_index]
        n_correct = int((self.y_[first_hit] == class_value).sum())
        cov = n_hit / n_total if n_total else 0.0
        conf = n_correct / n_hit if n_hit else 0.0
        supp = n_correct / n_total if n_total else 0.0
        return first_hit, cov, conf, supp, n_correct

    def _sc_pessimistic_error(self, rule, residual_bool):
        first_hit, _, conf, _, _ = self._sc_rule_array_stats(rule, residual_bool)
        n_hit = int(first_hit.sum())
        if n_hit == 0:
            return float("inf")
        return 100.0 * _statistical_error_estimate(
            n_hit, 1.0 - conf, self.alpha_half_
        )

    def _sc_generalize_rule(self, rule, residual_bool):
        """Remove conditions only when residual-set quality remains valid."""
        rule.A = self._simplify_conditions(set(rule.A))
        rule.update_string_representation()
        baseline_error = self._sc_pessimistic_error(rule, residual_bool)
        removed = 0

        while len(rule.A) > 1:
            previous_conditions = rule.A
            trials = []
            for condition in sorted(previous_conditions, key=condition_order_key):
                trial_conditions = frozenset(set(previous_conditions).difference({condition}))
                rule.A = trial_conditions
                rule.update_string_representation()
                _, cov, conf, _, _ = self._sc_rule_array_stats(rule, residual_bool)
                error = self._sc_pessimistic_error(rule, residual_bool)
                trials.append((error, -conf, -cov, condition_order_key(condition), trial_conditions))

            error, _, _, _removed, best_conditions = min(
                trials, key=lambda item: item[:4]
            )
            rule.A = best_conditions
            rule.update_string_representation()
            _, cov, conf, _, _ = self._sc_rule_array_stats(rule, residual_bool)
            if (
                error <= baseline_error
                and cov > self.cov_threshold
                and conf > self.conf_threshold
            ):
                baseline_error = error
                removed += 1
                continue

            rule.A = previous_conditions
            rule.update_string_representation()
            break
        return removed

    def _sc_selection_key(self, rule):
        metrics = {
            "conf": float(rule.conf),
            "cov": float(rule.cov),
            "supp": float(rule.supp),
        }
        primary = self.sc_selection_order
        secondary = [name for name in ("conf", "cov", "supp") if name != primary]
        return tuple(metrics[name] for name in [primary, *secondary]) + (-len(rule.A), rule.str)

    def _simplify_rulesets(self, ruleset):
        """Select → generalize → fix position → remove covered samples."""
        candidates = sorted(ruleset.rules, key=lambda rule: (str(rule.str), -len(rule.A)))
        selected = []
        self._sc_current_selected = selected
        residual = self._rule_heuristics.ones
        round_id = 0

        while candidates:
            eligible = []
            for rule in candidates:
                self._sc_refresh_rule_on_residual(rule, residual)
                if rule.cov > self.cov_threshold and rule.conf > self.conf_threshold:
                    eligible.append(rule)
            if not eligible:
                break

            chosen = max(eligible, key=self._sc_selection_key)
            candidates.remove(chosen)
            residual_before = self._sc_residual_bool()
            _, cov_before, conf_before, supp_before, _ = self._sc_rule_array_stats(
                chosen, residual_before
            )
            conditions_before = len(chosen.A)
            removed_conditions = self._sc_generalize_rule(chosen, residual_before)

            next_residual = self._sc_refresh_rule_on_residual(chosen, residual)
            _, cov_after, conf_after, supp_after, _ = self._sc_rule_array_stats(
                chosen, residual_before
            )
            accepted = cov_after > self.cov_threshold and conf_after > self.conf_threshold
            self.sequence_consistent_trace_.append({
                "round": round_id,
                "selected_by": self.sc_selection_order,
                "remaining_samples_before": int(residual_before.sum()),
                "conditions_before": conditions_before,
                "conditions_after": len(chosen.A),
                "conditions_removed": removed_conditions,
                "coverage_before_generalize": cov_before,
                "confidence_before_generalize": conf_before,
                "support_before_generalize": supp_before,
                "coverage_after_generalize": cov_after,
                "confidence_after_generalize": conf_after,
                "support_after_generalize": supp_after,
                "accepted": bool(accepted),
                "rule": chosen.str,
            })
            round_id += 1
            if not accepted:
                continue

            selected.append(chosen)
            self._sc_current_selected = selected
            residual = next_residual

        ruleset.rules[:] = selected

    def _sc_prediction_equivalent_prune(self):
        """Delete a rule only when fitted-data gate labels stay identical."""
        ruleset = self.simplified_ruleset_
        baseline = np.asarray(self.predict(self.X_)).reshape(-1)
        removed = 0
        index = 0
        while index < len(ruleset.rules):
            rule = ruleset.rules[index]
            if len(rule.A) == 0:  # Retain the final default rule.
                index += 1
                continue
            candidate_rules = list(ruleset.rules)
            candidate_rules.pop(index)
            ruleset.rules[:] = candidate_rules
            candidate_prediction = np.asarray(self.predict(self.X_)).reshape(-1)
            if np.array_equal(candidate_prediction, baseline):
                removed += 1
                continue
            ruleset.rules.insert(index, rule)
            index += 1
        self.sequence_consistent_audit_["n_prediction_equivalent_removed"] = removed

    def _sc_refresh_final_statistics(self):
        """Store export statistics from the final first-match order."""
        remaining = np.ones(self.X_.shape[0], dtype=bool)
        stats = []
        for rule_id, rule in enumerate(self.simplified_ruleset_.rules, start=1):
            _, matched = rule.predict(self.X_, proba=False)
            first_hit = remaining & np.asarray(matched, dtype=bool)
            n_hit = int(first_hit.sum())
            class_counts = np.asarray([
                int((self.y_[first_hit] == class_value).sum())
                for class_value in self.classes_
            ], dtype=np.int64)
            correct = int(class_counts[rule.class_index])
            n_total = int(self.X_.shape[0])
            rule.cov = n_hit / n_total if n_total else 0.0
            rule.conf = correct / n_hit if n_hit else 0.0
            rule.supp = correct / n_total if n_total else 0.0
            rule.n_samples = class_counts
            stats.append({
                "rule_id": rule_id,
                "first_hit_count": n_hit,
                "coverage": float(rule.cov),
                "confidence": float(rule.conf),
                "support": float(rule.supp),
                "is_default_rule": bool(len(rule.A) == 0),
            })
            remaining &= ~np.asarray(matched, dtype=bool)

        nondefault = [row for row in stats if not row["is_default_rule"]]
        self.sequence_consistent_stats_ = stats
        self.sequence_consistent_audit_.update({
            "n_rules_final": len(stats),
            "n_nondefault_rules_final": len(nondefault),
            "n_zero_remaining_coverage": int(sum(row["first_hit_count"] == 0 for row in nondefault)),
            "final_first_hit_coverage_sum": float(sum(row["coverage"] for row in stats)),
            "all_nondefault_rules_reachable": bool(all(row["first_hit_count"] > 0 for row in nondefault)),
        })


def make_sequence_consistent_classifier(
    *, selection_order: str = "conf", equivalent_prune: bool = True, **kwargs
):
    """Instantiate the module-level class so cached artifacts remain pickleable."""
    return SequenceConsistentRuleCOSIClassifier(
        sc_selection_order=selection_order,
        sc_equivalent_prune=equivalent_prune,
        **kwargs,
    )

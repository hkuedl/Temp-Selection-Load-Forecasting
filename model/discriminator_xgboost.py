from __future__ import annotations

from typing import Any

import numpy as np
from xgboost import XGBClassifier


class DiscriminatorXGBoost:
    """XGBoost discriminator for binary (0/1) or ternary (-1/0/1) labels."""

    BACKEND = "xgboost"

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_lambda: float = 1.0,
        random_state: int = 42,
        n_jobs: int = 1,
    ) -> None:
        self.params = dict(
            n_estimators=int(n_estimators),
            max_depth=int(max_depth),
            learning_rate=float(learning_rate),
            subsample=float(subsample),
            colsample_bytree=float(colsample_bytree),
            reg_lambda=float(reg_lambda),
            random_state=int(random_state),
            n_jobs=int(n_jobs),
        )
        self.model: XGBClassifier | None = None
        self.num_classes: int = 2

        self.label_to_class: dict[int, int] | None = None
        self.class_to_label: dict[int, int] | None = None

    @classmethod
    def from_feature_dim(cls, in_dim: int, **kwargs: Any) -> "DiscriminatorXGBoost":
        _ = int(in_dim)
        n_estimators = kwargs.pop("n_estimators", kwargs.pop("num_epochs", 100))
        max_depth = kwargs.pop("max_depth", kwargs.pop("xgb_max_depth", 6))
        learning_rate = kwargs.pop("learning_rate", kwargs.pop("xgb_learning_rate", 0.1))
        subsample = kwargs.pop("subsample", kwargs.pop("xgb_subsample", 0.8))
        colsample_bytree = kwargs.pop(
            "colsample_bytree", kwargs.pop("xgb_colsample_bytree", 0.8)
        )
        reg_lambda = kwargs.pop("reg_lambda", kwargs.pop("xgb_reg_lambda", 1.0))
        random_state = kwargs.pop("random_state", 42)
        n_jobs = kwargs.pop("n_jobs", 1)
        return cls(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            reg_lambda=reg_lambda,
            random_state=random_state,
            n_jobs=n_jobs,
        )

    def fit(self, x: np.ndarray, y: np.ndarray, sample_weight=None) -> "DiscriminatorXGBoost":
        x_arr = np.asarray(x, dtype=np.float32)
        y_raw = np.asarray(y).reshape(-1)

        uniq = np.unique(y_raw.astype(np.int64))
        self.label_to_class = {int(lab): i for i, lab in enumerate(uniq.tolist())}
        self.class_to_label = {i: int(lab) for lab, i in self.label_to_class.items()}
        self.num_classes = int(len(uniq))
        y_cls = np.asarray([self.label_to_class[int(v)] for v in y_raw], dtype=np.int32)

        if self.num_classes <= 2:
            self.model = XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                **self.params,
            )
        else:
            self.model = XGBClassifier(
                objective="multi:softprob",
                eval_metric="mlogloss",
                num_class=self.num_classes,
                **self.params,
            )
        if sample_weight is not None:
            w = np.asarray(sample_weight, dtype=np.float32).reshape(-1)
            self.model.fit(x_arr, y_cls, sample_weight=w)
        else:
            self.model.fit(x_arr, y_cls)
        return self

    def predict_proba_positive(self, x: np.ndarray) -> np.ndarray:
        """Return binary positive-class probabilities; use predict_proba/predict_labels for ternary gating."""
        if self.num_classes > 2:
            raise ValueError("Use predict_proba or predict_labels for ternary gating")
        x_arr = np.asarray(x, dtype=np.float32)
        return self.model.predict_proba(x_arr)[:, 1].astype(np.float32)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float32)
        return np.asarray(self.model.predict_proba(x_arr), dtype=np.float32)

    def predict_labels(self, x: np.ndarray) -> np.ndarray:
        """Predict original labels: 0/1 for binary gating or -1/0/1 for ternary gating."""
        x_arr = np.asarray(x, dtype=np.float32)
        cls_pred = np.asarray(self.model.predict(x_arr), dtype=np.int64).reshape(-1)
        return np.asarray([self.class_to_label[int(c)] for c in cls_pred], dtype=np.int64)

    def predict_logits(self, x: np.ndarray) -> np.ndarray:
        if self.num_classes > 2:

            proba = np.clip(self.predict_proba(x), 1e-6, 1.0)
            return np.log(proba).astype(np.float32)
        prob = np.clip(self.predict_proba_positive(x), 1e-6, 1.0 - 1e-6)
        return np.log(prob / (1.0 - prob)).astype(np.float32)

    def save(self, path: str) -> None:
        self.model.save_model(path)


DiscriminatorModel = DiscriminatorXGBoost

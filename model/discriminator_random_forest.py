from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier


def _none_if_sentinel(value, *, sentinel=-1):
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() in ("none", "null", ""):
        return None
    if isinstance(value, (int, float)) and int(value) == int(sentinel) and float(value) == float(sentinel):
        return None
    return value


class DiscriminatorRandomForest:
    """RandomForest binary discriminator for labels 0 and 1."""

    BACKEND = "random_forest"

    def __init__(
        self,
        *,
        n_estimators: int = 300,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: str | None = "sqrt",
        bootstrap: bool = True,
        max_samples: float | int | None = None,
        n_jobs: int = 1,
        class_weight: str | None = None,
        random_state: int = 42,
    ) -> None:
        max_features_val = _none_if_sentinel(max_features, sentinel=-1)
        if isinstance(max_features_val, str) and max_features_val.lower() == "none":
            max_features_val = None
        class_weight_val = _none_if_sentinel(class_weight, sentinel=-1)
        if isinstance(class_weight_val, str) and class_weight_val.lower() in ("none", "null"):
            class_weight_val = None
        self.params = dict(
            n_estimators=int(n_estimators),
            max_depth=_none_if_sentinel(max_depth, sentinel=-1),
            min_samples_split=int(min_samples_split),
            min_samples_leaf=int(min_samples_leaf),
            max_features=max_features_val,
            bootstrap=bool(bootstrap),
            max_samples=_none_if_sentinel(max_samples, sentinel=-1),
            n_jobs=int(n_jobs),
            class_weight=class_weight_val,
            random_state=int(random_state),
        )
        if not bool(bootstrap):
            self.params["max_samples"] = None
        self.model: RandomForestClassifier | None = None
        self.num_classes: int = 2
        self.label_to_class: dict[int, int] | None = None
        self.class_to_label: dict[int, int] | None = None

    @classmethod
    def from_feature_dim(cls, in_dim: int, **kwargs: Any) -> "DiscriminatorRandomForest":
        _ = int(in_dim)
        n_estimators = kwargs.pop("n_estimators", kwargs.pop("rf_n_estimators", 300))
        max_depth = kwargs.pop("max_depth", kwargs.pop("rf_max_depth", -1))
        min_samples_split = kwargs.pop(
            "min_samples_split", kwargs.pop("rf_min_samples_split", 2)
        )
        min_samples_leaf = kwargs.pop(
            "min_samples_leaf", kwargs.pop("rf_min_samples_leaf", 1)
        )
        max_features = kwargs.pop("max_features", kwargs.pop("rf_max_features", "sqrt"))
        bootstrap = kwargs.pop("bootstrap", kwargs.pop("rf_bootstrap", True))
        max_samples = kwargs.pop("max_samples", kwargs.pop("rf_max_samples", -1))
        n_jobs = kwargs.pop("n_jobs", kwargs.pop("rf_n_jobs", 1))
        class_weight = kwargs.pop("class_weight", kwargs.pop("rf_class_weight", None))
        random_state = kwargs.pop("random_state", 42)
        return cls(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            bootstrap=bootstrap,
            max_samples=max_samples,
            n_jobs=n_jobs,
            class_weight=class_weight,
            random_state=random_state,
        )

    def fit(self, x: np.ndarray, y: np.ndarray, sample_weight=None) -> "DiscriminatorRandomForest":
        x_arr = np.asarray(x, dtype=np.float32)
        y_raw = np.asarray(y).reshape(-1)
        uniq = np.unique(y_raw.astype(np.int64))
        self.label_to_class = {int(lab): i for i, lab in enumerate(uniq.tolist())}
        self.class_to_label = {i: int(lab) for lab, i in self.label_to_class.items()}
        self.num_classes = int(len(uniq))
        y_cls = np.asarray([self.label_to_class[int(v)] for v in y_raw], dtype=np.int32)
        self.model = RandomForestClassifier(**self.params)
        if sample_weight is not None:
            w = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
            self.model.fit(x_arr, y_cls, sample_weight=w)
        else:
            self.model.fit(x_arr, y_cls)
        return self

    def predict_proba_positive(self, x: np.ndarray) -> np.ndarray:
        if self.num_classes > 2:
            raise ValueError("RandomForest positive-class probabilities require binary labels")
        x_arr = np.asarray(x, dtype=np.float32)
        proba = np.asarray(self.model.predict_proba(x_arr), dtype=np.float32)

        if proba.shape[1] == 1:
            only_cls = int(self.model.classes_[0])
            only_label = int(self.class_to_label.get(only_cls, only_cls))
            out = np.ones((proba.shape[0],), dtype=np.float32) if only_label == 1 else np.zeros(
                (proba.shape[0],), dtype=np.float32
            )
            return out
        pos_col = None
        for i, cls_id in enumerate(self.model.classes_):
            if int(self.class_to_label.get(int(cls_id), cls_id)) == 1:
                pos_col = i
                break
        if pos_col is None:
            pos_col = 1 if proba.shape[1] > 1 else 0
        return proba[:, pos_col].astype(np.float32)

    def predict_logits(self, x: np.ndarray) -> np.ndarray:
        prob = np.clip(self.predict_proba_positive(x), 1e-6, 1.0 - 1e-6)
        return np.log(prob / (1.0 - prob)).astype(np.float32)

    def save(self, path: str) -> None:
        if self.model is None:
            raise RuntimeError("Call fit before saving DiscriminatorRandomForest")
        import joblib

        joblib.dump(
            {
                "sklearn_model": self.model,
                "params": self.params,
                "num_classes": self.num_classes,
                "label_to_class": self.label_to_class,
                "class_to_label": self.class_to_label,
            },
            path,
        )


DiscriminatorModel = DiscriminatorRandomForest

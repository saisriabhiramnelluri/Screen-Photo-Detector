"""
ensemble.py — Manual soft-voting ensemble classifier.

Combines RandomForest + ExtraTrees + LightGBM predictions via
probability averaging for robust classification.
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

import config


class ManualEnsemble:
    """Manual soft-voting ensemble of RF + ExtraTrees + LightGBM."""

    def __init__(self):
        self.rf = RandomForestClassifier(
            n_estimators=300, max_depth=10, min_samples_leaf=3,
            min_samples_split=6, max_features="sqrt",
            class_weight="balanced", random_state=config.RANDOM_SEED, n_jobs=-1,
        )
        self.et = ExtraTreesClassifier(
            n_estimators=300, max_depth=10, min_samples_leaf=3,
            min_samples_split=6, max_features="sqrt",
            class_weight="balanced", random_state=config.RANDOM_SEED, n_jobs=-1,
        )
        self.lgb_model_ = None
        self.lgb_params = {
            "objective": "binary", "metric": "auc",
            "boosting_type": "gbdt", "num_leaves": 15,
            "learning_rate": 0.05, "feature_fraction": 0.6,
            "bagging_fraction": 0.7, "bagging_freq": 5,
            "max_depth": 5, "min_child_samples": 10,
            "lambda_l1": 0.5, "lambda_l2": 3.0,
            "min_gain_to_split": 0.05, "verbose": -1,
            "seed": config.RANDOM_SEED, "n_jobs": -1,
        }

    def fit(self, X, y):
        import lightgbm as lgb
        self.rf.fit(X, y)
        self.et.fit(X, y)
        dtrain = lgb.Dataset(X, label=y)
        self.lgb_model_ = lgb.train(self.lgb_params, dtrain, num_boost_round=200)
        return self

    def predict_proba(self, X):
        p_rf = self.rf.predict_proba(X)[:, 1]
        p_et = self.et.predict_proba(X)[:, 1]
        p_lgb = self.lgb_model_.predict(X)
        avg = (p_rf + p_et + p_lgb) / 3.0
        return np.column_stack([1 - avg, avg])

    def predict(self, X):
        probs = self.predict_proba(X)[:, 1]
        return (probs >= 0.5).astype(int)

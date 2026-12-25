"""XGBoost tabular baseline (raw node features vs. graph-enriched structural features)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from xgboost import XGBClassifier

from .data_loader import TransactionGraphData, compute_graph_structural_features
from .metrics import evaluate_binary_predictions, find_best_f1_threshold


def train_and_eval_xgboost(
    data: TransactionGraphData,
    use_graph_features: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    features = compute_graph_structural_features(data) if use_graph_features else data.x

    X_train, y_train = features[data.train_mask], data.y[data.train_mask]
    X_val, y_val = features[data.val_mask], data.y[data.val_mask]
    X_test, y_test = features[data.test_mask], data.y[data.test_mask]

    neg = int((y_train == 0).sum())
    pos = max(1, int((y_train == 1).sum()))
    scale_pos_weight = neg / float(pos)

    model = XGBClassifier(
        n_estimators=220,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=1.5,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        early_stopping_rounds=25,
        random_state=seed,
        n_jobs=2,
    )
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    val_probs = model.predict_proba(X_val)[:, 1]
    best_thr = find_best_f1_threshold(y_val, val_probs)
    test_probs = model.predict_proba(X_test)[:, 1]
    metrics = evaluate_binary_predictions(y_test, test_probs, threshold=best_thr)
    train_time_s = time.perf_counter() - t0

    name = "XGBoost + Graph Feats" if use_graph_features else "XGBoost (Tabular)"
    return {
        "model": name,
        "train_time_s": round(train_time_s, 3),
        "val_pr_auc": round(float(evaluate_binary_predictions(y_val, val_probs, best_thr)["pr_auc"]), 4),
        "test_metrics": metrics,
        "y_test": y_test,
        "y_prob": test_probs,
    }

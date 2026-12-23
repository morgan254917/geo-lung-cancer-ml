"""Cross-validation, test evaluation, bootstrap confidence intervals."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate

SCORING = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}


def cross_validate_models(
    models: dict,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int,
    n_repeats: int,
    random_state: int,
    n_jobs: int = -1,
    positive_label: str = "tumour",
) -> pd.DataFrame:
    cv = RepeatedStratifiedKFold(
        n_splits=n_splits, n_repeats=n_repeats, random_state=random_state,
    )
    y_cv = (
        (y == positive_label).astype(int)
        if positive_label in set(y)
        else y
    )
    rows = []
    for name, model in models.items():
        result = cross_validate(model, X, y_cv, cv=cv, scoring=SCORING, n_jobs=n_jobs)
        row = {"model": name}
        for metric in SCORING:
            scores = result[f"test_{metric}"]
            row[f"cv_{metric}_mean"] = float(np.mean(scores))
            row[f"cv_{metric}_std"] = float(np.std(scores))
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate_on_test(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    positive_label: str = "tumour",
) -> dict:
    y_pred = model.predict(X_test)
    proba = model.predict_proba(X_test)
    classes = list(model[-1].classes_)
    pos_idx = classes.index(positive_label)
    y_proba = proba[:, pos_idx]
    y_true_bin = (y_test == positive_label).astype(int).to_numpy()

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred, pos_label=positive_label),
        "precision": precision_score(y_test, y_pred, pos_label=positive_label, zero_division=0),
        "recall": recall_score(y_test, y_pred, pos_label=positive_label, zero_division=0),
        "roc_auc": roc_auc_score(y_true_bin, y_proba),
        "pr_auc": average_precision_score(y_true_bin, y_proba),
        "y_pred": y_pred,
        "y_proba": y_proba,
        "y_true_bin": y_true_bin,
    }


def bootstrap_metric_ci(
    y_true_bin: np.ndarray,
    y_pred_bin: np.ndarray,
    y_proba: np.ndarray,
    metric: str,
    n_boot: int = 1000,
    seed: int = 42,
    level: float = 0.95,
) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y_true_bin)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true_bin[idx])) < 2:
            continue
        if metric == "roc_auc":
            score = roc_auc_score(y_true_bin[idx], y_proba[idx])
        elif metric == "pr_auc":
            score = average_precision_score(y_true_bin[idx], y_proba[idx])
        elif metric == "balanced_accuracy":
            score = balanced_accuracy_score(y_true_bin[idx], y_pred_bin[idx])
        elif metric == "accuracy":
            score = accuracy_score(y_true_bin[idx], y_pred_bin[idx])
        else:
            raise ValueError(f"Unsupported metric: {metric}")
        scores.append(score)
    scores = np.array(scores)
    alpha = (1 - level) / 2
    return {
        "mean": float(scores.mean()),
        "ci_low": float(np.percentile(scores, 100 * alpha)),
        "ci_high": float(np.percentile(scores, 100 * (1 - alpha))),
    }

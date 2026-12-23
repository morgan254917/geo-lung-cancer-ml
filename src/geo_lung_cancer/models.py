"""Model pipelines with in-pipeline feature selection to prevent leakage."""

import inspect

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _make_logistic_regression(l1: bool, random_state: int) -> LogisticRegression:
    """Build LogisticRegression compatible with scikit-learn 1.3 through 1.10+."""
    params = inspect.signature(LogisticRegression.__init__).parameters
    kwargs = {
        "max_iter": 5000,
        "class_weight": "balanced",
        "random_state": random_state,
    }
    if "alpha" in params:
        kwargs["alpha"] = 1.0
    else:
        kwargs["C"] = 1.0
    if "penalty" in params:
        kwargs["penalty"] = "l1" if l1 else "l2"
    else:
        kwargs["l1_ratio"] = 1.0 if l1 else 0.0
    if l1:
        kwargs["solver"] = "liblinear"
    return LogisticRegression(**kwargs)


def build_pipelines(k_features: int, random_state: int) -> dict:
    common_pre = [
        ("imputer", SimpleImputer(strategy="median")),
        ("select", SelectKBest(score_func=f_classif, k=k_features)),
    ]
    return {
        "logistic_l2": Pipeline(common_pre + [
            ("scale", StandardScaler()),
            ("model", _make_logistic_regression(l1=False, random_state=random_state)),
        ]),
        "logistic_l1": Pipeline(common_pre + [
            ("scale", StandardScaler()),
            ("model", _make_logistic_regression(l1=True, random_state=random_state)),
        ]),
        "random_forest": Pipeline(common_pre + [
            ("model", RandomForestClassifier(
                n_estimators=500, class_weight="balanced",
                random_state=random_state, n_jobs=-1,
            )),
        ]),
        "gradient_boosting": Pipeline(common_pre + [
            ("model", HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.05,
                random_state=random_state,
            )),
        ]),
    }

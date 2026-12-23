"""Feature importance and biological annotation."""

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

KNOWN_LUNG_ADENOCARCINOMA_MARKERS = [
    "SFTPC", "SFTPA1", "SFTPA2", "SFTPB", "SFTPD",
    "SCGB1A1", "NAPSA", "NKX2-1",
    "MKI67", "TOP2A", "CCNB1", "CDK1",
    "COL1A1", "COL1A2", "SPP1", "MMP2",
    "CEACAM5", "CEACAM6", "KRT19", "VIM", "FN1",
]


def compute_importance(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    feature_names: list,
    random_state: int = 42,
) -> pd.DataFrame:
    """Importance for the selected features only.

    Extracts the preprocessing steps up to the selector, applies to test data,
    then uses model-internal importance (coef / feature_importances_) or
    permutation importance on the reduced feature set.
    """
    step_names = list(pipeline.named_steps.keys())
    model = pipeline.named_steps[step_names[-1]]
    preprocess = Pipeline(
        [(name, pipeline.named_steps[name]) for name in step_names[:-1]]
    )

    selector = pipeline.named_steps["select"]
    selected_idx = selector.get_support(indices=True)
    selected_probes = np.array(feature_names)[selected_idx]

    X_test_pre = preprocess.transform(X_test)

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        std = np.zeros_like(importances)
        direction = ["n/a"] * len(importances)
    elif hasattr(model, "coef_"):
        coefs = model.coef_.ravel()
        importances = np.abs(coefs)
        std = np.zeros_like(importances)
        direction = ["tumour_up" if c > 0 else "non_tumour_up" for c in coefs]
    else:
        perm = permutation_importance(
            model, X_test_pre, y_test, n_repeats=10,
            random_state=random_state, scoring="balanced_accuracy",
        )
        importances = perm.importances_mean
        std = perm.importances_std
        direction = ["n/a"] * len(importances)

    return pd.DataFrame({
        "probe_id": selected_probes,
        "importance": importances,
        "importance_sd": std,
        "direction": direction,
    }).sort_values("importance", ascending=False).reset_index(drop=True)


def annotate_with_genes(df: pd.DataFrame, probe_to_gene: dict) -> pd.DataFrame:
    df = df.copy()
    df["gene_symbol"] = df["probe_id"].map(lambda p: probe_to_gene.get(str(p), ""))
    return df


def known_marker_check(df: pd.DataFrame) -> pd.DataFrame:
    if "gene_symbol" not in df.columns:
        return pd.DataFrame()
    return df[df["gene_symbol"].isin(KNOWN_LUNG_ADENOCARCINOMA_MARKERS)].copy()

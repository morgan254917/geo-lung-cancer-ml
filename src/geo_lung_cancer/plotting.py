"""All figures. Uses Agg backend for headless environments."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import auc, confusion_matrix, precision_recall_curve, roc_curve  # noqa: E402


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_class_distribution(y, out_path, gse_id="GSE10072"):
    counts = y.value_counts().reindex(["non_tumour", "tumour"]).fillna(0)
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(x=counts.index, y=counts.values, ax=ax)
    ax.set_title(f"{gse_id}: class distribution")
    ax.set_xlabel("Sample group")
    ax.set_ylabel("Number of samples")
    _save(fig, out_path)


def plot_roc_curves(test_results: dict, out_path):
    fig, ax = plt.subplots(figsize=(6, 6))
    for name, res in test_results.items():
        fpr, tpr, _ = roc_curve(res["y_true_bin"], res["y_proba"])
        auc_val = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc_val:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves: test set")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.3)
    _save(fig, out_path)


def plot_pr_curves(test_results: dict, out_path):
    fig, ax = plt.subplots(figsize=(6, 6))
    for name, res in test_results.items():
        precision, recall, _ = precision_recall_curve(res["y_true_bin"], res["y_proba"])
        ap = auc(recall, precision)
        ax.plot(recall, precision, label=f"{name} (AP={ap:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall curves: test set")
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(True, alpha=0.3)
    _save(fig, out_path)


def plot_confusion(y_true, y_pred, model_name, out_path):
    labels = ["non_tumour", "tumour"]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix: {model_name}")
    _save(fig, out_path)


def plot_calibration(y_true_bin, y_proba, model_name, out_path, n_bins=10):
    prob_true, prob_pred = calibration_curve(y_true_bin, y_proba, n_bins=n_bins)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Perfect")
    ax.plot(prob_pred, prob_true, marker="o", label=model_name)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title("Calibration curve: test set")
    ax.legend()
    ax.grid(True, alpha=0.3)
    _save(fig, out_path)


def plot_top_probes(importance_df: pd.DataFrame, out_path, top_n: int = 20):
    df = importance_df.head(top_n).copy()
    labels = df.apply(
        lambda r: f"{r['probe_id']} ({r['gene_symbol']})" if r.get("gene_symbol") else str(r["probe_id"]),
        axis=1,
    )
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(x=df["importance"].values, y=labels.values, ax=ax)
    ax.set_xlabel("Importance")
    ax.set_title(f"Top {top_n} predictive probes")
    _save(fig, out_path)


def plot_cv_comparison(cv_df: pd.DataFrame, out_path):
    fig, ax = plt.subplots(figsize=(7, 4))
    means = cv_df["cv_roc_auc_mean"].values
    stds = cv_df["cv_roc_auc_std"].values
    names = cv_df["model"].values
    ax.bar(names, means, yerr=stds, capsize=5)
    ax.set_ylabel("CV ROC AUC (mean +/- SD)")
    ax.set_title("Cross-validation performance")
    ax.set_ylim(0, 1.05)
    ax.grid(True, axis="y", alpha=0.3)
    _save(fig, out_path)

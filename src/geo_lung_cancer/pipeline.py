"""End-to-end analysis orchestration."""

import logging
import platform
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split

from .config import Config
from .data import _sample_text, extract_probe_to_gene, load_geo_series
from .evaluate import bootstrap_metric_ci, cross_validate_models, evaluate_on_test
from .interpret import annotate_with_genes, compute_importance, known_marker_check
from .models import build_pipelines
from .plotting import (
    plot_calibration,
    plot_class_distribution,
    plot_confusion,
    plot_cv_comparison,
    plot_pr_curves,
    plot_roc_curves,
    plot_top_probes,
)
from .preprocess import maybe_log2, qc_and_filter

logger = logging.getLogger(__name__)


def _environment_text(config: Config) -> str:
    lines = [
        f"Run timestamp: {datetime.now().isoformat(timespec='seconds')}",
        f"Python: {sys.version.split()[0]}",
        f"Platform: {platform.platform()}",
        f"numpy: {np.__version__}",
        f"pandas: {pd.__version__}",
        f"scikit-learn: {sklearn.__version__}",
        f"matplotlib: {matplotlib.__version__}",
        f"Config: {config}",
    ]
    return "\n".join(lines)


def _make_summary(
    config, expression, y, metrics_df, best_name, best_res,
    ci_df, importance_df, markers_df,
) -> str:
    counts = y.value_counts().to_dict()
    lines = [
        "GEO Lung Cancer Classification: Run Summary",
        "=" * 60,
        f"Timestamp: {datetime.now().isoformat(timespec='seconds')}",
        f"Dataset: {config.gse_id}",
        "",
        f"Samples retained: {len(y)} ({counts})",
        f"Expression probes retained after QC: {expression.shape[1]}",
        f"Random seed: {config.random_state}",
        "",
        "Cross-validation (train set only):",
        metrics_df[["model", "cv_roc_auc_mean", "cv_roc_auc_std"]].to_string(index=False),
        "",
        f"Best model by CV ROC AUC: {best_name}",
        "",
        "Test set performance (best model):",
        f"  ROC AUC:              {best_res['roc_auc']:.4f}",
        f"  PR AUC:               {best_res['pr_auc']:.4f}",
        f"  Balanced accuracy:    {best_res['balanced_accuracy']:.4f}",
        f"  Accuracy:             {best_res['accuracy']:.4f}",
        f"  F1 (tumour):          {best_res['f1']:.4f}",
        f"  Precision (tumour):   {best_res['precision']:.4f}",
        f"  Recall (tumour):      {best_res['recall']:.4f}",
        "",
        "Bootstrap 95% CIs (test set):",
        ci_df.to_string(index=False),
        "",
        "Top 10 predictive probes:",
        importance_df.head(10)[["probe_id", "gene_symbol", "importance", "direction"]]
        .to_string(index=False),
        "",
    ]
    if not markers_df.empty:
        lines.append("Known lung adenocarcinoma markers among selected probes:")
        lines.append(markers_df[["probe_id", "gene_symbol", "importance"]].to_string(index=False))
    else:
        lines.append("Known marker check: none found among selected probes "
                     "(or probe-to-gene mapping unavailable).")
    lines += [
        "",
        "Caution: predictive probes are associations in this dataset, not proof",
        "of causal biology or clinical diagnostic performance.",
    ]
    return "\n".join(lines)


def _make_summary_markdown(metrics_df, best_name, ci_df) -> str:
    lines = [
        "| Model | CV ROC AUC | Test ROC AUC | Test Bal. Acc. | Test F1 |",
        "|-------|-----------|--------------|----------------|---------|",
    ]
    for _, row in metrics_df.iterrows():
        lines.append(
            f"| {row['model']} | "
            f"{row['cv_roc_auc_mean']:.3f} +/- {row['cv_roc_auc_std']:.3f} | "
            f"{row['test_roc_auc']:.3f} | "
            f"{row['test_balanced_accuracy']:.3f} | "
            f"{row['test_f1']:.3f} |"
        )
    lines.append("")
    lines.append(f"Best model by CV ROC AUC: **{best_name}**")
    lines.append("")
    lines.append("Bootstrap 95% CIs (best model, test set):")
    lines.append("")
    lines.append("| Metric | Mean | 95% CI |")
    lines.append("|--------|------|--------|")
    for _, row in ci_df.iterrows():
        lines.append(
            f"| {row['metric']} | {row['mean']:.3f} | "
            f"[{row['ci_low']:.3f}, {row['ci_high']:.3f}] |"
        )
    return "\n".join(lines)


def run_analysis(config: Config) -> dict:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = Path(config.raw_dir)

    expression, y, meta = load_geo_series(config.gse_id, raw_dir)
    gse = meta["gse"]
    probe_to_gene = extract_probe_to_gene(gse)

    audit_rows = [
        {
            "gsm_id": gsm,
            "label": y.loc[gsm],
            "metadata_text": _sample_text(gse.gsms[gsm]),
        }
        for gsm in y.index
    ]
    pd.DataFrame(audit_rows).to_csv(output_dir / "label_audit.csv", index=False)

    expression = maybe_log2(expression)
    expression = qc_and_filter(expression)
    n_features = expression.shape[1]
    logger.info("After QC: %d samples x %d probes", expression.shape[0], n_features)

    X_train, X_test, y_train, y_test = train_test_split(
        expression, y, test_size=config.test_size,
        random_state=config.random_state, stratify=y,
    )
    logger.info("Train: %d | Test: %d", len(X_train), len(X_test))

    k_features = min(config.k_features, n_features)
    models = build_pipelines(k_features=k_features, random_state=config.random_state)
    models = {k: v for k, v in models.items() if k in config.models}

    cv_df = cross_validate_models(
        models, X_train, y_train,
        n_splits=config.n_splits, n_repeats=config.n_repeats,
        random_state=config.random_state, n_jobs=config.n_jobs,
    )
    cv_df.to_csv(output_dir / "cv_results.csv", index=False)

    best_name = cv_df.sort_values("cv_roc_auc_mean", ascending=False).iloc[0]["model"]
    logger.info("Best model by CV ROC AUC: %s", best_name)

    test_results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        test_results[name] = evaluate_on_test(model, X_test, y_test)

    metrics_rows = []
    for name, res in test_results.items():
        cv_row = cv_df[cv_df["model"] == name].iloc[0]
        metrics_rows.append({
            "model": name,
            "cv_roc_auc_mean": cv_row["cv_roc_auc_mean"],
            "cv_roc_auc_std": cv_row["cv_roc_auc_std"],
            "test_roc_auc": res["roc_auc"],
            "test_balanced_accuracy": res["balanced_accuracy"],
            "test_accuracy": res["accuracy"],
            "test_f1": res["f1"],
            "test_precision": res["precision"],
            "test_recall": res["recall"],
            "test_pr_auc": res["pr_auc"],
        })
    metrics_df = pd.DataFrame(metrics_rows).sort_values(
        "cv_roc_auc_mean", ascending=False
    ).reset_index(drop=True)
    metrics_df.to_csv(output_dir / "model_metrics.csv", index=False)

    best_res = test_results[best_name]
    y_pred_bin = (best_res["y_pred"] == "tumour").astype(int)
    ci_rows = []
    for metric in ("roc_auc", "pr_auc", "balanced_accuracy", "accuracy"):
        ci = bootstrap_metric_ci(
            best_res["y_true_bin"], y_pred_bin, best_res["y_proba"],
            metric=metric, n_boot=config.n_bootstrap, seed=config.random_state,
        )
        ci_rows.append({"metric": metric, **ci})
    ci_df = pd.DataFrame(ci_rows)
    ci_df.to_csv(output_dir / "bootstrap_ci.csv", index=False)

    best_model = models[best_name]
    importance_df = compute_importance(
        best_model, X_test, y_test, list(expression.columns),
        random_state=config.random_state,
    )
    importance_df = annotate_with_genes(importance_df, probe_to_gene)
    importance_df.to_csv(output_dir / "top_probes.csv", index=False)

    markers_df = known_marker_check(importance_df)
    markers_df.to_csv(output_dir / "known_markers_in_top_probes.csv", index=False)

    plot_class_distribution(y, output_dir / "class_distribution.png", gse_id=config.gse_id)
    plot_roc_curves(test_results, output_dir / "roc_curves.png")
    plot_pr_curves(test_results, output_dir / "pr_curves.png")
    plot_confusion(y_test, best_res["y_pred"], best_name,
                   output_dir / "confusion_matrix.png")
    plot_calibration(best_res["y_true_bin"], best_res["y_proba"],
                     best_name, output_dir / "calibration.png")
    plot_top_probes(importance_df, output_dir / "top_probes.png")
    plot_cv_comparison(cv_df, output_dir / "cv_comparison.png")

    (output_dir / "environment.txt").write_text(
        _environment_text(config), encoding="utf-8"
    )
    (output_dir / "run_summary.txt").write_text(
        _make_summary(
            config, expression, y, metrics_df, best_name, best_res,
            ci_df, importance_df, markers_df,
        ),
        encoding="utf-8",
    )
    (output_dir / "summary_table.md").write_text(
        _make_summary_markdown(metrics_df, best_name, ci_df),
        encoding="utf-8",
    )

    logger.info("Analysis complete. Outputs in %s", output_dir)
    return {"metrics": metrics_df, "best_model": best_name, "test_results": test_results}

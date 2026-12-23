"""Preprocessing: scale detection, QC filtering."""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def maybe_log2(expression: pd.DataFrame) -> pd.DataFrame:
    """Apply log2 if values look like a linear-scale expression matrix."""
    max_val = float(np.nanmax(expression.to_numpy()))
    if max_val > 50:
        logger.info("Max expression %.1f > 50; applying log2 transform", max_val)
        expression = np.log2(expression.clip(lower=1.0))
    else:
        logger.info("Max expression %.1f; assuming already log-scale", max_val)
    return expression


def qc_and_filter(
    expression: pd.DataFrame,
    min_nonnull_frac: float = 0.5,
    min_variance: float = 0.01,
) -> pd.DataFrame:
    """Drop uninformative probes. Rows are samples, columns are probes."""
    n_before = expression.shape[1]

    expression = expression.dropna(axis=1, how="all")
    keep_nonnull = expression.notna().mean(axis=0) >= min_nonnull_frac
    expression = expression.loc[:, keep_nonnull]

    var = expression.var(axis=0, skipna=True)
    expression = expression.loc[:, var >= min_variance]

    n_after = expression.shape[1]
    logger.info("QC retained %d / %d probes", n_after, n_before)
    return expression

import numpy as np
import pandas as pd

from geo_lung_cancer.preprocess import maybe_log2, qc_and_filter


def test_log2_applied_when_linear():
    df = pd.DataFrame({"p1": [100.0, 200.0, 400.0], "p2": [500.0, 1000.0, 2000.0]})
    out = maybe_log2(df)
    assert np.isclose(out.iloc[0, 0], np.log2(100.0))


def test_log2_not_applied_when_log_scale():
    df = pd.DataFrame({"p1": [5.0, 6.0, 7.0], "p2": [8.0, 9.0, 10.0]})
    out = maybe_log2(df)
    assert np.isclose(out.iloc[0, 0], 5.0)


def test_qc_drops_all_nan_column():
    df = pd.DataFrame({
        "keep": [1.0, 2.0, 3.0, 4.0],
        "drop": [np.nan, np.nan, np.nan, np.nan],
    })
    out = qc_and_filter(df)
    assert "drop" not in out.columns
    assert "keep" in out.columns


def test_qc_drops_low_variance():
    df = pd.DataFrame({
        "const": [5.0, 5.0, 5.0, 5.0],
        "varies": [1.0, 2.0, 3.0, 4.0],
    })
    out = qc_and_filter(df, min_variance=0.01)
    assert "const" not in out.columns
    assert "varies" in out.columns

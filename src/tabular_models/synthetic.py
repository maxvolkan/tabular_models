"""Scoring synthetic data against held-out real mice.

Main question: does a generator's conditional distribution ``p(phenotype | group)`` predict
phenotypes of mice it never saw? That is scored per held-out measured value with:

* **CRPS** (continuous ranked probability score), normalised by the feature's SD. It is a proper
  scoring rule for a predictive distribution given as samples. Lower is better. For a point
  prediction it reduces to absolute error.
* **80% interval coverage**: is the real value inside the synthetic 10th-90th percentile?

The baseline to beat is the *real* training mice of the same group, resampled. A generator that
can't beat it adds no information beyond the data it was trained on.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def crps_from_samples(samples: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Empirical CRPS of each value in ``y`` under the distribution given by ``samples``.

    CRPS = E|S - y| - 0.5 E|S - S'|, with the second term from the sorted-sample identity.
    E|S - S'| uses the unbiased ("fair") estimator over distinct pairs: the plain 1/n² version
    inflates the CRPS of small pools (5 resampled real mice score ~20% worse than 200 synthetic
    ones drawn from the same distribution), which would favour generators for their pool size alone.
    """
    s = np.sort(np.asarray(samples, dtype=float))
    y = np.atleast_1d(np.asarray(y, dtype=float))
    n = len(s)
    spread = 2.0 / (n * max(n - 1, 1)) * np.sum((2 * np.arange(1, n + 1) - n - 1) * s)  # E|S - S'|
    return np.abs(s[None, :] - y[:, None]).mean(axis=1) - 0.5 * spread


def score_conditional_samples(
    samples: pd.DataFrame,
    real: pd.DataFrame,
    columns: list[str],
    scale: pd.Series,
    group_col: str = "group",
) -> pd.DataFrame:
    """Score every measured value in ``real`` against ``samples`` from the same group.

    ``samples`` and ``real`` both carry ``group_col``. ``samples`` may contain NaNs (e.g. when
    real training mice are used as the "samples"): they are dropped per feature. Returns one row
    per scored value: mouse, group, column, y, crps (in SD units) and inside_80.
    """
    rows = []
    for group, real_g in real.groupby(group_col, observed=True):
        pool = samples[samples[group_col].astype(str) == str(group)]
        for col in columns:
            y = real_g[col].dropna()
            s = pool[col].dropna().to_numpy() if col in pool else np.array([])
            if y.empty or len(s) < 2:
                continue
            lo, hi = np.quantile(s, [0.1, 0.9])
            rows.append(pd.DataFrame({
                "mouse": y.index,
                "group": str(group),
                "column": col,
                "y": y.to_numpy(),
                "crps": crps_from_samples(s, y.to_numpy()) / scale[col],
                "inside_80": ((y >= lo) & (y <= hi)).to_numpy(),
            }))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def mask_unmeasured(synthetic: pd.DataFrame, real: pd.DataFrame, group_col: str = "group") -> pd.DataFrame:
    """Blank synthetic values for (group, feature) pairs with no real measurements in ``real``.

    A CVAE trained on imputed data will produce, e.g., TUNEL values for CC1 mice even though no CC1
    mouse was ever stained. Those numbers are extrapolation from the imputer, not data. Masking them
    keeps the synthetic table's coverage the same as the real table's.
    """
    measured = real.drop(columns=group_col).notna().groupby(real[group_col].astype(str)).any()
    keep = measured.reindex(synthetic[group_col].astype(str)).fillna(False).to_numpy()
    cols = list(measured.columns)
    out = synthetic.copy()
    out[cols] = out[cols].where(keep)
    return out

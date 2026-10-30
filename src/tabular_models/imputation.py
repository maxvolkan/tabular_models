"""Missing-value imputation: TabPFN-based imputers and the reference notebook's baselines.

Every imputer takes a DataFrame with NaNs and returns a DataFrame of the same shape
with (some or all) NaNs filled.

Two TabPFN routes:

* ``tabpfn_columnwise_impute`` -- one TabPFN regressor per column with gaps, trained on
  the rows where that column is observed. The other columns are used as-is, NaNs included
  (TabPFN handles them natively). Cost: one fit per column.
* ``tabpfn_unsupervised_impute`` -- ``tabpfn_extensions.unsupervised.TabPFNUnsupervisedModel``,
  the official imputer. For each column it also imputes the row's other missing features first,
  averaged over ``n_permutations`` feature orders, so cost grows ~ features^2 x permutations.
  Practical for tens of columns, not for 1000 genes.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import contextmanager

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (enables IterativeImputer)
from sklearn.impute import IterativeImputer, KNNImputer
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler

from tabular_models.modeling import tabpfn_classifier, tabpfn_regressor


def mean_impute(X: pd.DataFrame) -> pd.DataFrame:
    return X.fillna(X.mean())


def group_mean_impute(X: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """Fill with the mean of the same group; fall back to the overall mean if the group has no values."""
    return X.fillna(X.groupby(groups, observed=True).transform("mean")).fillna(X.mean())


def knn_impute(X: pd.DataFrame, n_neighbors: int = 2) -> pd.DataFrame:
    """The reference notebook's imputer: MinMax-scale, 2-NN distance-weighted KNN, scale back."""
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(X)
    filled = KNNImputer(n_neighbors=n_neighbors, weights="distance", keep_empty_features=True).fit_transform(scaled)
    return pd.DataFrame(scaler.inverse_transform(filled), index=X.index, columns=X.columns).where(X.isna(), X)


def iterative_impute(X: pd.DataFrame, random_state: int = 0) -> pd.DataFrame:
    """sklearn IterativeImputer (BayesianRidge chained equations)."""
    imp = IterativeImputer(max_iter=10, random_state=random_state, keep_empty_features=True)
    # pandas 3 copy-on-write hands out read-only arrays; IterativeImputer writes in place
    filled = imp.fit_transform(X.to_numpy(dtype=float, copy=True))
    return pd.DataFrame(filled, index=X.index, columns=X.columns).where(X.isna(), X)


def tabpfn_columnwise_impute(
    X: pd.DataFrame, columns: Sequence[str] | None = None, fast: bool = False
) -> pd.DataFrame:
    """Fill each column's NaNs with a TabPFN-3.5 regressor trained on that column's observed rows.

    Predictors are all other columns, NaNs left in. Columns are imputed independently
    (no chaining), so the order does not matter. ``columns`` restricts which columns are filled.
    """
    out = X.copy()
    for col in columns if columns is not None else X.columns[X.isna().any()]:
        missing = X[col].isna()
        if not missing.any():
            continue
        observed = ~missing
        reg = tabpfn_regressor(fast=fast).fit(X.loc[observed].drop(columns=col), X.loc[observed, col])
        out.loc[missing, col] = reg.predict(X.loc[missing].drop(columns=col))
    return out


def tabpfn_multiple_impute(
    X: pd.DataFrame,
    n_draws: int = 10,
    fast: bool = False,
    random_state: int = 0,
    central: float | None = 0.95,
) -> list[pd.DataFrame]:
    """``n_draws`` completed copies of ``X``, each a random draw from TabPFN's predictive distribution.

    Within a draw, the columns with gaps are filled one at a time in a random order (a single
    stochastic chained-equations pass). Each column's missing cells are *sampled* from
    TabPFN-3.5's predictive distribution, conditioned on the other columns as filled so far
    in this draw. Related columns (e.g. TUNEL count and density) therefore stay mutually
    consistent within a mouse, and the spread across draws carries the imputation uncertainty.

    ``central`` keeps each draw inside the central part of its predictive distribution (0.95 =
    between the 2.5th and 97.5th percentiles, sampled by interpolating predicted quantiles).
    TabPFN's distribution has unbounded tails: on RR-9, draws from all of it (``central=None``)
    included negative cell densities and values ~9x the largest measurement.
    Cost: one TabPFN fit per (column with gaps) x draw.
    """
    import torch

    rng = np.random.default_rng(random_state)
    levels = None if central is None else np.linspace((1 - central) / 2, (1 + central) / 2, 41)
    gap_columns = X.columns[X.isna().any()]
    draws = []
    for d in range(n_draws):
        torch.manual_seed(random_state + d)
        current = X.copy()
        for col in rng.permutation(gap_columns):
            missing = X[col].isna()
            predictors = current.drop(columns=col)
            reg = tabpfn_regressor(fast=fast).fit(predictors[~missing], X.loc[~missing, col])
            if levels is None:
                full = reg.predict(predictors[missing], output_type="full")
                values = full["criterion"].sample(full["logits"], t=1.0).cpu().numpy()
            else:
                q = np.column_stack(reg.predict(predictors[missing], output_type="quantiles", quantiles=list(levels)))
                u = rng.uniform(levels[0], levels[-1], len(q))
                values = np.array([np.interp(ui, levels, qi) for ui, qi in zip(u, q)])
            current.loc[missing, col] = values
        draws.append(current)
    return draws


@contextmanager
def _samples_on_cpu():
    """Work around a device mismatch in tabpfn-extensions 0.6.3 with tabpfn 9.1 on CUDA.

    The imputer writes TabPFN's sampled values into a CPU tensor, but
    ``FullSupportBarDistribution.sample`` returns them on the GPU
    ("Expected all tensors to be on the same device"). Move samples to the CPU while imputing.
    """
    from tabpfn.architectures.shared.bar_distribution import FullSupportBarDistribution

    original = FullSupportBarDistribution.sample
    FullSupportBarDistribution.sample = lambda self, *args, **kwargs: original(self, *args, **kwargs).cpu()
    try:
        yield
    finally:
        FullSupportBarDistribution.sample = original


def tabpfn_unsupervised_impute(
    X: pd.DataFrame,
    rows: Sequence | None = None,
    n_permutations: int = 1,
    fast: bool = False,
) -> pd.DataFrame:
    """Official TabPFN imputer (``TabPFNUnsupervisedModel.impute``), fit on all of ``X``.

    Only ``rows`` (index labels; default all rows with a NaN) are imputed, which keeps the
    feature^2 x permutation cost down. Defaults to one permutation.

    Avoid ``fast=True`` here. With the alpha TabPFN-3.5-Fast checkpoint and one-hot group columns
    (which the imputer infers as categorical), RR-9 flight mice got TUNEL values ~10x outside the
    observed range. The base TabPFN-3.5 checkpoint gives sensible values on the same input.
    """
    from tabpfn_extensions.unsupervised import TabPFNUnsupervisedModel

    rows = X.index[X.isna().any(axis=1)] if rows is None else pd.Index(rows)
    model = TabPFNUnsupervisedModel(tabpfn_clf=tabpfn_classifier(fast=fast), tabpfn_reg=tabpfn_regressor(fast=fast))
    model.fit(X.to_numpy(dtype=np.float32))
    with _samples_on_cpu():
        filled = model.impute(X.loc[rows].to_numpy(dtype=np.float32), n_permutations=n_permutations)
    out = X.copy()
    out.loc[rows] = filled.cpu().numpy()
    return out.where(X.isna(), X)


# An imputer under test: (masked table, index of the rows that were masked) -> filled table.
# Most methods ignore the rows; the official TabPFN imputer uses them to limit its work.
Imputer = Callable[[pd.DataFrame, pd.Index], pd.DataFrame]


def block_masking_benchmark(
    X: pd.DataFrame,
    blocks: dict[str, list[str]],
    methods: dict[str, Imputer],
    n_splits: int = 5,
    random_state: int = 0,
) -> pd.DataFrame:
    """Hide whole assay blocks and record how well each method recovers them.

    This mirrors how RR-9 data is actually missing: a mouse lacks an entire assay, not
    random cells. For each block (assay -> its columns), the mice that have it are split into
    ``n_splits`` folds. Each fold's block is hidden, and every method imputes the masked table.

    Returns one row per hidden cell: block, fold, method, mouse, column, true, imputed.
    """
    records = []
    for block, cols in blocks.items():
        have = X.index[X[cols].notna().any(axis=1)]
        folds = KFold(n_splits=n_splits, shuffle=True, random_state=random_state).split(have)
        for fold, (_, test) in enumerate(folds):
            hidden = have[test]
            masked = X.copy()
            masked.loc[hidden, cols] = np.nan
            truth = X.loc[hidden, cols].to_numpy()
            r, c = np.nonzero(~np.isnan(truth))
            for name, method in methods.items():
                imputed = method(masked, hidden).loc[hidden, cols].to_numpy()
                records.append(
                    pd.DataFrame(
                        {
                            "block": block,
                            "fold": fold,
                            "method": name,
                            "mouse": hidden[r],
                            "column": np.asarray(cols)[c],
                            "true": truth[r, c],
                            "imputed": imputed[r, c],
                        }
                    )
                )
    return pd.concat(records, ignore_index=True)


def imputation_diagnostics(
    X: pd.DataFrame, completed: pd.DataFrame | Sequence[pd.DataFrame], groups: pd.Series
) -> pd.DataFrame:
    """Do the imputed values look like the measured ones? One row per column with gaps.

    This is the check to run after any imputation: compare imputed values with observed ones.
    RR-9 is missing by design (whole groups lack whole assays), so a column's imputed values
    need not match its observed values overall. Every check except ``extrapolated`` therefore
    uses only cells in groups that have measurements; cells in groups with none are counted as
    extrapolated.

    ``completed`` is one filled copy of ``X``, or several (multiple-imputation draws, pooled).

    * ``extrapolated``: share of imputed cells in a group with no measurement of the column.
    * ``shift``: mean of (imputed value - observed mean of its group), in observed SDs. 0 = no bias.
    * ``spread``: SD of imputed values / SD of observed values, both around their group means.
      1 = as variable as measured mice; 0 = every gap in a group got the same number.
    * ``outside_range``: share of imputed values outside the observed min-max.
    * ``outside_expected``: the share a new measured mouse would have, 2 / (n_observed + 1).
      Realistic draws land outside a small sample's range this often too.
    * ``furthest``: how far the most extreme imputed value lies beyond the observed range, in SDs.
    """
    draws = [completed] if isinstance(completed, pd.DataFrame) else list(completed)
    groups = groups.loc[X.index].astype(str)
    rows = []
    for col in X.columns[X.isna().any()]:
        observed = X[col].dropna()
        if len(observed) < 2:
            continue
        obs_groups = groups[observed.index]
        group_mean = observed.groupby(obs_groups).mean()
        missing = X.index[X[col].isna()]
        imputed = pd.concat([d.loc[missing, col] for d in draws])
        imp_groups = groups.loc[imputed.index]
        measured = imp_groups.isin(group_mean.index).to_numpy()
        inside, inside_groups = imputed[measured], imp_groups[measured].to_numpy()
        sd = observed.std()
        obs_resid = observed - obs_groups.map(group_mean)
        imp_resid = inside - inside.groupby(inside_groups).transform("mean")
        rows.append({
            "column": col,
            "n_imputed": len(missing),
            "extrapolated": 1 - measured.mean(),
            "shift": (inside - pd.Series(inside_groups, index=inside.index).map(group_mean)).mean() / sd
            if len(inside) else np.nan,
            "spread": imp_resid.std() / obs_resid.std() if len(inside) > 1 else np.nan,
            "outside_range": ((inside < observed.min()) | (inside > observed.max())).mean() if len(inside) else np.nan,
            "outside_expected": 2 / (len(observed) + 1),
            "furthest": max(inside.max() - observed.max(), observed.min() - inside.min(), 0) / sd
            if len(inside) else np.nan,
        })
    return pd.DataFrame(rows).set_index("column")


def nrmse_by_fold(cells: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    """Normalized RMSE per (block, method, fold): error in units of each column's SD.

    1.0 is roughly what imputing every cell with the column mean scores.
    """
    z = (cells["imputed"] - cells["true"]) / cells["column"].map(X.std())
    sq = cells.assign(z2=z**2)
    out = sq.groupby(["block", "method", "fold"], sort=False)["z2"].mean().pow(0.5).rename("nrmse")
    return out.reset_index()


def rank_agreement(cells: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlation between true and imputed values across mice, per column, then
    averaged over each block's columns. Does the imputer order the mice correctly?
    """

    def rho(g: pd.DataFrame) -> float:
        return spearmanr(g["true"], g["imputed"])[0] if g["imputed"].nunique() > 1 else np.nan

    per_column = cells.groupby(["block", "method", "column"], sort=False)[["true", "imputed"]].apply(rho)
    return per_column.groupby(["block", "method"], sort=False).mean().rename("spearman").reset_index()

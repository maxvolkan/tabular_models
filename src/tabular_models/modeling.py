"""TabPFN-3.5 factories, baseline models, and small-n cross-validation helpers.

Metrics are computed on *pooled* out-of-fold predictions within each CV repeat
(then averaged over repeats) rather than per fold: with n=12-40 mice, a single
test fold can hold one sample, where ROC-AUC or R^2 is undefined.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import (
    balanced_accuracy_score,
    log_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    BaseCrossValidator,
    LeaveOneOut,
    RepeatedKFold,
    RepeatedStratifiedKFold,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from tabpfn import TabPFNClassifier, TabPFNRegressor
from tabpfn.constants import ModelVersion


def tabpfn_classifier(fast: bool = False, **overrides) -> TabPFNClassifier:
    """TabPFN-3.5 classifier (``fast=True``: the alpha TabPFN-3.5-Fast checkpoint)."""
    version = ModelVersion.V3_5_FAST if fast else ModelVersion.V3_5
    return TabPFNClassifier.create_default_for_version(version, **overrides)


def tabpfn_regressor(fast: bool = False, **overrides) -> TabPFNRegressor:
    """TabPFN-3.5 regressor (``fast=True``: the alpha TabPFN-3.5-Fast checkpoint)."""
    version = ModelVersion.V3_5_FAST if fast else ModelVersion.V3_5
    return TabPFNRegressor.create_default_for_version(version, **overrides)


def baseline_classifiers(random_state: int = 0) -> dict[str, BaseEstimator]:
    """Reference models. Imputation/scaling live inside the pipeline, so they are fit per fold."""
    return {
        # Constant p=0.5 -> AUC exactly 0.5. (strategy="prior" scores AUC=0 under leave-one-out,
        # because the training-fold prior is always anti-correlated with the held-out label.)
        "chance": DummyClassifier(strategy="uniform"),
        "logistic regression": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=5000)
        ),
        "random forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(n_estimators=500, random_state=random_state),
        ),
        # The reference notebook's preprocessing (MinMax + 2-NN distance-weighted KNN imputation)
        "knn-impute + logistic": make_pipeline(
            MinMaxScaler(),
            KNNImputer(n_neighbors=2, weights="distance"),
            LogisticRegression(max_iter=5000),
        ),
    }


def baseline_regressors(random_state: int = 0) -> dict[str, BaseEstimator]:
    """Reference models. Imputation/scaling live inside the pipeline, so they are fit per fold."""
    return {
        "dummy (mean)": DummyRegressor(strategy="mean"),
        "ridge": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))
        ),
        "random forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(n_estimators=500, random_state=random_state),
        ),
    }


def default_cv(y: pd.Series, n_splits: int = 5, n_repeats: int = 10, random_state: int = 0) -> BaseCrossValidator:
    """Repeated (stratified, for classification) k-fold when n >= 30, else leave-one-out."""
    if len(y) < 30:
        return LeaveOneOut()
    if y.dtype == bool or y.nunique() <= 10:
        return RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)
    return RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)


def _partitions(cv: BaseCrossValidator, X: pd.DataFrame, y: pd.Series) -> list[list]:
    """Group a CV's splits into repeats, each a full partition of the samples."""
    splits = list(cv.split(X, y))
    n_repeats = getattr(cv, "n_repeats", 1)
    per_repeat = len(splits) // n_repeats
    return [splits[r * per_repeat : (r + 1) * per_repeat] for r in range(n_repeats)]


def _oof_proba(model: BaseEstimator, X: pd.DataFrame, y: pd.Series, partition: list) -> np.ndarray:
    proba = np.empty(len(y))
    for train, test in partition:
        fitted = clone(model).fit(X.iloc[train], y.iloc[train])
        proba[test] = fitted.predict_proba(X.iloc[test])[:, 1]
    return proba


def _oof_predict(model: BaseEstimator, X: pd.DataFrame, y: pd.Series, partition: list) -> np.ndarray:
    pred = np.empty(len(y))
    for train, test in partition:
        pred[test] = clone(model).fit(X.iloc[train], y.iloc[train]).predict(X.iloc[test])
    return pred


def evaluate_classifiers(
    models: dict[str, BaseEstimator], X: pd.DataFrame, y: pd.Series, cv: BaseCrossValidator | None = None
) -> pd.DataFrame:
    """Binary classification: pooled out-of-fold ROC-AUC, balanced accuracy and log-loss.

    Returns one row per (model, repeat); see ``summarize``.
    """
    cv = cv or default_cv(y)
    y = y.astype(int)
    rows = []
    for name, model in models.items():
        for r, partition in enumerate(_partitions(cv, X, y)):
            proba = _oof_proba(model, X, y, partition)
            rows.append(
                {
                    "model": name,
                    "repeat": r,
                    "roc_auc": roc_auc_score(y, proba),
                    "balanced_accuracy": balanced_accuracy_score(y, proba >= 0.5),
                    "log_loss": log_loss(y, np.clip(proba, 1e-6, 1 - 1e-6)),
                }
            )
    return pd.DataFrame(rows)


def evaluate_regressors(
    models: dict[str, BaseEstimator], X: pd.DataFrame, y: pd.Series, cv: BaseCrossValidator | None = None
) -> pd.DataFrame:
    """Regression: pooled out-of-fold R^2 (Q^2) and MAE. One row per (model, repeat)."""
    cv = cv or default_cv(y)
    rows = []
    for name, model in models.items():
        for r, partition in enumerate(_partitions(cv, X, y)):
            pred = _oof_predict(model, X, y, partition)
            rows.append({"model": name, "repeat": r, "r2": r2_score(y, pred), "mae": mean_absolute_error(y, pred)})
    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Mean and SD over CV repeats for each model and metric."""
    metrics = results.drop(columns=["model", "repeat"])
    return metrics.groupby(results["model"], sort=False).agg(["mean", "std"]).round(3)


def permutation_test(
    model: BaseEstimator,
    X: pd.DataFrame,
    y: pd.Series,
    cv: BaseCrossValidator | None = None,
    n_permutations: int = 100,
    random_state: int = 0,
) -> tuple[float, np.ndarray, float]:
    """Is the pooled out-of-fold ROC-AUC better than with shuffled labels?

    Uses the first CV repeat. Returns ``(observed_auc, null_aucs, p_value)``.
    """
    cv = cv or default_cv(y)
    y = y.astype(int)
    partition = _partitions(cv, X, y)[0]
    observed = roc_auc_score(y, _oof_proba(model, X, y, partition))
    rng = np.random.default_rng(random_state)
    null = np.empty(n_permutations)
    for i in range(n_permutations):
        y_perm = pd.Series(rng.permutation(y.to_numpy()), index=y.index)
        null[i] = roc_auc_score(y_perm, _oof_proba(model, X, y_perm, partition))
    p_value = (1 + np.sum(null >= observed)) / (1 + n_permutations)
    return observed, null, p_value


def oof_quantiles(
    model: TabPFNRegressor,
    X: pd.DataFrame,
    y: pd.Series,
    cv: BaseCrossValidator | None = None,
    quantiles: Sequence[float] = (0.1, 0.5, 0.9),
) -> pd.DataFrame:
    """Out-of-fold TabPFN predictive quantiles for every sample (first CV repeat).

    Returns a frame indexed like ``X`` with the observed ``y``, the predictive ``mean`` (TabPFN's
    default point prediction, so R^2 can come from the same fits) and one column per quantile,
    for checking interval coverage (e.g. how often y falls inside [q0.1, q0.9]).
    """
    cv = cv or default_cv(y)
    out = pd.DataFrame(index=X.index, columns=["mean", *[f"q{q:g}" for q in quantiles]], dtype=float)
    for train, test in _partitions(cv, X, y)[0]:
        fitted = clone(model).fit(X.iloc[train], y.iloc[train])
        preds = fitted.predict(X.iloc[test], output_type="main", quantiles=list(quantiles))
        out.iloc[test] = np.column_stack([preds["mean"], *preds["quantiles"]])
    out.insert(0, "y", y)
    return out

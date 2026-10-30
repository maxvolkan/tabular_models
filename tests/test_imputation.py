import numpy as np
import pandas as pd
import pytest

from tabular_models.imputation import (
    group_mean_impute,
    imputation_diagnostics,
    iterative_impute,
    knn_impute,
    mean_impute,
    tabpfn_columnwise_impute,
    tabpfn_unsupervised_impute,
)


@pytest.fixture
def table():
    rng = np.random.default_rng(0)
    groups = pd.Series(["F"] * 10 + ["GC"] * 10, index=[f"m{i}" for i in range(20)])
    a = np.where(groups == "F", 10.0, 0.0) + rng.normal(0, 0.1, 20)
    X = pd.DataFrame({"a": a, "b": 2 * a + rng.normal(0, 0.1, 20), "c": rng.normal(0, 1, 20)}, index=groups.index)
    X_missing = X.copy()
    X_missing.loc[["m0", "m15"], "a"] = np.nan
    X_missing.loc["m3", "c"] = np.nan
    return X, X_missing, groups


@pytest.mark.parametrize("impute", [mean_impute, knn_impute, iterative_impute])
def test_fills_all_and_keeps_observed(table, impute):
    _, X_missing, _ = table
    out = impute(X_missing)
    assert out.shape == X_missing.shape and not out.isna().any().any()
    observed = X_missing.notna()
    pd.testing.assert_frame_equal(out[observed], X_missing[observed])


def test_group_mean_uses_group(table):
    X, X_missing, groups = table
    out = group_mean_impute(X_missing, groups)
    assert out.loc["m0", "a"] == pytest.approx(X_missing.loc[groups == "F", "a"].mean())
    assert out.loc["m15", "a"] == pytest.approx(X_missing.loc[groups == "GC", "a"].mean())


def test_group_mean_falls_back_to_overall_mean():
    X = pd.DataFrame({"a": [1.0, 3.0, np.nan]}, index=["x", "y", "z"])
    out = group_mean_impute(X, pd.Series(["F", "F", "Viv"], index=X.index))
    assert out.loc["z", "a"] == pytest.approx(2.0)


def test_diagnostics_group_mean_fill_has_no_spread_or_shift(table):
    _, X_missing, groups = table
    diag = imputation_diagnostics(X_missing, group_mean_impute(X_missing, groups), groups)
    assert set(diag.index) == {"a", "c"}
    assert diag.loc["a", "spread"] == pytest.approx(0)
    assert diag.loc["a", "shift"] == pytest.approx(0)
    assert diag.loc["a", "extrapolated"] == 0


def test_diagnostics_flags_extrapolation_and_range():
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, np.nan, np.nan]}, index=list("vwxyz"))
    groups = pd.Series(["F", "F", "F", "F", "CC1"], index=X.index)  # no CC1 mouse measured
    filled = X.fillna({"a": 10.0})
    diag = imputation_diagnostics(X, filled, groups).loc["a"]
    assert diag["n_imputed"] == 2
    assert diag["extrapolated"] == pytest.approx(0.5)
    assert diag["outside_range"] == pytest.approx(1.0)
    assert diag["shift"] == pytest.approx((10 - 2) / X["a"].std())
    assert diag["outside_expected"] == pytest.approx(2 / 4)
    assert diag["furthest"] == pytest.approx((10 - 3) / X["a"].std())


def test_diagnostics_pools_draws():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(0, 1, 400)})
    X.loc[200:, "a"] = np.nan
    groups = pd.Series("F", index=X.index)
    draws = [X.fillna({"a": pd.Series(rng.normal(0, 1, 400))}) for _ in range(5)]
    diag = imputation_diagnostics(X, draws, groups).loc["a"]
    assert diag["spread"] == pytest.approx(1, abs=0.1)  # draws from the same distribution
    assert abs(diag["shift"]) < 0.1


def _has_tabpfn_token() -> bool:
    try:
        from tabpfn.browser_auth import get_cached_token

        return get_cached_token() is not None
    except Exception:
        return False


@pytest.mark.skipif(not _has_tabpfn_token(), reason="needs TabPFN weights (accepted license + token)")
@pytest.mark.parametrize("impute", [tabpfn_columnwise_impute, tabpfn_unsupervised_impute])
def test_tabpfn_imputers_recover_group_signal(table, impute):
    X, X_missing, _ = table
    out = impute(X_missing)
    assert not out.isna().any().any()
    # 'b' (observed) is ~2a, so a good imputer puts m0 (F, ~10) far above m15 (GC, ~0)
    assert out.loc["m0", "a"] > 5 > out.loc["m15", "a"]


@pytest.mark.skipif(not _has_tabpfn_token(), reason="needs TabPFN weights (accepted license + token)")
def test_tabpfn_multiple_impute_draws_differ_and_keep_observed(table):
    from tabular_models.imputation import tabpfn_multiple_impute

    _, X_missing, _ = table
    draws = tabpfn_multiple_impute(X_missing, n_draws=3)
    assert len(draws) == 3 and all(not d.isna().any().any() for d in draws)
    observed = X_missing.notna()
    for d in draws:
        pd.testing.assert_frame_equal(d[observed], X_missing[observed])
    assert len({round(d.loc["m0", "a"], 6) for d in draws}) > 1  # sampled, not a point estimate

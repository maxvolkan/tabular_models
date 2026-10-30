import numpy as np
import pandas as pd
import pytest

from tabular_models.cvae import TabularCVAE
from tabular_models.synthetic import crps_from_samples, score_conditional_samples


def test_crps_point_mass_is_absolute_error():
    assert crps_from_samples(np.full(50, 3.0), np.array([5.0]))[0] == pytest.approx(2.0)


def test_crps_matches_normal_closed_form():
    rng = np.random.default_rng(0)
    samples = rng.normal(0, 1, 20000)
    # CRPS of N(0,1) at y=0 is (sqrt(2) - 1) / sqrt(pi)
    assert crps_from_samples(samples, np.array([0.0]))[0] == pytest.approx((np.sqrt(2) - 1) / np.sqrt(np.pi), abs=0.01)


def test_crps_does_not_favour_bigger_pools():
    # 5 resampled real mice vs 200 synthetic ones, both drawn from the true distribution, must score alike
    rng = np.random.default_rng(0)

    def mean_crps(n):
        return np.mean([crps_from_samples(rng.normal(size=n), rng.normal(size=1))[0] for _ in range(20000)])

    assert mean_crps(5) == pytest.approx(mean_crps(200), abs=0.02)


@pytest.fixture
def two_group_table():
    rng = np.random.default_rng(0)
    groups = pd.Series(["F"] * 60 + ["GC"] * 60, name="group")
    a = np.where(groups == "F", 5.0, 0.0) + rng.normal(0, 1, 120)
    X = pd.DataFrame({"a": a, "b": a + rng.normal(0, 0.5, 120)})
    return X, groups


def test_cvae_learns_group_shift(two_group_table):
    X, groups = two_group_table
    cvae = TabularCVAE(n_steps=1500, random_state=0).fit(X, groups)
    syn = cvae.sample(["F"] * 300 + ["GC"] * 300)
    means = syn.groupby("group")["a"].mean()
    assert means["F"] - means["GC"] == pytest.approx(5.0, abs=1.0)
    assert syn.groupby("group")["a"].std().between(0.5, 2.0).all()  # noise kept, not collapsed to the mean
    assert np.corrcoef(syn["a"], syn["b"])[0, 1] > 0.8  # cross-feature structure


def test_cvae_rejects_missing_values(two_group_table):
    X, groups = two_group_table
    with pytest.raises(ValueError):
        TabularCVAE(n_steps=10).fit(X.mask(X > 6), groups)


def test_score_conditional_samples_shapes(two_group_table):
    X, groups = two_group_table
    real = X.assign(group=groups)
    scored = score_conditional_samples(real, real, ["a", "b"], X.std())
    assert len(scored) == 240 and scored["inside_80"].mean() == pytest.approx(0.8, abs=0.05)


def test_mask_unmeasured_blanks_group_feature_pairs_never_measured():
    from tabular_models.synthetic import mask_unmeasured

    real = pd.DataFrame({"a": [1.0, 2.0, np.nan, np.nan], "b": [1.0, 2.0, 3.0, 4.0], "group": ["F", "F", "CC1", "CC1"]})
    syn = pd.DataFrame({"a": [9.0, 9.0], "b": [9.0, 9.0], "group": ["F", "CC1"]})
    out = mask_unmeasured(syn, real)
    assert out.loc[0, "a"] == 9.0 and np.isnan(out.loc[1, "a"]) and out["b"].tolist() == [9.0, 9.0]

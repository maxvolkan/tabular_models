# %% [markdown]
# # Impute → CVAE: does TabPFN imputation make better synthetic RR-9 mice?
#
# **Context.** The Digital Twin Retina pipeline has three steps:
# 1. Impute the sparse RR-9 table.
# 2. Train a generative model on it to amplify the data. The group used a GAN and plans a CVAE next.
# 3. Train the twin.
#
# This notebook builds steps 1-2 with a **conditional VAE**, `p(phenotypes | group)`. It tests whether TabPFN
# imputation, in particular **multiple imputation**, gives a better generator than the reference notebook's KNN fill.
#
# ```
# real mice ─┬─▶ training mice ─▶ impute (KNN | group mean | TabPFN mean | TabPFN M draws) ─▶ CVAE ─▶ synthetic mice
#            └─▶ held-out mice (never seen by the imputer or the CVAE) ──────────────────────▶ score
# ```
#
# **Design choices**
# - **Multiple imputation.** TabPFN predicts a distribution for each missing value. Drawing `N_DRAWS` samples gives
#   `N_DRAWS` plausible completed tables, so the "larger dataset" carries imputation uncertainty instead of treating
#   guesses as measurements.
# - **Mask-aware CVAE** (`tabular_models.cvae`).
#   - Measured cells get full weight in the loss and imputed cells get half weight. The mask is an encoder input.
#   - Sampling includes per-feature noise, so synthetic data isn't artificially tight.
#   - Early stopping uses a validation split of the *training* mice. Without it, the CVAE memorises ~80 mice and its
#     synthetic data is too narrow.
# - **No extrapolated cells.** Synthetic values for group × feature pairs that were never measured (e.g. TUNEL in CC1)
#   are blanked. Those values come purely from the imputer, not from data.
#
# **How the synthetic data is scored** (held-out real mice only, 5-fold CV over mice, stratified by group)
# 1. **Distribution fit.** How well do synthetic mice of a group predict a *new* real mouse's phenotypes? This uses
#    CRPS in SD units (lower is better) and 80% interval coverage. The bar to clear is **resampling the real training
#    mice**: a generator that can't beat it adds no information.
# 2. **Train on synthetic, test on real (TSTR).** TabPFN is trained to predict each phenotype from group + IOP, on
#    synthetic vs real data, and scored on held-out real mice. This is the twin use case.
#
# **Feature set.** Stage 1 is `FEATURE_SET = "phenotypes"`: 35 phenotype features, all 100 mice. Stage 2 is
# `"phenotypes+genes"`: F and GC mice only, adding the top `N_TOP_GENES` genes. RNA-seq exists only for 16 F/GC mice,
# so genes are never invented for groups that were never sequenced.
#
# Runtime is about 20 minutes on an RTX 3090. Most of it is TabPFN multiple imputation.
#
# **Author:** Max Volkan

# %%
# Setup: works locally (uv venv + .env) and in Google Colab (Secrets)
import os
import sys

REPO_URL = "https://github.com/<your-username>/tabular_models.git"  # TODO: set after pushing the repo

if "google.colab" in sys.modules:
    # %pip install -q "git+{REPO_URL}"  # Colab only (run it there as a magic)
    from google.colab import userdata

    # Colab: key icon in the left sidebar -> add secret TABPFN_TOKEN, enable notebook access
    os.environ["TABPFN_TOKEN"] = userdata.get("TABPFN_TOKEN")
    os.environ["TABPFN_NO_BROWSER"] = "1"
else:
    from dotenv import find_dotenv, load_dotenv

    load_dotenv(find_dotenv(usecwd=True))  # <repo>/.env

import torch

print("torch", torch.__version__, "| device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

# %%
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from sklearn.metrics import r2_score
from sklearn.model_selection import StratifiedKFold

from tabular_models import plotting
from tabular_models.cvae import TabularCVAE
from tabular_models.imputation import (
    group_mean_impute,
    knn_impute,
    tabpfn_columnwise_impute,
    tabpfn_multiple_impute,
)
from tabular_models.modeling import tabpfn_regressor
from tabular_models.rr9_retina import GROUPS, load_rr9_retina
from tabular_models.synthetic import mask_unmeasured, score_conditional_samples

plotting.style()
data = load_rr9_retina()

FEATURE_SET = "phenotypes"  # stage 1; "phenotypes+genes" = stage 2 (F/GC mice, + top genes)
N_TOP_GENES = 50
N_DRAWS = 10                # TabPFN multiple-imputation draws
N_SYNTHETIC_PER_GROUP = 200
N_FOLDS = 5

pheno_cols = [c for assay, cols in data.phenotypes.items() if assay != "zo1" for c in cols]
if FEATURE_SET == "phenotypes":
    mice = data.df.index
    feature_cols = pheno_cols
else:
    mice = data.df.index[data.df["group"].isin(["F", "GC"])]
    feature_cols = pheno_cols + data.df.loc[mice, data.genes].var().nlargest(N_TOP_GENES).index.tolist()

table = data.df.loc[mice, feature_cols]
groups = data.df.loc[mice, "group"].astype(str).rename("group")
present_groups = [g for g in GROUPS if g in set(groups)]
onehot = pd.get_dummies(groups, prefix="group", dtype=float)
scale = table.std()
col_assay = {c: a for a, cols in data.assays.items() for c in cols}
print(f"{FEATURE_SET}: {table.shape[0]} mice x {table.shape[1]} features, {table.isna().mean().mean():.0%} missing")

# %% [markdown]
# ## Imputers and the cross-validation loop

# %%
MI = f"TabPFN multiple imputation (M={N_DRAWS})"


def with_group(X):
    return pd.concat([onehot.loc[X.index], X], axis=1)


IMPUTERS = {  # (training table, training groups) -> list of completed tables
    "KNN fill (reference notebook)": lambda X, g: [knn_impute(X)],
    "group-mean fill": lambda X, g: [group_mean_impute(X, g)],
    "TabPFN mean fill": lambda X, g: [tabpfn_columnwise_impute(with_group(X))[X.columns]],
    MI: lambda X, g: [d[X.columns] for d in tabpfn_multiple_impute(with_group(X), n_draws=N_DRAWS)],
}

TARGETS = {
    "TUNEL+ cell density": "Density_tunel",
    "4-HNE+ cell density": "dentotal_hne",
    "Retina thickness (microCT)": "Retina_microct",
    "PNA+ cone density": "density_pna",
    "PECAM-1 intensity": "Average_pecam",
}
IOP_COLS = data.assays["tonometry"]


def tstr_features(df):
    dummies = pd.get_dummies(pd.Categorical(df["group"].astype(str), categories=present_groups), prefix="group", dtype=float)
    return pd.concat([dummies.set_axis(df.index), df[IOP_COLS]], axis=1)


scores, tstr_rows, stop_steps = [], [], []
folds = StratifiedKFold(N_FOLDS, shuffle=True, random_state=0).split(table, groups)
for fold, (tr_i, te_i) in enumerate(folds):
    t0 = time.time()
    tr, te = table.index[tr_i], table.index[te_i]
    X_tr, g_tr = table.loc[tr], groups[tr]
    real_tr, real_te = X_tr.assign(group=g_tr), table.loc[te].assign(group=groups[te])

    print(f"fold {fold + 1}/{N_FOLDS}: {len(tr)} training mice, {len(te)} held out", flush=True)
    synthetic = {}
    for name, impute in IMPUTERS.items():
        t1 = time.time()
        print(f"  {name}: imputing...", end="", flush=True)
        draws = impute(X_tr, g_tr)
        cvae = TabularCVAE(random_state=fold).fit(
            pd.concat(draws), pd.concat([g_tr] * len(draws)), pd.concat([X_tr.notna()] * len(draws))
        )
        stop_steps.append({"fold": fold, "imputer": name, "early-stopped at step": cvae.best_n_steps_})
        print(f" CVAE stopped at step {cvae.best_n_steps_} ({time.time() - t1:.0f}s)", flush=True)
        sampled = cvae.sample([g for g in present_groups for _ in range(N_SYNTHETIC_PER_GROUP)], random_state=fold)
        synthetic[name] = mask_unmeasured(sampled, real_tr)

    # 1. distribution fit on held-out mice
    for name, pool in {"real training mice (resampled)": real_tr, **synthetic}.items():
        scores.append(score_conditional_samples(pool, real_te, feature_cols, scale).assign(fold=fold, source=name))

    # 2. train on synthetic / real, test on held-out real
    train_sets = {"real training mice": real_tr, **{f"synthetic: {k}": v for k, v in synthetic.items()},
                  f"real + synthetic ({MI})": pd.concat([real_tr, synthetic[MI]])}
    for target, col in TARGETS.items():
        test = real_te[real_te[col].notna()]
        if test.empty or col not in feature_cols:
            continue
        for name, train in train_sets.items():
            train = train[train[col].notna()]
            pred = tabpfn_regressor().fit(tstr_features(train), train[col]).predict(tstr_features(test))
            tstr_rows.append(pd.DataFrame({"fold": fold, "target": target, "train_set": name,
                                           "mouse": test.index, "y": test[col].to_numpy(), "pred": pred}))
    print(f"  fold done in {time.time() - t0:.0f}s", flush=True)

scores = pd.concat(scores, ignore_index=True)
scores["assay"] = scores["column"].map(col_assay)
# score every source on the same values: the real-mice baseline can't score a value when a fold's training
# split has no measurement of that feature in that group, so drop those values for everyone
n_sources = scores["source"].nunique()
scored_by_all = scores.groupby(["fold", "mouse", "column"])["source"].transform("nunique") == n_sources
print(f"scoring {scored_by_all.sum() // n_sources} held-out values common to all {n_sources} sources "
      f"(dropped {(~scored_by_all).sum()} rows)")
scores = scores[scored_by_all]
tstr = pd.concat(tstr_rows, ignore_index=True)
last_synthetic, last_real_tr = synthetic, real_tr  # last fold, for the plots below
pd.DataFrame(stop_steps).pivot(index="fold", columns="imputer", values="early-stopped at step")

# %% [markdown]
# ## 1. Distribution fit: do synthetic mice predict new real mice?
#
# Every measured value of every held-out mouse is scored against the synthetic mice of its group. Lower CRPS is
# better, and coverage should be close to 0.80. The first row is the bar to clear.

# %%
summary = scores.groupby("source", sort=False).agg(
    CRPS=("crps", "mean"), coverage_80=("inside_80", "mean"), n_values=("crps", "size")
)
display(summary.round(3))
scores.pivot_table(index="source", columns="assay", values="crps", aggfunc="mean", sort=False).round(3)

# %%
per_fold = scores.groupby(["source", "fold"], sort=False)["crps"].mean().reset_index()
panels = {"all features": per_fold.rename(columns={"source": "model", "fold": "repeat"})}
for assay in ["tunel", "hne", "tonometry", "microct"]:
    sub = scores[scores["assay"] == assay].groupby(["source", "fold"], sort=False)["crps"].mean().reset_index()
    panels[assay] = sub.rename(columns={"source": "model", "fold": "repeat"})
plotting.plot_model_comparison(panels, "crps", title="CRPS on held-out real mice, SD units (lower is better; mean ± SD over folds)");

# %% [markdown]
# ## 2. Train on synthetic, test on real
#
# TabPFN-3.5 learns phenotype ~ group + IOP from each training set and predicts held-out real mice. R² is pooled over
# the five folds.

# %%
r2 = tstr.groupby(["train_set", "target"], sort=False)[["y", "pred"]].apply(lambda g: r2_score(g["y"], g["pred"]))
r2 = r2.unstack().round(2)
r2["mean"] = r2.mean(axis=1).round(2)
r2

# %% [markdown]
# ## 3. Realism: what do the synthetic mice look like?
#
# Below, real mice (dots) are compared with synthetic mice from the reference KNN pipeline and from TabPFN multiple
# imputation. Synthetic data comes from the last fold's CVAEs, trained on 80% of the mice.

# %%
show_features = [c for c in ["Density_tunel", "dentotal_hne", "Avg_Right_tonometry"] if c in feature_cols]
arms = {"KNN fill (reference notebook)": plotting.BASELINE, MI: plotting.HIGHLIGHT}
fig, axes = plt.subplots(1, len(show_features), figsize=(4.4 * len(show_features), 3.4))
rng = np.random.default_rng(0)
for ax, feat in zip(np.atleast_1d(axes), show_features):
    for i, g in enumerate(present_groups):
        real_vals = table.loc[groups == g, feat].dropna()
        if real_vals.empty:
            continue
        ax.scatter(i - 0.27 + rng.uniform(-0.06, 0.06, len(real_vals)), real_vals, s=14, color="#0b0b0b", zorder=3)
        for k, (arm, color) in enumerate(arms.items()):
            vals = last_synthetic[arm].loc[last_synthetic[arm]["group"] == g, feat].dropna()
            ax.boxplot(vals, positions=[i + 0.05 + 0.25 * k], widths=0.2, showfliers=False,
                       medianprops={"color": color, "lw": 2}, boxprops={"color": color},
                       whiskerprops={"color": color}, capprops={"color": color})
    ax.set_xticks(range(len(present_groups)), present_groups)
    ax.set_title(feat, loc="left", fontsize=10)
    ax.grid(axis="y")
    ax.grid(axis="x", visible=False)
handles = [plt.Line2D([], [], marker="o", ls="", color="#0b0b0b", label="real mice")] + [
    plt.Line2D([], [], color=c, lw=2, label=f"synthetic: {a}") for a, c in arms.items()]
fig.legend(handles=handles, loc="upper right", ncol=3, fontsize=8, frameon=False)
fig.suptitle("Real vs synthetic mice by group (box = synthetic, middle 50%)", x=0.01, ha="left", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.93))

# %% [markdown]
# **Correlation structure.** Does the synthetic data keep the relationships between features? Each source's
# Spearman correlation matrix is compared with the real one (pairwise-complete, all real mice, using only pairs
# measured together in at least 8 mice). The score is the mean absolute difference; lower is better.

# %%
real_corr = table.corr(method="spearman", min_periods=8)
pairs = real_corr.where(np.triu(np.ones(real_corr.shape, dtype=bool), k=1)).stack()
corr_err = {}
for name, syn in {"real training mice (last fold)": last_real_tr, **last_synthetic}.items():
    syn_corr = syn[feature_cols].corr(method="spearman", min_periods=8).stack()
    common = pairs.index.intersection(syn_corr.index)
    corr_err[name] = {"mean |Δρ|": (pairs[common] - syn_corr[common]).abs().mean(), "feature pairs": len(common)}
pd.DataFrame(corr_err).T.round(3)

# %% [markdown]
# ## Takeaways
#
# _Filled in after the first full run._

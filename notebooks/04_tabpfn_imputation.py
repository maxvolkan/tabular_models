# %% [markdown]
# # TabPFN-3.5: imputation vs the reference pipeline
#
# **Context.** The Digital Twin Retina pipeline (reference notebook) imputes the sparse RR-9 table with KNN, then
# feeds the completed table to a generative model (GAN, with a CVAE next) before training the twin. Imputation quality
# therefore sets a ceiling on everything downstream. This notebook tests whether TabPFN imputes better than the
# current approach.
#
# **What is compared**
# - Simple baselines: column mean and group mean (the experimental group is known for every mouse).
# - **KNN as in the reference notebook** (MinMax scaling + 2-NN distance-weighted, without the group label) and
#   KNN with the group label added.
# - sklearn `IterativeImputer`.
# - **TabPFN-3.5, column-wise.** One TabPFN regressor per column with gaps, trained on the mice where that column is
#   observed. The other columns are used as predictors with their NaNs left in, which TabPFN accepts natively.
# - **The official TabPFN imputer** (`tabpfn_extensions.unsupervised`). Its cost grows with features² × permutations,
#   so it runs here with the Fast checkpoint and 1 permutation (the default is 10), on the two n=23 assays only.
#
# **How the methods are scored.** RR-9 data is missing by whole assays: a mouse either has TUNEL or it doesn't. Part A
# therefore hides **entire assay blocks** for held-out mice (5-fold over mice) and asks each method to recover them.
# Part B revisits the reference notebook's own RNA-seq imputation check.
#
# Runtime is about 25 minutes on an RTX 3090. Most of it is the official imputer (Part A) and gene-wise TabPFN (Part B).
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
from scipy.stats import spearmanr
from sklearn.impute import KNNImputer
from sklearn.preprocessing import MinMaxScaler

from tabular_models import plotting
from tabular_models.imputation import (
    block_masking_benchmark,
    group_mean_impute,
    iterative_impute,
    knn_impute,
    mean_impute,
    nrmse_by_fold,
    rank_agreement,
    tabpfn_columnwise_impute,
    tabpfn_unsupervised_impute,
)
from tabular_models.modeling import tabpfn_regressor
from tabular_models.rr9_retina import load_rr9_retina

plotting.style()
data = load_rr9_retina()
groups = data.df["group"]

RUN_OFFICIAL_IMPUTER = True                 # ~10 min; set False to skip
OFFICIAL_IMPUTER_BLOCKS = ["tunel", "hne"]  # the two n=23 assays
N_TOP_GENES = 200                           # Part B gene-wise TabPFN cost scales with this

# %% [markdown]
# ## Part A: recover hidden phenotype assays
#
# The table holds 100 mice: group one-hot plus every phenotype column except ZO-1 (data-quality flag). For each assay,
# the mice that have it are split into 5 folds. Each fold's whole assay block is hidden and re-imputed.
#
# **Metrics**
# - **NRMSE**: error in units of each column's SD. 1.0 is about what filling with the column mean scores, and lower is
#   better.
# - **Spearman ρ**: does the imputation rank the hidden mice in the right order?
#
# Column mean scores ρ < 0 by construction. Its constant fill shifts with each fold's composition, which is the same
# small-sample artifact as in notebook 02.

# %%
pheno = {assay: cols for assay, cols in data.phenotypes.items() if assay != "zo1"}
pheno_cols = [c for cols in pheno.values() for c in cols]
X = pd.concat([pd.get_dummies(groups, prefix="group", dtype=float), data.df[pheno_cols]], axis=1)
blocks = {a: pheno[a] for a in ["tunel", "hne", "microct", "pna", "pecam"]}


def hidden_cols(masked, rows):
    return [c for c in pheno_cols if masked.loc[rows, c].isna().any()]


methods = {
    "TabPFN-3.5 column-wise": lambda M, rows: tabpfn_columnwise_impute(M, columns=hidden_cols(M, rows)),
    "column mean": lambda M, rows: mean_impute(M),
    "group mean": lambda M, rows: group_mean_impute(M, groups),
    "KNN (reference notebook)": lambda M, rows: M.assign(**knn_impute(M[pheno_cols])),  # no group label
    "KNN + group label": lambda M, rows: knn_impute(M),
    "IterativeImputer": lambda M, rows: iterative_impute(M),
}

t0 = time.time()
cells = block_masking_benchmark(X, blocks, methods)
print(f"{len(cells)} hidden cells scored, {time.time() - t0:.0f}s")

if RUN_OFFICIAL_IMPUTER:
    t0 = time.time()
    official = block_masking_benchmark(
        X, {b: blocks[b] for b in OFFICIAL_IMPUTER_BLOCKS},
        {"TabPFN official imputer (Fast, 1 perm)": lambda M, rows: tabpfn_unsupervised_impute(M, rows)},
    )
    cells = pd.concat([cells, official], ignore_index=True)
    print(f"official imputer: {time.time() - t0:.0f}s")

# %%
folds = nrmse_by_fold(cells, X)
nrmse = folds.groupby(["method", "block"], sort=False)["nrmse"].mean().unstack().round(2)
rho = rank_agreement(cells).pivot(index="method", columns="block", values="spearman").reindex(nrmse.index).round(2)
display(nrmse.rename_axis(columns="NRMSE (lower is better)"))
rho.rename_axis(columns="Spearman ρ (higher is better)")

# %%
plotting.plot_model_comparison(
    {b: folds[folds["block"] == b].rename(columns={"method": "model", "fold": "repeat"}) for b in blocks},
    "nrmse", reference=1.0, xlim=(0, 2),
    title="Recovering hidden assay blocks: NRMSE (mean ± SD over folds; dashed = column-mean level)",
);

# %%
show = ["group mean", "KNN (reference notebook)", "TabPFN-3.5 column-wise"]
if RUN_OFFICIAL_IMPUTER:
    show.append("TabPFN official imputer (Fast, 1 perm)")
col = "Density_tunel"
fig, axes = plt.subplots(1, len(show), figsize=(3.2 * len(show), 3.2), sharex=True, sharey=True)
for ax, method in zip(axes, show):
    c = cells[(cells["column"] == col) & (cells["method"] == method)]
    lim = (c[["true", "imputed"]].min().min() * 0.9, c[["true", "imputed"]].max().max() * 1.05)
    ax.plot(lim, lim, color=plotting.MUTED, lw=1, zorder=0)
    ax.scatter(c["true"], c["imputed"], s=22, color=plotting.model_color(method) if "TabPFN" in method else "#0b0b0b")
    ax.set_title(method, fontsize=9, loc="left")
    ax.set_xlabel("true")
    ax.grid(True)
axes[0].set_ylabel("imputed")
fig.suptitle(f"{col}: true vs imputed for held-out mice (diagonal = perfect)", x=0.01, ha="left", fontsize=11)
fig.tight_layout()

# %% [markdown]
# ## Part B: RNA-seq imputation, the reference notebook's own check
#
# ### B1. Reproducing the reference notebook's validation (and a column-labelling bug)
#
# The reference notebook (cells 47-50) hides the RNA-seq of F11 and GC11, re-imputes it with its two-stage KNN, and
# reports Spearman ρ = −0.032 and −0.010 between real and imputed profiles. The cell below re-runs that procedure
# exactly, with two ways of labelling the imputer's output.
#
# Cells 43-45 and 49 build the KNN input as `[36 phenotype columns, genes, proteins]` but label the output with
# `merged_scaled`'s order, `[genes, proteins, phenotypes]`. Every label is therefore shifted by 36 columns.

# %%
merged_order = data.genes + data.proteins + data.phenotype_columns  # the notebook's merged_scaled column order
scaled = pd.DataFrame(MinMaxScaler().fit_transform(data.df[merged_order]), index=data.df.index, columns=merged_order)
knn = KNNImputer(n_neighbors=2, weights="distance")
imp_phys = pd.DataFrame(knn.fit_transform(scaled[data.phenotype_columns]), index=scaled.index,
                        columns=data.phenotype_columns)
omics = scaled[data.genes + data.proteins].copy()
omics.loc[["F11", "GC11"]] = np.nan
arr = knn.fit_transform(pd.concat([imp_phys, omics], axis=1))  # columns: [phenotypes, genes, proteins]

as_notebook = pd.DataFrame(arr, index=scaled.index, columns=merged_order)  # notebook's labels (shifted)
correct = pd.DataFrame(arr, index=scaled.index, columns=data.phenotype_columns + data.genes + data.proteins)
pd.DataFrame({
    "notebook labelling": [spearmanr(scaled.loc[m, data.genes], as_notebook.loc[m, data.genes])[0] for m in ["F11", "GC11"]],
    "correct labelling": [spearmanr(scaled.loc[m, data.genes], correct.loc[m, data.genes])[0] for m in ["F11", "GC11"]],
}, index=["F11", "GC11"]).round(3)

# %% [markdown]
# The notebook's labelling reproduces its reported −0.032 and −0.010 exactly. The correct labelling gives clearly positive
# correlations, so **the reported validation measures the bug, not the imputer.**
#
# **The same shift is in the main imputed table** (cell 45, written to `imp_df_knn.csv` for the GAN). Under the notebook's
# labels, even *observed* values move:

# %%
gene = data.genes[100]
pd.DataFrame({"observed (scaled)": scaled.loc[["F15", "GC15"], gene],
              "same cell in notebook-labelled table": as_notebook.loc[["F15", "GC15"], gene]}).round(4)

# %% [markdown]
# ### B2. Leave-one-mouse-out RNA-seq imputation (all 16 RNA-seq mice)
#
# Each RNA-seq mouse's whole profile is hidden in turn and re-imputed. The score is Spearman ρ between the real and
# imputed profiles over the top `N_TOP_GENES` most variable genes, on the notebook's MinMax scale.
#
# **Methods**
# - **group mean**: average profile of the other RNA-seq mice in the same group.
# - **KNN (reference notebook, correctly labelled)**: the notebook's two-stage KNN on the full table.
# - **TabPFN-3.5-Fast gene-wise**: one regressor per gene, trained on the other 15 RNA-seq mice. Predictors are the
#   group label plus all phenotype columns.
#
# For a held-out mouse, the only information about its genes is its group and its phenotypes. RNA-seq and proteomics
# were never measured on the same mice, so no imputer can do better than what those inputs reveal.

# %%
top_genes = data.df[data.genes].var().nlargest(N_TOP_GENES).index.tolist()
rna_mice = data.df.index[data.df[data.genes].notna().all(axis=1)]
predictors = pd.concat([pd.get_dummies(groups, prefix="group", dtype=float), data.df[data.phenotype_columns]], axis=1)
gene_scale = MinMaxScaler().fit(data.df.loc[rna_mice, top_genes])


def profile_rho(mouse, imputed):
    true = gene_scale.transform(data.df.loc[[mouse], top_genes])[0]
    return spearmanr(true, gene_scale.transform(imputed.to_frame().T[top_genes])[0])[0]


rows = []
t0 = time.time()
for mouse in rna_mice:
    others = rna_mice.drop(mouse)
    same = others[groups[others] == groups[mouse]]
    rows.append({"mouse": mouse, "method": "group mean", "rho": profile_rho(mouse, data.df.loc[same, top_genes].mean())})

    omics_masked = scaled[data.genes + data.proteins].copy()
    omics_masked.loc[mouse] = np.nan
    knn_out = pd.DataFrame(knn.fit_transform(pd.concat([imp_phys, omics_masked], axis=1)), index=scaled.index,
                           columns=data.phenotype_columns + data.genes + data.proteins)
    # back to the original scale of each gene, so every method is scored the same way
    knn_genes = knn_out.loc[mouse, top_genes] * (data.df[top_genes].max() - data.df[top_genes].min()) + data.df[top_genes].min()
    rows.append({"mouse": mouse, "method": "KNN (reference notebook, correctly labelled)", "rho": profile_rho(mouse, knn_genes)})

    tabpfn_genes = pd.Series({g: tabpfn_regressor(fast=True).fit(predictors.loc[others], data.df.loc[others, g])
                              .predict(predictors.loc[[mouse]])[0] for g in top_genes})
    rows.append({"mouse": mouse, "method": "TabPFN-3.5-Fast gene-wise", "rho": profile_rho(mouse, tabpfn_genes)})
print(f"{len(rna_mice)} mice x {N_TOP_GENES} genes, {time.time() - t0:.0f}s")

lomo = pd.DataFrame(rows)
lomo["group"] = groups[lomo["mouse"]].astype(str).to_numpy()
lomo.groupby("method", sort=False)["rho"].describe()[["mean", "std", "min", "max"]].round(3)

# %%
methods_b = lomo["method"].unique()
fig, ax = plt.subplots(figsize=(7, 3))
rng = np.random.default_rng(0)
for i, m in enumerate(methods_b):
    v = lomo.loc[lomo["method"] == m, "rho"]
    color = plotting.HIGHLIGHT if "TabPFN" in m else plotting.BASELINE
    ax.scatter(v, i + rng.uniform(-0.12, 0.12, len(v)), s=22, color=color, alpha=0.85)
    ax.plot([v.mean()] * 2, [i - 0.3, i + 0.3], color=color, lw=2)
ax.axvline(0, color="#0b0b0b", lw=0.8)
ax.set_yticks(range(len(methods_b)), methods_b)
ax.invert_yaxis()
ax.set_xlabel(f"Spearman ρ, real vs imputed profile ({N_TOP_GENES} genes)")
ax.set_title("Leave-one-mouse-out RNA-seq imputation (dots = mice, bar = mean)", loc="left", fontsize=10)
fig.tight_layout()

# %% [markdown]
# ## Takeaways
#
# _Filled in after the first full run._

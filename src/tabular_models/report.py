"""Result caching and the larger figures for the overview notebook (``00_rr9_tabpfn_overview``).

Long computations are pickled in ``data/results/``, keyed by their settings, so re-running the
notebook (e.g. right before a talk) redraws every table and figure without refitting anything.
Changing a setting changes the key, so stale results are never reused.

Figures follow ``plotting``: TabPFN in the highlight color, everything else gray, groups on
the x axis rather than in color.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tabular_models import plotting
from tabular_models.osdr import data_dir
from tabular_models.rr9_retina import GROUPS, RR9Retina

INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
EXTRAPOLATED_BG = "#f3f2ef"


def fmt_seconds(seconds: float) -> str:
    return f"{seconds:.0f}s" if seconds < 90 else f"{seconds / 60:.1f} min"


def cached(name: str, compute: Callable[[], object], recompute: bool = False, **settings) -> object:
    """``compute()``, saved as ``data/results/{name}-{hash of settings}.pkl`` and loaded from there next time."""
    key = hashlib.sha1(repr(sorted(settings.items())).encode()).hexdigest()[:8]
    path = data_dir() / "results" / f"{name}-{key}.pkl"
    if path.exists() and not recompute:
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(path.stat().st_mtime))
        print(f"{name}: loaded the result computed {when} (RECOMPUTE = True to redo)")
        return pd.read_pickle(path)
    t0 = time.time()
    result = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(result, path)
    print(f"{name}: computed in {fmt_seconds(time.time() - t0)}")
    return result


def _group_axis(ax, groups: list[str]) -> None:
    ax.set_xticks(range(len(groups)), groups)
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.grid(axis="y")
    ax.grid(axis="x", visible=False)


def _jitter(rng, n: int, width: float = 0.06) -> np.ndarray:
    return rng.uniform(-width, width, n)


# Part 1: data ----------------------------------------------------------------------------------


def availability_figure(data: RR9Retina):
    """Mice x assays: which measurements exist (one row per mouse, grouped)."""
    avail = data.availability()
    fig, ax = plt.subplots(figsize=(6.5, 7))
    ax.imshow(avail.to_numpy(), aspect="auto", interpolation="none",
              cmap=plt.matplotlib.colors.ListedColormap([plotting.MUTED, plotting.HIGHLIGHT]))
    ax.set_xticks(range(avail.shape[1]), avail.columns, rotation=45, ha="right")
    ax.grid(False)
    groups = data.df["group"].astype(str).to_numpy()
    starts = [0] + [i for i in range(1, len(groups)) if groups[i] != groups[i - 1]]
    for s in starts[1:]:
        ax.axhline(s - 0.5, color="white", lw=3)
    ends = starts[1:] + [len(groups)]
    ax.set_yticks([(s + e - 1) / 2 for s, e in zip(starts, ends)], [groups[s] for s in starts])
    ax.set_title("Which mice have which assays (blue = measured, one row per mouse)", loc="left", fontsize=11)
    fig.tight_layout()
    return fig


def by_group_figure(df: pd.DataFrame, columns: dict[str, str], ylabel: str, title: str):
    """One panel per column: every mouse as a dot, a box per group, flight highlighted."""
    fig, axes = plt.subplots(1, len(columns), figsize=(4.6 * len(columns), 3.6), sharey=True, squeeze=False)
    rng = np.random.default_rng(0)
    for ax, (name, col) in zip(axes[0], columns.items()):
        for i, g in enumerate(GROUPS):
            vals = df.loc[df["group"] == g, col].dropna()
            color = plotting.HIGHLIGHT if g == "F" else plotting.BASELINE
            ax.boxplot(vals, positions=[i], widths=0.5, showfliers=False,
                       medianprops={"color": color, "lw": 2}, boxprops={"color": plotting.MUTED},
                       whiskerprops={"color": plotting.MUTED}, capprops={"color": plotting.MUTED})
            ax.scatter(i + _jitter(rng, len(vals), 0.15), vals, s=14, color=color, alpha=0.8, zorder=3)
        _group_axis(ax, GROUPS)
        ax.set_title(name, loc="left", fontsize=10)
    axes[0][0].set_ylabel(ylabel)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    return fig


# Part 2: classification ------------------------------------------------------------------------


def permutation_figure(perm: pd.DataFrame, nulls: dict[str, np.ndarray], model: str):
    """Observed AUC (blue line) against the label-shuffled null (gray histogram), one panel per task."""
    fig, axes = plt.subplots(1, len(perm), figsize=(3.3 * len(perm), 2.7), sharey=True, squeeze=False)
    for ax, (task, row) in zip(axes[0], perm.iterrows()):
        ax.hist(nulls[task], bins=20, range=(0, 1), color=plotting.MUTED)
        ax.axvline(row["AUC"], color=plotting.HIGHLIGHT, lw=2)
        ax.set_title(f"{task}\np = {row['p']:.2f}", fontsize=9, loc="left")
        ax.set_xlabel("AUC")
        ax.grid(False)
    axes[0][0].set_ylabel("label shuffles")
    fig.suptitle(f"{model} AUC (blue) vs AUCs after shuffling the labels (gray)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    return fig


# Part 3: phenotype prediction ------------------------------------------------------------------


def interval_figure(intervals: dict[str, pd.DataFrame], model: str):
    """Leave-one-out 80% intervals, predicted medians and observed values for every mouse."""
    fig, axes = plt.subplots(1, len(intervals), figsize=(3.4 * len(intervals), 3.4), squeeze=False)
    for ax, (name, q) in zip(axes[0], intervals.items()):
        x = np.arange(len(q))
        ax.vlines(x, q["q0.1"], q["q0.9"], color="#86b6ef", lw=4, label="80% interval")
        ax.scatter(x, q["q0.5"], marker="_", s=120, color=plotting.HIGHLIGHT, label="predicted median", zorder=3)
        ax.scatter(x, q["y"], s=18, color=INK, label="measured", zorder=4)
        groups = q["group"].astype(str).to_numpy()
        ticks = [i for i in range(len(groups)) if i == 0 or groups[i] != groups[i - 1]]
        ax.set_xticks(ticks, [groups[i] for i in ticks])
        ax.set_title(f"{name}\n{q['inside'].mean():.0%} inside (target 80%)", fontsize=9, loc="left")
        ax.grid(axis="y")
        ax.grid(axis="x", visible=False)
    fig.suptitle(f"{model}: leave-one-out predictions with 80% intervals (mice ordered by group)",
                 x=0.01, ha="left", fontsize=11)
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="upper right", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def what_if_figure(shift: pd.Series, groups: pd.Series, observed: float, target: str):
    """Per-mouse predicted change when the condition label is switched from GC to F."""
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    rng = np.random.default_rng(0)
    for i, g in enumerate(GROUPS):
        vals = shift[groups == g]
        ax.scatter(i + _jitter(rng, len(vals), 0.15), vals, s=16, color=plotting.HIGHLIGHT, alpha=0.8)
    ax.axhline(observed, color=plotting.BASELINE, ls="--", lw=1)
    ax.text(0.99, observed, "measured F − GC difference ", transform=ax.get_yaxis_transform(),
            ha="right", va="bottom", fontsize=8, color=INK_SECONDARY)
    ax.axhline(0, color=INK, lw=0.8)
    _group_axis(ax, GROUPS)
    ax.set_xticks(range(len(GROUPS)), [f"{g} mice" for g in GROUPS])
    ax.set_ylabel(f"Δ {target}")
    ax.set_title(f"Twin what-if: predicted {target} labelled F minus labelled GC, per mouse", loc="left", fontsize=10)
    fig.tight_layout()
    return fig


# Part 4: imputation ----------------------------------------------------------------------------


def true_vs_imputed_figure(cells: pd.DataFrame, column: str, methods: dict[str, str]):
    """Held-out mice: measured value vs each method's imputation (diagonal = perfect)."""
    fig, axes = plt.subplots(1, len(methods), figsize=(3.2 * len(methods), 3.3), sharex=True, sharey=True,
                             squeeze=False)
    sub = cells[cells["column"] == column]
    lo, hi = sub[["true", "imputed"]].min().min(), sub[["true", "imputed"]].max().max()
    pad = 0.05 * (hi - lo)
    for ax, (method, color) in zip(axes[0], methods.items()):
        c = sub[sub["method"] == method]
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=plotting.MUTED, lw=1, zorder=0)
        ax.scatter(c["true"], c["imputed"], s=22, color=color)
        ax.set_title(method, fontsize=9, loc="left")
        ax.set_xlabel("measured")
        ax.grid(True)
    axes[0][0].set_ylabel("imputed")
    fig.suptitle(f"{column}: measured vs imputed for held-out mice", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    return fig


def imputed_values_figure(
    X: pd.DataFrame,
    completed: dict[str, list[pd.DataFrame]],
    groups: pd.Series,
    columns: dict[str, str],
    colors: dict[str, str],
):
    """Measured values (black) next to each method's imputed values, per group.

    Groups with no measurement of a column are shaded: every value there is extrapolated.
    Multiple-imputation draws are pooled, so that method shows more dots per group.
    """
    groups = groups.astype(str)
    methods = list(completed)
    offsets = np.linspace(-0.3, 0.3, len(methods) + 1)
    fig, axes = plt.subplots(1, len(columns), figsize=(5.2 * len(columns), 3.8), squeeze=False)
    rng = np.random.default_rng(0)
    for ax, (name, col) in zip(axes[0], columns.items()):
        missing = X[col].isna()
        for i, g in enumerate(GROUPS):
            in_g = groups == g
            measured = X.loc[in_g & ~missing, col]
            if measured.empty:
                ax.axvspan(i - 0.45, i + 0.45, color=EXTRAPOLATED_BG, zorder=0)
            ax.scatter(i + offsets[0] + _jitter(rng, len(measured), 0.04), measured, s=16, color=INK, zorder=3)
            rows = X.index[in_g & missing]
            for k, method in enumerate(methods):
                vals = pd.concat([d.loc[rows, col] for d in completed[method]])
                ax.scatter(i + offsets[k + 1] + _jitter(rng, len(vals), 0.04), vals, s=9, alpha=0.6,
                           color=colors[method], zorder=2, linewidths=0)
        _group_axis(ax, GROUPS)
        ax.set_title(name, loc="left", fontsize=10)
    handles = [plt.Line2D([], [], marker="o", ls="", color=INK, label="measured")] + [
        plt.Line2D([], [], marker="o", ls="", color=colors[m], label=m) for m in methods
    ] + [plt.matplotlib.patches.Patch(color=EXTRAPOLATED_BG, label="group never measured")]
    fig.legend(handles=handles, loc="upper right", ncol=3, fontsize=8, frameon=False)
    fig.suptitle("Measured vs imputed values by group", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    return fig


def draw_spread_figure(
    X: pd.DataFrame,
    draws: list[pd.DataFrame],
    point_fill: pd.DataFrame,
    groups: pd.Series,
    column: str,
    labels: tuple[str, str],
    colors: tuple[str, str],
):
    """Every mouse in group order: measured value, or the imputation draws plus the point fill.

    The spread of the draws is the imputation uncertainty. It should be wider where the
    imputer has less to go on, e.g. in a group that was never measured.
    """
    groups = groups.astype(str)
    order = [m for g in GROUPS for m in X.index[groups == g]]
    fig, ax = plt.subplots(figsize=(11, 3.6))
    stacked = np.column_stack([d.loc[order, column].to_numpy() for d in draws])
    for x, mouse in enumerate(order):
        if pd.notna(X.loc[mouse, column]):
            ax.scatter(x, X.loc[mouse, column], s=16, color=INK, zorder=3)
        else:
            ax.vlines(x, stacked[x].min(), stacked[x].max(), color=colors[1], lw=1.5, alpha=0.5)
            ax.scatter(np.full(len(draws), x), stacked[x], s=7, color=colors[1], alpha=0.7, linewidths=0)
            ax.scatter(x, point_fill.loc[mouse, column], marker="_", s=60, color=colors[0], zorder=4)
    starts = [0] + [i for i in range(1, len(order)) if groups[order[i]] != groups[order[i - 1]]]
    for s in starts[1:]:
        ax.axvline(s - 0.5, color=plotting.MUTED, lw=1)
    ends = starts[1:] + [len(order)]
    for s, e in zip(starts, ends):
        if X.loc[order[s:e], column].isna().all():
            ax.axvspan(s - 0.5, e - 0.5, color=EXTRAPOLATED_BG, zorder=0)
    ax.set_xticks([(s + e - 1) / 2 for s, e in zip(starts, ends)], [groups[order[s]] for s in starts])
    ax.set_xlim(-1, len(order))
    ax.grid(axis="y")
    ax.grid(axis="x", visible=False)
    ax.set_ylabel(column)
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=INK, label="measured"),
        plt.Line2D([], [], marker="o", ls="", color=colors[1], label=f"{labels[1]} (one dot per draw)"),
        plt.Line2D([], [], marker="_", ls="", ms=10, color=colors[0], label=labels[0]),
        plt.matplotlib.patches.Patch(color=EXTRAPOLATED_BG, label="group never measured"),
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, -0.12), ncol=4, fontsize=8, frameon=False)
    ax.set_title(f"{column}: imputation uncertainty, mouse by mouse", loc="left", fontsize=11)
    fig.tight_layout()
    return fig


def profile_rho_figure(lomo: pd.DataFrame, n_genes: int):
    """Leave-one-mouse-out RNA-seq imputation: one dot per mouse, bar at the mean."""
    methods = lomo["method"].unique()
    fig, ax = plt.subplots(figsize=(7.5, 0.6 * len(methods) + 1.2))
    rng = np.random.default_rng(0)
    for i, m in enumerate(methods):
        v = lomo.loc[lomo["method"] == m, "rho"]
        color = plotting.HIGHLIGHT if "TabPFN" in m else plotting.BASELINE
        ax.scatter(v, i + _jitter(rng, len(v), 0.12), s=22, color=color, alpha=0.85)
        ax.plot([v.mean()] * 2, [i - 0.3, i + 0.3], color=color, lw=2)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(range(len(methods)), methods)
    ax.invert_yaxis()
    ax.set_xlabel(f"Spearman ρ, real vs imputed expression profile ({n_genes} genes)")
    ax.set_title("Hide one mouse's RNA-seq, impute it, compare (dots = mice, bar = mean)", loc="left", fontsize=10)
    fig.tight_layout()
    return fig


# Part 5: synthetic data ------------------------------------------------------------------------


def synthetic_figure(
    table: pd.DataFrame,
    groups: pd.Series,
    synthetic: dict[str, pd.DataFrame],
    features: list[str],
    colors: dict[str, str],
):
    """Real mice (dots) next to synthetic mice from each generator (boxes), per group."""
    groups = groups.astype(str)
    present = [g for g in GROUPS if g in set(groups)]
    fig, axes = plt.subplots(1, len(features), figsize=(4.6 * len(features), 3.5), squeeze=False)
    rng = np.random.default_rng(0)
    for ax, feat in zip(axes[0], features):
        for i, g in enumerate(present):
            real = table.loc[groups == g, feat].dropna()
            if real.empty:
                ax.axvspan(i - 0.45, i + 0.45, color=EXTRAPOLATED_BG, zorder=0)
                continue
            ax.scatter(i - 0.27 + _jitter(rng, len(real)), real, s=14, color=INK, zorder=3)
            for k, (name, syn) in enumerate(synthetic.items()):
                vals = syn.loc[syn["group"] == g, feat].dropna()
                color = colors[name]
                ax.boxplot(vals, positions=[i + 0.05 + 0.25 * k], widths=0.2, showfliers=False,
                           medianprops={"color": color, "lw": 2}, boxprops={"color": color},
                           whiskerprops={"color": color}, capprops={"color": color})
        _group_axis(ax, present)
        ax.set_title(feat, loc="left", fontsize=10)
    handles = [plt.Line2D([], [], marker="o", ls="", color=INK, label="real mice")] + [
        plt.Line2D([], [], color=colors[n], lw=2, label=f"synthetic: {n}") for n in synthetic
    ]
    fig.legend(handles=handles, loc="upper right", ncol=3, fontsize=8, frameon=False)
    fig.suptitle("Real vs synthetic mice by group (box = middle 50% of synthetic mice)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return fig

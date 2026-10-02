"""Shared matplotlib helpers so every notebook draws model comparisons the same way.

Color carries one job here: TabPFN (highlight) vs everything else (baseline gray).
Group identity is carried by axis position, not hue.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

HIGHLIGHT = "#2a78d6"  # TabPFN
SECONDARY = "#eb6834"  # second highlight (e.g. TabPFN-Fast, or Flight)
BASELINE = "#8a8984"
MUTED = "#d9d8d4"


def style() -> None:
    """Quiet axes and grid for notebook figures."""
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "x",
            "grid.color": "#e6e5e1",
            "grid.linewidth": 0.8,
            "axes.edgecolor": "#8a8984",
            "axes.labelcolor": "#52514e",
            "xtick.color": "#52514e",
            "ytick.color": "#52514e",
            "font.size": 10,
        }
    )


def model_color(name: str) -> str:
    if name.lower().startswith("tabpfn") and "fast" in name.lower():
        return SECONDARY
    return HIGHLIGHT if name.lower().startswith("tabpfn") else BASELINE


def plot_model_comparison(
    results: dict[str, pd.DataFrame],
    metric: str,
    reference: float | None = None,
    xlim: tuple[float, float] | None = None,
    title: str | None = None,
):
    """One panel per task: mean +/- SD (over CV repeats) of ``metric`` for each model.

    ``results`` maps task name -> per-repeat frame from ``evaluate_classifiers`` /
    ``evaluate_regressors``. ``reference`` draws a dashed line (e.g. chance AUC 0.5).
    Means outside ``xlim`` are drawn as an arrow at the edge, labelled with the true value.
    """
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 0.45 * max(len(r["model"].unique()) for r in results.values()) + 1.2),
                             sharex=True, squeeze=False)
    for ax, (task, res) in zip(axes[0], results.items()):
        stats = res.groupby("model", sort=False)[metric].agg(["mean", "std"]).fillna(0)
        ypos = range(len(stats))[::-1]
        for y, (model, row) in zip(ypos, stats.iterrows()):
            color = model_color(model)
            if xlim and not xlim[0] <= row["mean"] <= xlim[1]:
                edge = xlim[0] if row["mean"] < xlim[0] else xlim[1]
                ax.plot(edge, y, marker="<" if row["mean"] < xlim[0] else ">", ms=8, color=color, clip_on=False)
                x_label = edge
            else:
                ax.errorbar(row["mean"], y, xerr=row["std"], fmt="o", ms=7, color=color, ecolor=color,
                            elinewidth=2, capsize=0)
                x_label = row["mean"]
            ax.annotate(f"{row['mean']:.2f}", (x_label, y), xytext=(0, 7), textcoords="offset points",
                        ha="left" if x_label == (xlim or (None,))[0] else "center", fontsize=8, color="#52514e")
        ax.set_yticks(list(ypos), stats.index)
        ax.set_title(task, fontsize=10, loc="left")
        if reference is not None:
            ax.axvline(reference, color=BASELINE, lw=1, ls="--", zorder=0)
        if xlim:
            ax.set_xlim(*xlim)
        ax.set_xlabel(metric)
    for ax in axes[0][1:]:
        ax.tick_params(labelleft=True)
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    return fig

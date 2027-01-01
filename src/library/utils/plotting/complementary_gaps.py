#   Copyright 2026 Seweryn Dynerowicz
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#          http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas

from library.utils.plotting.common import load_dataframe


def load_complementary_gaps(*filenames: Path) -> pandas.DataFrame:
    return load_dataframe(
        pandas.DataFrame(
            {
                "scenario": pandas.Series(dtype=str),
                "k": pandas.Series(dtype=int),
                "complementary_gap": pandas.Series(dtype=float),
                "hard_surviving_shots": pandas.Series(dtype=float),
                "hard_logical_errors": pandas.Series(dtype=float),
            }
        ),
        *filenames,
    ).sort_values(["scenario", "k", "complementary_gap"], ignore_index=True)


# Thanks, Claude.AI (December 2026)
def plot_complementary_gap_distributions(
    results_gap: pandas.DataFrame,
    title: str = "Complementary gap distribution",
    figsize: tuple[float, float] = (14, 5),
    fontsize: int = 12,
    cmap: str = "viridis",
):
    finite = results_gap[np.isfinite(results_gap["complementary_gap"])]
    groups = list(finite.groupby("scenario", sort=False))
    fig, axes = plt.subplots(1, len(groups), figsize=figsize, squeeze=False)

    gaps = finite["complementary_gap"]
    norm = plt.Normalize(vmin=gaps.min(), vmax=gaps.max() + 1)
    colormap = plt.get_cmap(cmap)

    for ax, (scenario, selected) in zip(axes[0, :], groups):
        histogram = selected.pivot_table(
            index="k",
            columns="complementary_gap",
            values="hard_logical_errors",
            aggfunc="sum",
            fill_value=0,
        )
        positions = np.arange(len(histogram.index))
        bottom = np.zeros(len(histogram.index))
        for gap in histogram.columns:
            heights = histogram[gap].to_numpy()
            mask = heights > 0
            ax.bar(
                positions[mask],
                heights[mask],
                bottom=bottom[mask],
                color=colormap(norm(gap)),
                linewidth=0,
            )
            bottom += heights

        nonzero = bottom > 0
        ax.bar(
            positions[nonzero],
            bottom[nonzero],
            fill=False,
            edgecolor="black",
            linewidth=0.8,
        )
        ax.set_xlim(positions[0] - 0.6, positions[-1] + 0.6)
        ax.set_xticks(positions, [str(k) for k in histogram.index])
        ax.set_xlabel("Number of faults [k]", fontsize=fontsize)
        ax.set_title(scenario, fontsize=fontsize)

    axes[0, 0].set_ylabel("Hard logical errors count", fontsize=fontsize)
    colorbar = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=colormap), ax=axes[0, :].tolist()
    )
    colorbar.set_label("Complementary gap [dB]", fontsize=fontsize)
    fig.suptitle(title)
    plt.show()


# Thanks, Claude.AI (December 2026)
def plot_complementary_gap_histogram(
    results_gap: pandas.DataFrame,
    title: str = "Complementary gap distribution",
    figsize: tuple[float, float] = (14, 5),
    fontsize: int = 12,
    cmap: str = "viridis",
):
    finite = results_gap[np.isfinite(results_gap["complementary_gap"])]
    groups = list(finite.groupby("scenario", sort=False))
    fig, axes = plt.subplots(1, len(groups), figsize=figsize, squeeze=False)

    gaps = finite["complementary_gap"]
    norm = plt.Normalize(vmin=gaps.min(), vmax=gaps.max() + 1)
    colormap = plt.get_cmap(cmap)

    for ax, (scenario, selected) in zip(axes[0, :], groups):
        histogram = (
            selected.groupby("complementary_gap")["hard_logical_errors"]
            .sum()
            .sort_index()
        )

        ax.bar(
            histogram.index,
            histogram.to_numpy(),
            width=0.8,
            align="center",
            color=colormap(norm(histogram.index.to_numpy())),
            edgecolor="black",
        )

        ax.set_xlim(histogram.index.min() - 0.6, histogram.index.max() + 0.6)
        ticks = np.arange(0, histogram.index.max() + 1, 5)
        ax.set_xticks(ticks, [f"{g:.0f}" for g in ticks])
        ax.set_xlabel("Complementary gap [dB]", fontsize=fontsize)
        ax.set_title(scenario, fontsize=fontsize)

    axes[0, 0].set_ylabel("Undetected logical errors", fontsize=fontsize)
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()


def plot_complementary_gap_threshold(
    distribution: pandas.DataFrame,
    title: str = "Complementary gap threshold",
    threshold: Optional[float] = None,
    figsize: tuple[float, float] = (14, 7),
):
    """Gap densities (top) and the rates obtained per threshold (bottom).

    Expects the output of `compute_gap_distribution`; shots with an infinite gap only
    contribute to the cumulative rates, not to the densities.
    """
    finite = distribution[np.isfinite(distribution["complementary_gap"])]
    if finite.empty:
        raise ValueError("No finite complementary gap in the distribution.")

    fig, (density_ax, rates_ax) = plt.subplots(2, 1, figsize=figsize, sharex=True)

    gaps = finite["complementary_gap"]
    density_ax.bar(
        gaps,
        finite["shots"].where(finite["shots"] > 0),
        width=1.0,
        align="edge",
        color="C0",
        alpha=0.5,
        label="All shots",
    )
    density_ax.bar(
        gaps,
        finite["errors"].where(finite["errors"] > 0),
        width=1.0,
        align="edge",
        color="C3",
        alpha=0.8,
        label="Logical errors",
    )
    density_ax.set_yscale("log")
    density_ax.set_ylabel("Probability per dB")
    density_ax.grid(which="major", alpha=0.3)
    density_ax.legend(loc="upper right")

    rates = finite["logical_error_rate"]
    rates_ax.plot(
        gaps,
        rates.where(rates > 0),
        color="C3",
        marker="o",
        markersize=3,
        label="Logical error rate (gap ≥ T)",
    )
    rates_ax.set_yscale("log")
    rates_ax.set_ylabel("Logical error rate")
    rates_ax.set_xlabel("Threshold T [dB]")
    rates_ax.grid(which="major", alpha=0.3)

    survival_ax = rates_ax.twinx()
    survival_ax.plot(
        gaps,
        finite["survival_rate"],
        color="C0",
        marker="s",
        markersize=3,
        label="Survival rate (gap ≥ T)",
    )
    survival_ax.set_ylim(0.0, 1.05)
    survival_ax.set_ylabel("Survival rate")

    handles = rates_ax.get_legend_handles_labels()
    extra = survival_ax.get_legend_handles_labels()
    rates_ax.legend(handles[0] + extra[0], handles[1] + extra[1], loc="lower left")

    if threshold is not None:
        for ax in (density_ax, rates_ax):
            ax.axvline(threshold, color="black", linestyle="--", alpha=0.6)

    fig.suptitle(title)
    fig.tight_layout()
    plt.show(fig)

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

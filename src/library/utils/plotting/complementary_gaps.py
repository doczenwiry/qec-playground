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
from scipy.stats import binom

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


def _scenario_gap_rows(
    results_gap: pandas.DataFrame, scenario: str
) -> tuple[pandas.DataFrame, np.ndarray]:
    """Gap rows of a scenario, and the finite gap bins spanning its surviving shots."""
    gap = results_gap[results_gap["scenario"] == scenario]
    finite = gap[
        np.isfinite(gap["complementary_gap"]) & (gap["hard_surviving_shots"] > 0)
    ]
    if finite.empty:
        raise ValueError(f"No finite complementary gap recorded for {scenario}.")
    bins = np.arange(
        np.floor(finite["complementary_gap"].min()),
        np.floor(finite["complementary_gap"].max()) + 1,
    )
    return gap, bins


def _per_bin(
    gap: pandas.DataFrame, values: pandas.Series, bins: np.ndarray
) -> np.ndarray:
    """Sum of values per finite gap bin (infinite gaps are left out)."""
    totals = values.groupby(gap["complementary_gap"]).sum()
    return totals.reindex(bins, fill_value=0.0).to_numpy()


def _plot_logical_error_distribution(
    gap: pandas.DataFrame,
    values: pandas.Series,
    bins: np.ndarray,
    ylabel: str,
    title: str,
    threshold: Optional[float],
    fault_distance: Optional[int],
    figsize: tuple[float, float],
    fontsize: int,
    shots: Optional[pandas.Series] = None,
):
    """Bars of the values per gap bin, optionally split by fault weight.

    With a fault distance, the strata k < fault_distance form the bottom of each bar.
    With shots (surviving counts, so values must be counts too), the surviving shots
    without a logical error are stacked on top of the logical errors, and the selected
    threshold reports what it would discard. Rows with an infinite gap
    (always kept) are reported in the legend.
    """
    infinite = ~np.isfinite(gap["complementary_gap"])
    erroneous = gap["hard_logical_errors"] > 0
    below = (
        np.isfinite(gap["complementary_gap"]) & (gap["complementary_gap"] < threshold)
        if threshold is not None
        else pandas.Series(False, index=gap.index)
    )

    fig, ax = plt.subplots(figsize=figsize)
    if fault_distance is None:
        heights = _per_bin(gap, values, bins)
        ax.bar(
            bins,
            heights,
            width=0.8,
            color="C3",
            edgecolor="black",
            linewidth=0.6,
            label="Logical errors",
        )
        lowest = heights
        discarded = f"{values[below].sum():.3g} logical errors"
    else:
        low = gap["k"] < fault_distance
        heights_low = _per_bin(gap[low], values[low], bins)
        heights_high = _per_bin(gap[~low], values[~low], bins)
        ax.bar(
            bins,
            heights_low,
            width=0.8,
            color="C3",
            edgecolor="black",
            linewidth=0.6,
            label=f"Logical errors w/ k ≤ {fault_distance - 1}",
        )
        ax.bar(
            bins,
            heights_high,
            width=0.8,
            bottom=heights_low,
            color="C0",
            edgecolor="black",
            linewidth=0.6,
            label=f"Logical errors w/ k ≥ {fault_distance}",
        )
        heights = heights_low + heights_high
        lowest = heights_low
        discarded = (
            f"{values[below & low].sum():.3g} logical errors w/ k ≤ {fault_distance - 1}"
            f", {values[below & ~low].sum():.3g} w/ k ≥ {fault_distance}"
        )

    if shots is not None:
        ax.bar(
            bins,
            _per_bin(gap, shots - values, bins),
            width=0.8,
            bottom=heights,
            color="C2",
            edgecolor="black",
            linewidth=0.6,
            label="No logical error",
        )

    if threshold is not None:
        label = f"Selected threshold T = {threshold:g}"
        if shots is not None:
            label += (
                f"\ndiscards {shots[below].sum():.3g} of {shots.sum():.3g} shots"
                f"\nand {discarded}"
            )
        ax.axvline(
            threshold - 0.5, color="black", linestyle="--", alpha=0.6, label=label
        )
    if (infinite & erroneous).any() or (shots is not None and infinite.any()):
        label = f"Infinite gap (always kept): {values[infinite].sum():.3g} errors"
        if shots is not None:
            label += f", {shots[infinite].sum():.3g} shots"
        ax.plot([], [], " ", label=label)

    ax.set_yscale("log")
    positive = np.concatenate([lowest[lowest > 0], heights[heights > 0]])
    if positive.size:
        ax.set_ylim(bottom=positive.min() / 2)
    ax.set_xlabel("Complementary gap [dB]", fontsize=fontsize)
    ax.set_ylabel(ylabel, fontsize=fontsize)
    ax.grid(which="major", axis="y", alpha=0.3)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles[::-1],
        labels[::-1],
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        borderaxespad=0.0,
    )
    ax.set_title(title, fontsize=fontsize)
    fig.tight_layout()
    plt.show(fig)


def plot_logical_error_complementary_gaps(
    results_gap: pandas.DataFrame,
    scenario: str,
    title: str = "Complementary gap distribution of logical errors",
    fault_distance: Optional[int] = None,
    figsize: tuple[float, float] = (14, 5),
    fontsize: int = 12,
):
    """Raw surviving shots and logical error counts per complementary gap bin.

    Each bar stacks the logical errors and, on top, the shots surviving hard
    postselection without a logical error. With a
    fault distance, the logical errors are split into the strata k < fault_distance
    (bottom) and k >= fault_distance (top). The counts are summed over the strata as
    recorded (unweighted); rows with an infinite gap are reported in the legend.
    """
    gap, bins = _scenario_gap_rows(results_gap, scenario)
    _plot_logical_error_distribution(
        gap,
        gap["hard_logical_errors"],
        bins,
        ylabel="Number of shots",
        title=title,
        threshold=None,
        fault_distance=fault_distance,
        figsize=figsize,
        fontsize=fontsize,
        shots=gap["hard_surviving_shots"],
    )


def plot_complementary_gap_logical_error_probabilities(
    results_gap: pandas.DataFrame,
    results_cer: pandas.DataFrame,
    scenario: str,
    per: float = 1e-3,
    title: str = "Complementary gap distribution of logical errors",
    threshold: Optional[float] = None,
    fault_distance: Optional[int] = None,
    figsize: tuple[float, float] = (14, 5),
    fontsize: int = 12,
):
    """Probability that a shot carries a logical error, per complementary gap bin.

    Each stratum is reweighted by the binomial probability of k faults at the physical
    error rate per, as in `compute_gap_distribution`. With a fault distance, each bar is
    split into the strata k < fault_distance (bottom) and k >= fault_distance (top).
    Logical errors with an infinite gap are reported in the legend.
    """
    gap, bins = _scenario_gap_rows(results_gap, scenario)
    cer = results_cer[results_cer["scenario"] == scenario]
    if cer.empty:
        raise ValueError(f"No conditional error rates found for scenario {scenario}.")
    noise_sites = int(cer["noise_sites"].iloc[0])
    pmf = pandas.Series(binom.pmf(cer.index, noise_sites, per), index=cer.index)
    weight = (pmf / cer["total_shots"].where(cer["total_shots"] > 0)).fillna(0.0)
    weight /= float(pmf.sum())

    _plot_logical_error_distribution(
        gap,
        gap["hard_logical_errors"] * gap["k"].map(weight).fillna(0.0),
        bins,
        ylabel="P(logical error)",
        title=title,
        threshold=threshold,
        fault_distance=fault_distance,
        figsize=figsize,
        fontsize=fontsize,
    )

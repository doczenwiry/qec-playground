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
import matplotlib.transforms as tsf
import numpy as np
import pandas
from matplotlib.patches import Rectangle


def _load_dataframe(
    results: pandas.DataFrame,
    *filenames: Path,
):
    index = results.index.name
    columns = list(results.columns) if index is None else [index, *results.columns]
    datatypes = results.dtypes.to_dict()
    if index is not None:
        datatypes[index] = results.index.dtype

    for file in filenames:
        header = list(pandas.read_csv(file, nrows=0).columns)
        if not set(columns) <= set(header):
            raise ValueError(f"{file}: expected {columns}, got {header}")
        df = pandas.read_csv(file, dtype=datatypes, usecols=columns, index_col=index)
        results = pandas.concat([results, df], ignore_index=index is None)

    return results


def load_logical_error_rates(*filenames: Path) -> pandas.DataFrame:
    return _load_dataframe(
        pandas.DataFrame(
            {
                "scenario": pandas.Series(dtype=str),
                "circuit_hash": pandas.Series(dtype=str),
                "physical_error_rate": pandas.Series(dtype=float),
                "logical_error_rate": pandas.Series(dtype=float),
                "logical_error_rate_wald_ci": pandas.Series(dtype=float),
                "discarded_shots_rate": pandas.Series(dtype=float),
                "surviving_shots_rate": pandas.Series(dtype=float),
            }
        ),
        *filenames,
    ).sort_values(["scenario", "physical_error_rate"])


def plot_logical_error_rates(
    results_ler: pandas.DataFrame,
    results_cer: pandas.DataFrame,
    title: Optional[str] = None,
    label: Optional[str] = None,
    noise_levels: Optional[np.ndarray] = None,
    estimate_distance: bool = True,
):
    if noise_levels is None:
        noise_levels = np.logspace(-7, -2, num=11)

    fig, ler_ax = plt.subplots(nrows=1, ncols=1, figsize=(14, 5.5))

    scenarios = results_ler["scenario"].unique()

    slopes = (
        _compute_slope_estimate(results_ler, results_cer) if estimate_distance else {}
    )

    for index, scenario in enumerate(scenarios):
        ler = results_ler[results_ler["scenario"] == scenario]
        color = f"C{index}"
        identifier = (f"{label} {index} - " if label is not None else "") + scenario

        if scenario in slopes:
            slope, error = slopes[scenario]
            uncertainty = rf" \pm {error:.2f}" if np.isfinite(error) else ""
            identifier += rf" ($\approx p^{{{slope:.1f}{uncertainty}}}$)"

        ler_ax.plot(
            ler["physical_error_rate"],
            ler["logical_error_rate"],
            label=identifier,
            color=color,
            zorder=3,
            marker="o",
        )

        minimum = np.maximum(
            ler["logical_error_rate"] - ler["logical_error_rate_wald_ci"],
            ler["logical_error_rate"] * 1e-3,
        )
        maximum = ler["logical_error_rate"] + ler["logical_error_rate_wald_ci"]
        ler_ax.fill_between(
            ler["physical_error_rate"],
            minimum,
            maximum,
            color=color,
            zorder=2,
            alpha=0.2,
        )

    ler_ax.set_xlim(noise_levels.min(), noise_levels.max() + 0.125)
    ler_ax.set_ylim(1e-19, 1.5)

    ler_ax.loglog()
    ler_ax.grid(which="major", color="#000000", alpha=0.3)
    ler_ax.grid(which="minor", color="#DDDDDD", alpha=0.5)
    ler_ax.set_xlabel("Physical error rate")
    ler_ax.set_ylabel("Logical error rate")
    ler_ax.legend(loc="lower right")
    ler_ax.set_title(title or "Error rates")

    fig.set_dpi(120)
    fig.tight_layout()
    plt.show(fig)


def load_conditional_error_rates(*filenames: Path) -> pandas.DataFrame:
    return _load_dataframe(
        pandas.DataFrame(
            {
                "scenario": pandas.Series(dtype=str),
                "circuit_hash": pandas.Series(dtype=str),
                "total_shots": pandas.Series(dtype=float),
                "hard_gap_discarded_shots": pandas.Series(dtype=float),
                "hard_gap_surviving_shots": pandas.Series(dtype=float),
                "hard_gap_logical_errors": pandas.Series(dtype=float),
                "gap_threshold": pandas.Series(dtype=float),
                "logical_error_rate": pandas.Series(dtype=float),
                "logical_error_rate_wald_ci": pandas.Series(dtype=float),
            },
            index=pandas.Index([], dtype=int, name="k"),
        ),
        *filenames,
    ).sort_values(["scenario", "k"])


def plot_conditional_error_rates(
    results: pandas.DataFrame,
    strata: Optional[range] = None,
    label: Optional[str] = None,
    figsize: tuple[float, float] = (14, 7),
):
    scenarios = results["scenario"].unique()
    scenarios_count = len(scenarios)
    fig, axes = plt.subplots(nrows=scenarios_count, ncols=1, figsize=figsize)
    if scenarios_count == 1:
        axes = [axes]

    for index, scenario in enumerate(scenarios):
        cer_ax = axes[index]
        cer_data = results[results["scenario"] == scenario]

        ks = strata or range(int(cer_data.index.min()), int(cer_data.index.max()) + 1)
        missing = [k for k in ks if k not in cer_data.index]

        color = f"C{index}"
        cer_ax.errorbar(
            cer_data.index,
            cer_data["logical_error_rate"],
            yerr=cer_data["logical_error_rate_wald_ci"],
            color=color,
            zorder=4,
            fmt="o-",
            capsize=3,
        )

        cer_ax.set_xticks(list(ks))
        cer_ax.set_xlim(ks.start - 0.5, ks.stop - 0.5)
        cer_ax.set_xlabel("Number of faults [k]")

        top = cer_ax.get_ylim()[1]
        ticks = cer_ax.yaxis.get_major_locator().tick_values(0.0, top)
        cer_ax.set_yticks(ticks[(ticks >= 0.0) & (ticks <= top)])
        cer_ax.set_ylim(-0.05, top)

        cer_ax.set_ylabel("Logical error rate")
        cer_ax.tick_params(axis="y")

        identifier = (f"{label} {index} - " if label is not None else "") + scenario
        cer_ax.set_title(identifier)
        cer_ax.grid(axis="y", alpha=0.3)

        transform = tsf.blended_transform_factory(cer_ax.transData, cer_ax.transAxes)
        for k in missing:
            cer_ax.add_patch(
                Rectangle(
                    (k - 0.333, 0.02),
                    0.666,
                    0.96,
                    transform=transform,
                    facecolor="lightgray",
                    hatch="///",
                    hatchcolor="red",
                    edgecolor="red",
                    linewidth=1,
                    zorder=1,
                )
            )
            cer_ax.text(
                k,
                0.5,
                "No data",
                transform=transform,
                ha="center",
                va="center",
                rotation=90,
                fontsize=9,
                color="red",
                zorder=2,
                bbox=dict(facecolor="lightgray", edgecolor="none", pad=2),
            )

        counts = cer_data["hard_gap_logical_errors"]
        cnt_ax = cer_ax.twinx()
        cnt_ax.bar(
            cer_data.index,
            counts.where(counts > 0),
            color=color,
            alpha=0.1,
            width=0.666,
        )
        cnt_ax.axhline(1e2, color="red", linestyle="--", alpha=0.4)
        cnt_ax.set_yscale("log")
        cnt_ax.set_ylabel("Logical errors count")
        cnt_ax.set_ylim(bottom=0.8, top=max(1.2 * counts.max(), 1e3))

    fig.suptitle("Conditional Error Rates")
    fig.tight_layout()
    plt.show(fig)


def load_complementary_gaps(*filenames: Path) -> pandas.DataFrame:
    return _load_dataframe(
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


def _compute_slope_estimate(
    results_ler: pandas.DataFrame,
    results_cer: pandas.DataFrame,
    min_errors: int = 50,
    max_per: float = 1e-3,
) -> dict[str, tuple[float, float]]:
    """Slope of log(LER) vs log(PER) over points with PER <= max_per and enough logical errors found."""
    slopes: dict[str, tuple[float, float]] = {}
    errors = results_cer.groupby("scenario")["hard_gap_logical_errors"].sum()

    for scenario, ler in results_ler.groupby("scenario", sort=False):
        points = ler["physical_error_rate"] <= max_per
        count = np.count_nonzero(points)

        if errors.get(scenario, 0) >= min_errors and count >= 2:
            x = np.log10(ler.loc[points, "physical_error_rate"])
            y = np.log10(ler.loc[points, "logical_error_rate"])
            if count >= 3:
                coefficients, covariance = np.polyfit(x, y, 1, cov=True)
                error = float(np.sqrt(covariance[0, 0]))
            else:
                coefficients, error = np.polyfit(x, y, 1), float("nan")
            slopes[str(scenario)] = float(coefficients[0]), error

    return slopes


def plot_overhead_curves(
    ler_curves: dict[str, pandas.DataFrame],
    label: Optional[str] = None,
):
    fig, overheads = plt.subplots(nrows=1, ncols=1, figsize=(14, 5.5))

    scenario_indices = {
        scenario: index for index, scenario in enumerate(ler_curves.keys())
    }

    for scenario, ler in ler_curves.items():
        index = scenario_indices[scenario]
        color = f"C{index}"
        identifier = (f"{label} {index} - " if label is not None else "") + scenario

        attempts = 1.0 / ler["surviving_shots_rate"]
        overheads.plot(
            attempts,
            ler["logical_error_rate"],
            label=identifier,
            color=color,
            zorder=3,
            marker="o",
        )
        overheads.errorbar(
            attempts,
            ler["logical_error_rate"],
            yerr=ler["logical_error_rate_wald_ci"],
            color=color,
            fmt="none",
            capsize=2,
            zorder=2,
        )
        for x, y, per in zip(
            attempts, ler["logical_error_rate"], ler["physical_error_rate"]
        ):
            overheads.annotate(
                rf"$10^{{{np.log10(per):.1f}}}$",
                xy=(x, y),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=7,
                color=color,
            )

    overheads.loglog()
    overheads.set_xlim(1, 1e2)
    overheads.set_ylim(1e-19, 1.5)

    overheads.grid(which="major", color="#000000", alpha=0.3)
    overheads.grid(which="minor", color="#DDDDDD", alpha=0.5)
    overheads.set_xlabel("Expected attempts per kept shots")
    overheads.set_ylabel("Logical error rate per kept shots")
    overheads.legend(loc="lower right")
    overheads.set_title("Overhead of cultivation")

    fig.set_dpi(120)
    fig.tight_layout()
    plt.show(fig)


# Thanks, Claude.AI (December 2026)
def plot_complementary_gap_distributions(
    results_gap: pandas.DataFrame,
    title: str = "Complementary gap of undetected logical errors",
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
            ax.bar(
                positions,
                histogram[gap],
                bottom=bottom,
                color=colormap(norm(gap)),
                edgecolor="black",
                linewidth=0.3,
            )
            bottom += histogram[gap].to_numpy()

        ax.set_xticks(positions, [str(k) for k in histogram.index])
        ax.set_xlabel("Number of faults k", fontsize=fontsize)
        ax.set_title(scenario, fontsize=fontsize)

    axes[0, 0].set_ylabel("Undetected logical errors", fontsize=fontsize)
    colorbar = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=colormap), ax=axes[0, :].tolist()
    )
    colorbar.set_label("Complementary gap (dB)", fontsize=fontsize)
    fig.suptitle(title)
    plt.show()


# Thanks, Claude.AI (December 2026)
def plot_complementary_gap_histogram(
    results_gap: pandas.DataFrame,
    title: str = "Complementary gap of undetected logical errors (all k)",
    figsize: tuple[float, float] = (14, 5),
    fontsize: int = 12,
):
    finite = results_gap[np.isfinite(results_gap["complementary_gap"])]
    groups = list(finite.groupby("scenario", sort=False))
    fig, axes = plt.subplots(1, len(groups), figsize=figsize, squeeze=False)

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
            color="indianred",
            edgecolor="black",
        )

        ax.set_xticks(histogram.index, [f"{g:.0f}" for g in histogram.index])
        ax.set_xlabel("Complementary gap (dB)", fontsize=fontsize)
        ax.set_title(scenario, fontsize=fontsize)

    axes[0, 0].set_ylabel("Undetected logical errors", fontsize=fontsize)
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()

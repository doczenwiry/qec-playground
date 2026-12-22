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

from matplotlib.patches import Rectangle
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import matplotlib.transforms as tsf
import pandas

from library.utils.plotting.common import load_dataframe


def load_conditional_error_rates(*filenames: Path) -> pandas.DataFrame:
    return load_dataframe(
        pandas.DataFrame(
            {
                "scenario": pandas.Series(dtype=str),
                "circuit_hash": pandas.Series(dtype=str),
                "noise_sites": pandas.Series(dtype=int),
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
        cer_ax.set_ylim(-0.05 * top, top)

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

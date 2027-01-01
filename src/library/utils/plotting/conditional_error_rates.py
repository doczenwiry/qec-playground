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
import numpy as np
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
    title: Optional[str] = None,
    max_errors: Optional[int] = None,
    figsize: tuple[float, float] = (14, 7),
):
    scenarios = results["scenario"].unique()
    fig, cer_ax = plt.subplots(nrows=1, ncols=1, figsize=figsize)
    cnt_ax = cer_ax.twinx()
    ks = strata or range(int(results.index.min()), int(results.index.max()) + 1)
    width = 0.8 / len(scenarios)

    for index, scenario in enumerate(scenarios):
        cer_data = results[results["scenario"] == scenario]
        offset = (index - (len(scenarios) - 1) / 2) * width
        color = f"C{index}"
        identifier = (f"{label} {index} - " if label is not None else "") + scenario

        cer_ax.errorbar(
            x=cer_data.index + offset,
            y=cer_data["logical_error_rate"],
            yerr=cer_data["logical_error_rate_wald_ci"],
            color=color,
            zorder=4,
            label=identifier,
            fmt="o-",
            markersize=4,
            capsize=2,
        )

        counts = cer_data["hard_gap_logical_errors"]
        cnt_ax.bar(
            x=cer_data.index + offset,
            height=counts.where(counts > 0),
            color=color,
            alpha=0.2,
            width=width,
        )

    transform = tsf.blended_transform_factory(cer_ax.transData, cer_ax.transAxes)
    for k in ks:
        if k in results.index:
            continue

        cer_ax.add_patch(
            Rectangle(
                (k - 0.4, 0.02),
                0.8,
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
            "Missing data",
            transform=transform,
            ha="center",
            va="center",
            rotation=90,
            fontsize=9,
            color="red",
            zorder=2,
            bbox=dict(facecolor="lightgray", edgecolor="none", pad=2),
        )

    cer_ax.set_xticks(list(ks))
    cer_ax.set_xlim(ks.start - 0.5, ks.stop - 0.5)
    cer_ax.set_xlabel("Number of faults [k]")

    cer_ax.set_ylabel("Logical error rate")
    cer_ax.set_ylim(-0.05, 1.05)
    cer_ax.set_yticks(np.linspace(0.0, 1.0, 6))
    cer_ax.grid(axis="y", alpha=0.3)

    cnt_ax.set_ylabel("Logical errors count")
    cnt_ax.set_yscale("log")
    cnt_ax.set_ylim(0.8, 1.25e3)
    cnt_ax.set_yticks([1e0, 1e1, 1e2, 1e3])
    if max_errors is not None:
        cnt_ax.axhline(
            max_errors, color="red", linestyle="--", linewidth=2.0, alpha=0.5
        )

    cer_ax.set_zorder(cnt_ax.get_zorder() + 1)
    cer_ax.patch.set_visible(False)

    cer_ax.legend(loc="upper left")
    cer_ax.set_title(title or "Conditional Error Rates")

    fig.tight_layout()
    plt.show(fig)

    fig.suptitle("Conditional Error Rates")
    fig.tight_layout()
    plt.show(fig)

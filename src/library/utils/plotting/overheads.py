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

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas


def plot_overhead_curves(
    ler_curves: pandas.DataFrame,
    label: Optional[str] = None,
    annotate: Optional[str] = "physical_error_rate",
    xlim: Optional[tuple[float, float]] = (1, 1e2),
    ylim: Optional[tuple[float, float]] = (1e-19, 1.5),
):
    fig, overheads = plt.subplots(nrows=1, ncols=1, figsize=(14, 5.5))

    for index, (scenario, ler) in enumerate(ler_curves.groupby("scenario", sort=False)):
        color = f"C{index}"
        identifier = (f"{label} {index} - " if label is not None else "") + str(
            scenario
        )

        ler = ler.sort_values("surviving_shots_rate", ascending=False)
        marker = ["o", "v", "*", "s", "D", "^"][index % 6]

        attempts = 1.0 / ler["surviving_shots_rate"]

        rates = ler["logical_error_rate"]
        ci = ler["logical_error_rate_wald_ci"]
        overheads.plot(
            attempts,
            rates,
            label=identifier,
            color=color,
            marker=marker,
            zorder=3,
        )
        overheads.fill_between(
            attempts,
            np.maximum(rates - ci, rates * 1e-3),
            rates + ci,
            color=color,
            alpha=0.2,
            zorder=2,
        )
        overheads.errorbar(
            attempts,
            ler["logical_error_rate"],
            yerr=[
                np.minimum(
                    ler["logical_error_rate_wald_ci"], 0.999 * ler["logical_error_rate"]
                ),
                ler["logical_error_rate_wald_ci"],
            ],
            color=color,
            fmt="none",
            capsize=2,
            zorder=2,
        )

        if annotate is not None:
            for x, y, value in zip(attempts, ler["logical_error_rate"], ler[annotate]):
                if annotate == "physical_error_rate":
                    text = rf"$10^{{{np.log10(value):.1f}}}$"
                else:
                    text = f"{value:.0f}" if value % 5 == 0 else ""
                overheads.annotate(
                    text,
                    xy=(x, y),
                    xytext=(4, 4),
                    textcoords="offset points",
                    fontsize=7,
                    color=color,
                )

    overheads.grid(which="major", color="#000000", alpha=0.6)
    overheads.grid(which="minor", color="#CCCCCC", alpha=0.6)

    overheads.loglog()
    if xlim is not None:
        overheads.set_xlim(*xlim)
    if ylim is not None:
        overheads.set_ylim(*ylim)

    overheads.grid(which="major", color="#000000", alpha=0.3)
    overheads.grid(which="minor", color="#DDDDDD", alpha=0.5)
    overheads.set_xlabel("Expected attempts")
    overheads.set_ylabel("Logical error rate")
    overheads.legend(loc="lower right")
    overheads.set_title("Overhead [per kept shots]")

    fig.set_dpi(120)
    fig.tight_layout()
    plt.show(fig)

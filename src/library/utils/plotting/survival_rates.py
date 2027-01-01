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
from collections.abc import Sequence
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas


def _format_rate(per: float) -> str:
    """Physical error rate in LaTeX, e.g. 10^{-3} or 3.2 x 10^{-4}."""
    exponent = int(np.floor(np.log10(per)))
    mantissa = per / 10.0**exponent
    if np.isclose(mantissa, 1.0):
        return rf"$p = 10^{{{exponent}}}$"
    return rf"$p = {mantissa:.1f} \times 10^{{{exponent}}}$"


def plot_survival_rates(
    results_ler: pandas.DataFrame,
    noise_levels: Sequence[float] = (1e-4, 1e-3),
    title: Optional[str] = None,
    figsize: tuple[float, float] = (14, 5.5),
    cmap: str = "viridis",
):
    """Survival rate of each scenario as bars, one bar per selected physical error rate.

    The rates are the `surviving_shots_rate` computed by `compute_ler_curves`; a noise
    level matches a row when their physical error rates agree up to floating-point noise.
    """
    scenarios = list(results_ler["scenario"].unique())
    levels = list(noise_levels)
    colormap = plt.get_cmap(cmap)

    fig, ax = plt.subplots(nrows=1, ncols=1, figsize=figsize)

    positions = np.arange(len(scenarios))
    width = 0.8 / len(levels)

    for index, per in enumerate(levels):
        rates = []
        for scenario in scenarios:
            rows = results_ler[
                (results_ler["scenario"] == scenario)
                & np.isclose(results_ler["physical_error_rate"], per, rtol=1e-6)
            ]
            rates.append(
                float(rows["surviving_shots_rate"].iloc[0]) if len(rows) else np.nan
            )

        offset = (index - (len(levels) - 1) / 2) * width
        bars = ax.bar(
            positions + offset,
            rates,
            width=width,
            color=colormap(index / max(len(levels) - 1, 1)),
            edgecolor="black",
            linewidth=0.6,
            label=_format_rate(per),
            zorder=3,
        )
        ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=2)

    ax.set_xticks(positions, scenarios, rotation=30, ha="right")
    ax.set_xlim(-0.5, len(scenarios) - 0.5)
    ax.set_ylim(0.0, 1.1)
    ax.set_yticks(np.linspace(0.0, 1.0, 6))
    ax.set_ylabel("Survival rate")
    ax.grid(axis="y", alpha=0.3, zorder=0)
    ax.legend(title="Physical error rate", loc="upper right")
    ax.set_title(title or "Survival rates")

    fig.set_dpi(120)
    fig.tight_layout()
    plt.show(fig)

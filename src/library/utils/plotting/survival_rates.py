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


def _format_rate(per: float) -> str:
    """Physical error rate in LaTeX, e.g. 10^{-3} or 3.2 x 10^{-4}."""
    exponent = int(np.floor(np.log10(per)))
    mantissa = per / 10.0**exponent
    if np.isclose(mantissa, 1.0):
        return rf"$p = 10^{{{exponent}}}$"
    return rf"$p = {mantissa:.1f} \times 10^{{{exponent}}}$"


def plot_survival_rates(
    results_ler: pandas.DataFrame,
    noise_level: float = 1e-3,
    title: Optional[str] = None,
    figsize: tuple[float, float] = (14, 5.5),
):
    """Survival rate of each scenario at one physical error rate, one bar per scenario.

    The rates are the `surviving_shots_rate` computed by `compute_ler_curves`; the noise
    level matches a row when their physical error rates agree up to floating-point noise.
    Each scenario takes the color of its curve in `plot_logical_error_rates` (C0, C1, ...
    in order of appearance), so the two plots read together.
    """
    scenarios = list(results_ler["scenario"].unique())

    rates = []
    for scenario in scenarios:
        rows = results_ler[
            (results_ler["scenario"] == scenario)
            & np.isclose(results_ler["physical_error_rate"], noise_level, rtol=1e-6)
        ]
        rates.append(
            float(rows["surviving_shots_rate"].iloc[0]) if len(rows) else np.nan
        )

    fig, ax = plt.subplots(nrows=1, ncols=1, figsize=figsize)

    positions = np.arange(len(scenarios))
    bars = ax.bar(
        positions,
        rates,
        width=0.6,
        color=[f"C{index}" for index in range(len(scenarios))],
        edgecolor="black",
        linewidth=0.6,
        zorder=3,
    )
    ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)

    ax.set_xticks(positions, scenarios, rotation=30, ha="right")
    ax.set_xlim(-0.5, len(scenarios) - 0.5)
    ax.set_ylim(0.0, 1.1)
    ax.set_yticks(np.linspace(0.0, 1.0, 6))
    ax.set_ylabel("Survival rate")
    ax.grid(axis="y", alpha=0.3, zorder=0)
    ax.set_title(f"{title or 'Survival rates'} [{_format_rate(noise_level)}]")

    fig.set_dpi(120)
    fig.tight_layout()
    plt.show(fig)

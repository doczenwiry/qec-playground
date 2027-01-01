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
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas

from library.utils.plotting.common import load_dataframe


def load_logical_error_rates(*filenames: Path) -> pandas.DataFrame:
    return load_dataframe(
        pandas.DataFrame(
            {
                "scenario": pandas.Series(dtype=str),
                "circuit_hash": pandas.Series(dtype=str),
                "physical_error_rate": pandas.Series(dtype=float),
                "logical_error_count": pandas.Series(dtype=float),
                "logical_error_rate": pandas.Series(dtype=float),
                "logical_error_rate_wald_ci": pandas.Series(dtype=float),
                "discarded_shots_rate": pandas.Series(dtype=float),
                "surviving_shots_rate": pandas.Series(dtype=float),
            }
        ),
        *filenames,
    ).sort_values(["scenario", "physical_error_rate"])


MARKERS = ("s", "o", "^", "D", "v", "P", "X", "*")


def plot_logical_error_rates(
    results_ler: pandas.DataFrame,
    title: Optional[str] = None,
    label: Optional[str] = None,
    noise_levels: Optional[np.ndarray] = None,
    estimate_distance: bool = True,
    protocols: Optional[Sequence[str]] = None,
):
    # Longest matching prefix wins, so "tqec-color" cannot capture "tqec-color3-...".
    def marker(scenario: str) -> str:
        if protocols is None:
            return "o"
        matches = [i for i, p in enumerate(protocols or []) if scenario.startswith(p)]
        if not matches:
            return "o"
        best = max(matches, key=lambda i: len(protocols[i]))
        return MARKERS[best % len(MARKERS)]

    if noise_levels is None:
        noise_levels = np.logspace(-7, -2, num=11)

    fig, ler_ax = plt.subplots(nrows=1, ncols=1, figsize=(14, 5.5))

    scenarios = results_ler["scenario"].unique()

    slopes = (
        _compute_slope_estimate(results_ler)
        if estimate_distance and "logical_error_count" in results_ler
        else {}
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
            marker=marker(scenario),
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


def _compute_slope_estimate(
    results_ler: pandas.DataFrame,
    min_errors: int = 50,
    max_per: float = 1e-3,
) -> dict[str, tuple[float, float]]:
    """Slope of log(LER) vs log(PER) over points with PER <= max_per and enough logical errors found."""
    slopes: dict[str, tuple[float, float]] = {}

    for scenario, ler in results_ler.groupby("scenario", sort=False):
        points = (ler["physical_error_rate"] <= max_per) & (
            ler["logical_error_count"] >= min_errors
        )
        count = np.count_nonzero(points)

        if count >= 2:
            x = np.log10(ler.loc[points, "physical_error_rate"])
            y = np.log10(ler.loc[points, "logical_error_rate"])
            if count >= 3:
                coefficients, covariance = np.polyfit(x, y, 1, cov=True)
                error = float(np.sqrt(covariance[0, 0]))
            else:
                coefficients, error = np.polyfit(x, y, 1), float("nan")
            slopes[str(scenario)] = float(coefficients[0]), error

    return slopes

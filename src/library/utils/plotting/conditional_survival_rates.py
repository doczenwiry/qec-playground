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

from library.utils.plotting.logical_error_rates import MARKERS


def _marker_of(scenario: str, protocols: Optional[Sequence[str]]) -> str:
    """Marker of the longest protocol prefix of the scenario; "o" when none matches."""
    matches = [p for p in (protocols or []) if scenario.startswith(p)]
    if not matches:
        return "o"
    best = max(matches, key=len)
    return MARKERS[list(protocols or []).index(best) % len(MARKERS)]


def plot_conditional_survival_rates(
    results_cer: pandas.DataFrame,
    strata: Optional[range] = None,
    protocols: Optional[Sequence[str]] = None,
    title: Optional[str] = None,
    figsize: tuple[float, float] = (14, 5.5),
):
    """Fraction of shots surviving postselection at each stratum k, one curve per scenario."""
    fig, ax = plt.subplots(nrows=1, ncols=1, figsize=figsize)

    for index, scenario in enumerate(results_cer["scenario"].unique()):
        data = results_cer[results_cer["scenario"] == scenario].sort_index()
        total = data["total_shots"].where(data["total_shots"] > 0)
        rate = data["hard_gap_surviving_shots"] / total
        ci = 1.96 * np.sqrt(rate * (1.0 - rate) / total)
        color = f"C{index}"

        # A rate of 0 cannot be drawn on a log scale: leave a gap instead.
        shown = rate.where(rate > 0)
        ax.plot(
            data.index,
            shown,
            label=scenario,
            color=color,
            marker=_marker_of(scenario, protocols),
            zorder=3,
        )
        ax.fill_between(
            data.index,
            np.maximum(shown - ci, shown * 1e-3),
            shown + ci,
            color=color,
            alpha=0.2,
            zorder=2,
        )

    ks = strata or range(int(results_cer.index.min()), int(results_cer.index.max()) + 1)
    ax.set_xticks(list(ks))
    ax.set_xlim(ks.start - 0.5, ks.stop - 0.5)
    ax.set_xlabel("Number of faults [k]")

    ax.set_yscale("log")
    ax.set_ylim(top=1.5)
    ax.set_ylabel("Survival rate")
    ax.grid(which="major", color="#000000", alpha=0.3)
    ax.grid(which="minor", color="#DDDDDD", alpha=0.5)
    ax.legend(loc="lower left")
    ax.set_title(title or "Conditional Survival Rates")

    fig.set_dpi(120)
    fig.tight_layout()
    plt.show(fig)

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

from typing import Union, cast, Optional

import clifft
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.container import BarContainer
from library.circuitry import Circuitry

__all__ = ["sample"]


SEED = 42


# Thanks, Claude.AI (September 2026)
def sample(
    scenarios: Union[Circuitry, dict[str, Circuitry]],
    physical_error_rate: float = 0.0,
    postselection: bool = False,
    title: str = "Sampling results",
    label: str = "Scenario",
    shots=1e6,
    figsize: tuple[float, float] = (11, 5),
    fontsize: int = 12,
    proxy_replacements: Optional[dict[str, str]] = None,
):
    if isinstance(scenarios, Circuitry):
        scenarios = {"circuit": scenarios}

    if proxy_replacements is None:
        proxy_replacements = {}

    records: list[dict] = []

    for scenario, circuit in scenarios.items():
        program = circuit.as_clifft(
            proxy_replacements=proxy_replacements, per=physical_error_rate
        )
        if postselection:
            results = clifft.sample_survivors(
                program, keep_records=True, shots=int(shots), seed=SEED
            )
        else:
            results = clifft.sample(program, shots=int(shots), seed=SEED)
        outcomes = results.observables[:, 0]

        kept = len(outcomes)
        ones = int(outcomes.sum())
        counts = {0: kept - ones, 1: ones}

        for outcome, count in counts.items():
            records.append(
                {
                    label: scenario,
                    "Measured": outcome,
                    "Count": count,
                    "Fraction": count / max(kept, 1),
                }
            )

    dataframe = pd.DataFrame(records)

    plt.figure(figsize=figsize)
    ax = sns.barplot(
        data=dataframe,
        x=label,
        y="Fraction",
        hue="Measured",
        hue_order=[0, 1],
        palette={1: "seagreen", 0: "indianred"},
        edgecolor="black",
    )
    ax.tick_params(axis="x", labelsize=fontsize)
    sns.move_legend(ax, "upper left", bbox_to_anchor=(1, 1))

    for container in ax.containers:
        ax.bar_label(
            cast(BarContainer, container),
            fmt=lambda x: f"{100.0 * x:.2f}%",
            fontsize=fontsize,
        )

    ax.set_ylim(0, 1.075)
    plt.suptitle(title)
    plt.show()

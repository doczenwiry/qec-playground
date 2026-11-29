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

import logging
from collections import Counter
from typing import Union, cast, Mapping, Optional

import clifft
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.container import BarContainer
from library.core.circuitry import Circuitry

__all__ = ["plot_observable_outcomes", "plot_expectation_values", "sample_outcomes"]


SEED = 42


def sample_outcomes(
    scenarios: Union[Circuitry, dict[str, Circuitry]],
    physical_error_rate: float = 0.0,
    shots=1e6,
    chunk: float = 1e6,
    replace_proxies: bool = False,
    seed: int = SEED,
) -> pd.DataFrame:
    if isinstance(scenarios, Circuitry):
        scenarios = {"circuit": scenarios}

    records: list[dict] = []
    for scenario, circuit in scenarios.items():
        program = circuit.as_clifft(
            per=physical_error_rate, replace_proxies=replace_proxies
        )

        expectation_probes: Optional[Counter[tuple[float, float, float]]] = (
            Counter() if program.num_exp_vals == 3 else None
        )

        if expectation_probes is None:
            logging.warning(
                f"Not enough exp_vals present in {scenario}. Missing EXP_VALs ?"
            )

        surviving_shots = 0
        observed_1s = 0
        for index, start in enumerate(range(0, int(shots), int(chunk))):
            results = clifft.sample_survivors(
                program,
                keep_records=True,
                bit_packed=True,
                shots=int(min(chunk, shots - start)),
                seed=seed + index,
            )

            assert results.passed_shots is not None
            assert results.observable_ones is not None
            surviving_shots += int(results.passed_shots)
            observed_1s += int(results.observable_ones[0])

            if expectation_probes is None:
                continue

            exp_values, chunk_counts = np.unique(
                np.round(results.exp_vals[:, :3], 6) + 0.0, axis=0, return_counts=True
            )
            expectation_probes.update(
                {
                    (float(x), float(y), float(z)): int(cnt)
                    for (x, y, z), cnt in zip(exp_values, chunk_counts)
                }
            )

            del results, exp_values

        if expectation_probes is None:
            expectation_probes = Counter({(np.nan, np.nan, np.nan): 0})

        for (x, y, z), count in expectation_probes.items():
            observed_0s = surviving_shots - observed_1s
            records.append(
                {
                    "scenario": scenario,
                    "<X>": x,
                    "<Y>": y,
                    "<Z>": z,
                    "count": int(count),
                    "m=0": observed_0s,
                    "m=1": observed_1s,
                    "surviving_shots": surviving_shots,
                }
            )

    return pd.DataFrame(records)


def plot_observable_outcomes(
    outcomes: pd.DataFrame,
    title: str = "Sampled outcomes",
    label: str = "Scenario",
    figsize: tuple[float, float] = (14, 5),
    fontsize: int = 12,
):
    processed = outcomes.melt(
        id_vars=["scenario", "surviving_shots"],
        value_vars=["m=0", "m=1"],
        var_name="Measured",
        value_name="Count",
    )
    processed["Fraction"] = processed["Count"] / processed["surviving_shots"].clip(
        lower=1
    )

    plt.figure(figsize=figsize)
    ax = sns.barplot(
        data=processed,
        x="scenario",
        y="Fraction",
        hue="Measured",
        hue_order=["m=0", "m=1"],
        palette={"m=1": "seagreen", "m=0": "indianred"},
        edgecolor="black",
    )
    ax.set_xlabel(label)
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


def format_fraction(fraction: float) -> str:
    percentage = 100 * fraction
    text = f"{percentage:.2f}\\%"
    if 0.0 < percentage < 0.01:
        text = "> 0.00\\%"
    return rf"$\mathtt{{{text}}}$"


def plot_expectation_values(
    expectations: pd.DataFrame,
    expected: Mapping[str, float],
    title: str = "Sampled expectations",
    label: str = "Scenario",
    figsize: tuple[float, float] = (14, 5),
    fontsize: int = 12,
):
    missing = expectations[["<X>", "<Y>", "<Z>"]].isna().any(axis=1)
    if missing.any():
        empty = ", ".join(
            map(str, dict.fromkeys(expectations.loc[missing, "scenario"]))
        )
        raise ValueError(
            f"No expectation values found scenario: {empty}. "
            "Postselection discarded every shot, so there are no expectation values to plot; "
            "increase shots or check the postselected detectors."
        )

    ideal = np.array([expected[pauli] for pauli in "XYZ"])
    scenarios = list(dict.fromkeys(expectations["scenario"]))
    fig, axes = plt.subplots(
        1, len(scenarios), figsize=figsize, squeeze=False, sharex=True
    )

    for ax, scenario in zip(axes[0, :], scenarios):
        selected: pd.DataFrame = expectations.loc[expectations["scenario"] == scenario]
        rows = selected.sort_values(by="count", ascending=False)

        values = rows[["<X>", "<Y>", "<Z>"]].to_numpy()
        counts = rows["count"].to_numpy()
        fractions = counts / rows["surviving_shots"].to_numpy()

        labels = [rf"$\mathtt{{{x:+.3f},\ {y:+.3f},\ {z:+.3f}}}$" for x, y, z in values]
        colors = [
            "seagreen" if np.allclose(v, ideal, atol=1e-6) else "indianred"
            for v in values
        ]

        bars = ax.bar(labels, fractions, color=colors, edgecolor="black")
        ax.bar_label(
            bars,
            labels=[format_fraction(f) for f in fractions],
            padding=3,
            fontsize=fontsize - 2,
        )

        ax.set_xlabel(
            r"Expectations of $\mathbf{\langle\overline{X}\rangle, \langle\overline{Y}\rangle, \langle\overline{Z}\rangle}$",
            fontsize=fontsize,
        )
        ax.set_ylim(0.0, 1.075)
        ax.set_ylabel("Fraction")
        ax.set_title(scenario, fontsize=fontsize)
        ax.tick_params(axis="x", labelsize=fontsize - 2)

    fig.suptitle(title)
    fig.tight_layout()
    plt.show()

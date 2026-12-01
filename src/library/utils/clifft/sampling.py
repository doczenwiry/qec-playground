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
from typing import cast, Mapping, Optional, Sequence, Callable

import clifft
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import stim
from matplotlib.container import BarContainer
from matplotlib.colors import to_rgba

from library.core.common import Pauli
from library.core.decoders.abstract_decoder import AbstractDecoder
from library.core.postselectors.abstract_postselector import AbstractPostselector
from library.core.processing import StimConversion

__all__ = [
    "plot_observable_outcomes",
    "plot_decoder_predictions",
    "plot_expectation_values",
    "plot_decoder_accuracy",
    "sample_outcomes",
]


SEED = 42


def sample_outcomes(
    scenarios: dict[str, stim.Circuit],
    postselector_factory: Callable[[stim.Circuit], AbstractPostselector],
    decoder_factory: Callable[[stim.Circuit, Pauli], Optional[AbstractDecoder]],
    physical_error_rate: float = 0.0,
    shots=1e6,
    chunk: float = 1e6,
    replace_proxies: bool = False,
    seed: int = SEED,
    exclude: Optional[list[str]] = None,
) -> pd.DataFrame:
    if exclude is None:
        exclude = []

    records: list[dict] = []
    for scenario, circuit in scenarios.items():
        if scenario in exclude:
            continue

        decoders: dict[Pauli, AbstractDecoder] = {}
        if decoder_factory is not None:
            for observable in (Pauli.X, Pauli.Z):
                built = decoder_factory(circuit, observable)
                if built is not None:
                    decoders[observable] = built
        postselector = postselector_factory(circuit)

        program = StimConversion.to_clifft(
            circuit, per=physical_error_rate, replace_proxies=replace_proxies
        )

        expectation_probes = program.num_exp_vals == 3
        if not expectation_probes:
            logging.warning(
                f"Not enough exp_vals present in {scenario}. Missing EXP_VALs ?"
            )

        counters: Counter[tuple[float, float, float, int, int]] = Counter()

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

            n = int(results.passed_shots)
            flips: dict[Pauli, np.ndarray] = {
                basis: np.zeros(n, dtype=np.uint8) for basis in (Pauli.X, Pauli.Z)
            }
            accepted = np.ones(n, dtype=bool)
            if decoders or postselector is not None:
                detection_events = np.unpackbits(
                    results.detectors,
                    axis=1,
                    count=program.num_detectors,
                    bitorder="little",
                )
                for observable, decoder in decoders.items():
                    flips[observable], _ = decoder.decode(detection_events)
                if postselector is not None:
                    accepted = postselector.postselect(detection_events)

            if expectation_probes:
                expectation_values = np.round(results.exp_vals[:, :3], 6) + 0.0
            else:
                expectation_values = np.full((len(flips[Pauli.X]), 3), np.nan)

            keys = np.column_stack(
                [expectation_values, flips[Pauli.Z], flips[Pauli.X]]
            )[accepted]
            unique_values, counts = np.unique(keys, axis=0, return_counts=True)

            for (x, y, z, xp, zp), cnt in zip(unique_values, counts):
                quintuplet: tuple[float, float, float, int, int] = (
                    np.nan if np.isnan(x) else float(x),
                    np.nan if np.isnan(y) else float(y),
                    np.nan if np.isnan(z) else float(z),
                    int(xp),
                    int(zp),
                )
                counters[quintuplet] += int(cnt)

            observables = np.unpackbits(results.observables, axis=1, bitorder="little")[
                :, 0
            ]
            surviving_shots += int(accepted.sum())
            observed_1s += int(observables[accepted].sum())

            del results, unique_values

        if not counters:
            counters[(np.nan, np.nan, np.nan, 0, 0)] = 0

        for (x, y, z, x_correction, z_correction), count in counters.items():
            observed_0s = surviving_shots - observed_1s
            records.append(
                {
                    "scenario": scenario,
                    "expectation_x": x,
                    "expectation_y": y,
                    "expectation_z": z,
                    "x-correction": x_correction,
                    "z-correction": z_correction,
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


# Thanks, Claude.AI (November 2026)
def plot_expectation_values(
    outcomes: pd.DataFrame,
    expected: Mapping[str, float],
    title: str = "Sampled expectations",
    label: str = "Scenario",
    figsize: tuple[float, float] = (14, 5),
    fontsize: int = 12,
):
    missing = (
        outcomes[["expectation_x", "expectation_y", "expectation_z"]].isna().any(axis=1)
    )
    if missing.any():
        empty = ", ".join(map(str, dict.fromkeys(outcomes.loc[missing, "scenario"])))
        raise ValueError(f"No expectation values found scenario: {empty}. ")

    ideal = np.array([expected[pauli] for pauli in "XYZ"])
    groups = list(outcomes.groupby("scenario", sort=False))
    fig, axes = plt.subplots(
        1, len(groups), figsize=figsize, squeeze=False, sharex=True
    )

    for ax, (scenario, selected) in zip(axes[0, :], groups):
        rows = (
            selected.groupby(
                ["expectation_x", "expectation_y", "expectation_z"],
                as_index=False,
                dropna=False,
            )
            .agg(count=("count", "sum"), surviving_shots=("surviving_shots", "first"))
            .sort_values(by="count", ascending=False)
        )

        values = rows[["expectation_x", "expectation_y", "expectation_z"]].to_numpy()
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


# Thanks, Claude.AI (November 2026)
def plot_decoder_predictions(
    outcomes: pd.DataFrame,
    title: str = "Decoder predictions",
    figsize: tuple[float, float] = (14, 5),
    fontsize: int = 12,
):
    names = {(0, 0): "I", (1, 0): "X", (1, 1): "Y", (0, 1): "Z"}
    groups = list(outcomes.groupby("scenario", sort=False))
    fig, axes = plt.subplots(1, len(groups), figsize=figsize, squeeze=False)

    for ax, (scenario, selected) in zip(axes[0, :], groups):
        surviving = max(int(selected["surviving_shots"].iloc[0]), 1)
        counts = {name: 0 for name in names.values()}
        for (cx, cz), count in (
            selected.groupby(["x-correction", "z-correction"])["count"].sum().items()
        ):
            counts[names[(int(cx), int(cz))]] += int(count)

        ordered = sorted(counts.items(), key=lambda item: item[1], reverse=True)
        labels = [name for name, _ in ordered]
        fractions = [count / surviving for _, count in ordered]
        colors = ["seagreen" if name == "I" else "indianred" for name in labels]

        bars = ax.bar(labels, fractions, color=colors, edgecolor="black")
        ax.bar_label(
            bars,
            labels=[format_fraction(f) for f in fractions],
            padding=3,
            fontsize=fontsize - 2,
        )

        ax.set_xlabel("Predicted correction", fontsize=fontsize)
        ax.set_ylim(0.0, 1.075)
        ax.set_ylabel("Fraction of surviving shots")
        ax.set_title(scenario, fontsize=fontsize)
        ax.tick_params(axis="x", labelsize=fontsize - 2)

    fig.suptitle(title)
    fig.tight_layout()
    plt.show()


def plot_decoder_accuracy(
    outcomes: pd.DataFrame,
    expected: Mapping[str, float],
    possibilities: Optional[Sequence[tuple[float, float, float]]] = None,
    title: str = "Expectations against decoder predictions",
    figsize: tuple[float, float] = (14, 5),
    fontsize: int = 12,
):
    ideal = np.array([expected[pauli] for pauli in "XYZ"])
    corrections = {"I": (0, 0), "X": (1, 0), "Y": (1, 1), "Z": (0, 1)}
    groups = list(outcomes.groupby("scenario", sort=False))
    fig, axes = plt.subplots(1, len(groups), figsize=figsize, squeeze=False)

    for ax, (scenario, selected) in zip(axes[0, :], groups):
        surviving = max(int(selected["surviving_shots"].iloc[0]), 1)
        table = selected.pivot_table(
            index=["expectation_x", "expectation_y", "expectation_z"],
            columns=["x-correction", "z-correction"],
            values="count",
            aggfunc="sum",
            fill_value=0,
        )
        table = table.reindex(columns=list(corrections.values()), fill_value=0)

        def fixing_column(triplet: tuple[float, float, float]) -> int:
            column = len(corrections)
            for j, (cx, cz) in enumerate(corrections.values()):
                decoded = np.array(triplet) * np.array(
                    [1 - 2 * cz, 1 - 2 * (cx ^ cz), 1 - 2 * cx]
                )
                if np.allclose(decoded, ideal, atol=1e-6):
                    column = j
            return column

        if possibilities is not None:
            requested = [tuple(round(v, 6) + 0.0 for v in t) for t in possibilities]
            others = [t for t in table.index if t not in requested]
            others.sort(key=lambda t: -table.loc[t].sum())
            order = requested + others
            table = table.reindex(
                index=pd.MultiIndex.from_tuples(order, names=table.index.names),
                fill_value=0,
            )
        else:
            order = sorted(
                table.index, key=lambda t: (fixing_column(t), -table.loc[t].sum())
            )
            table = table.loc[order]

        fractions = table.to_numpy() / surviving
        triplets = np.array(list(table.index), dtype=float)

        image = np.ones((*fractions.shape, 4))
        vmin = 1e-5
        for i, triplet in enumerate(triplets):
            for j, (cx, cz) in enumerate(corrections.values()):
                decoded = triplet * np.array(
                    [1 - 2 * cz, 1 - 2 * (cx ^ cz), 1 - 2 * cx]
                )

                scaled = np.clip(
                    np.log10(max(fractions[i, j], vmin) / vmin) / -np.log10(vmin),
                    0.0,
                    1.0,
                )
                weight = 0.15 + 0.85 * scaled if fractions[i, j] > 0 else 0.0
                color = np.array(
                    to_rgba(
                        "seagreen"
                        if np.allclose(decoded, ideal, atol=1e-6)
                        else "indianred"
                    )
                )
                image[i, j] = 1.0 - weight * (1.0 - color)

                ax.text(
                    j,
                    i,
                    format_fraction(fractions[i, j]),
                    ha="center",
                    va="center",
                    fontsize=fontsize - 2,
                )

        ax.imshow(image, aspect="auto")
        ax.set_xticks(np.arange(-0.5, fractions.shape[1]), minor=True)
        ax.set_yticks(np.arange(-0.5, fractions.shape[0]), minor=True)
        ax.grid(which="minor", color="black", linewidth=0.5)
        ax.tick_params(which="minor", length=0)
        ax.set_xticks(
            range(len(corrections)),
            [rf"$\widehat{{\mathbf{{{name}}}}}$" for name in corrections],
        )
        ax.set_yticks(
            range(len(triplets)),
            [f"({x:+.3f}, {y:+.3f}, {z:+.3f})" for x, y, z in triplets],
        )
        ax.set_xlabel("Predicted correction", fontsize=fontsize)
        ax.set_title(scenario, fontsize=fontsize)

    axes[0, 0].set_ylabel(
        r"$\mathbf{\langle\overline{X}\rangle, \langle\overline{Y}\rangle, \langle\overline{Z}\rangle}$",
        fontsize=fontsize,
    )
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()

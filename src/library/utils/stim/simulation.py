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

import hashlib
import itertools
import os
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Optional
import numpy as np
import pandas
import sinter
import stim

from library.core.circuitry import Circuitry

__all__ = ["compute_ler_curves", "compute_ler_curve"]

from library.core.processing import StimConversion


# Based on stim's getting started notebook
# cfr: https://github.com/quantumlib/Stim/blob/main/doc/getting_started.ipynb
def compute_ler_curves(
    scenarios: dict[str, Circuitry],
    label: Optional[str] = None,
    postselection: bool = False,
    shots=1e6,
    minimal_noise=-6,
    points: int = 10,
    num_workers: int = 4,
    max_errors: int = 5000,
    directory: str = "simulations",
    filename: Optional[str] = "temporary",
    exclude: Optional[list[str]] = None,
) -> list[str]:
    if exclude is None:
        exclude = []

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    tasks = [
        sinter.Task(
            circuit=circuitry.as_stim(per=physical_error_rate),
            postselection_mask=np.packbits(
                np.array(circuitry.postselection_mask, dtype=bool), bitorder="little"
            )
            if postselection and isinstance(circuitry, Circuitry)
            else None,
            json_metadata={
                "scenario": scenario,
                "strategy": "stim-mc",
                "per": physical_error_rate,
                "shots": shots,
                "label": f"{label} {index}" if label is not None else "",
                "postselection": postselection,
            },
        )
        for (index, (scenario, circuitry)), physical_error_rate in itertools.product(
            enumerate(scenarios.items()), np.logspace(-1, minimal_noise, num=points)
        )
        if scenario not in exclude
    ]

    collected_stats: list[sinter.TaskStats] = sinter.collect(
        num_workers=num_workers,
        tasks=tasks,
        decoders=["pymatching"],
        max_shots=int(shots),
        max_errors=max_errors,
        print_progress=True,
        save_resume_filepath=directory
        + "/"
        + filename
        + "-"
        + timestamp
        + ".results.csv"
        if filename
        else None,
    )

    filename_prefix = f"{directory}/simulation-results-s-state-{timestamp}"
    groups: dict[str, list[sinter.TaskStats]] = defaultdict(list)
    for stat in collected_stats:
        groups[stat.json_metadata["scenario"]].append(stat)

    paths = []

    for index, scenario in enumerate(scenarios):
        if scenario in exclude:
            continue
        group = groups[scenario]
        scenario_label = (
            f".{label.lower()}.{index}" if label is not None else ""
        ) + f".{scenario.lower().replace(' ', '-')}"
        path = f"{filename_prefix}{scenario_label}.csv"
        with open(path, "w", encoding="utf-8") as file:
            file.write(sinter.CSV_HEADER + "\n")
            file.writelines(stat.to_csv_line() + "\n" for stat in group)
        paths.append(path)

    return paths


def _build_task(
    circuit: stim.Circuit, scenario: str, physical_error_rate: float
) -> sinter.Task:
    noisy = stim.Circuit()
    for instruction in StimConversion.to_stim(circuit, per=physical_error_rate):
        assert isinstance(instruction, stim.CircuitInstruction)
        if not StimConversion.is_msc_observable(instruction):
            noisy.append(instruction)

    return sinter.Task(
        circuit=noisy,
        detector_error_model=noisy.detector_error_model(
            decompose_errors=True, ignore_decomposition_failures=True
        ),
        postselection_mask=np.packbits(
            np.array(
                [d.is_postselected for d in StimConversion.parse_detectors(circuit)],
                dtype=bool,
            ),
            bitorder="little",
        ),
        json_metadata={
            "scenario": scenario,
            "physical_error_rate": float(physical_error_rate),
        },
    )


def compute_ler_curve(
    circuit: stim.Circuit,
    scenario: str = "Scenario",
    shots=1e6,
    noise_levels: Optional[np.ndarray] = None,
    workers: int = (os.cpu_count() or 2) - 1,
    max_errors: int = 5000,
    file_tags: Optional[str] = None,
) -> pandas.DataFrame:
    if noise_levels is None:
        noise_levels = np.logspace(-6, -2, num=9)

    stats = sinter.collect(
        num_workers=workers,
        tasks=[_build_task(circuit, scenario, per) for per in noise_levels],
        decoders=["pymatching"],
        max_shots=int(shots),
        max_errors=max_errors,
        print_progress=True,
    )

    results = pandas.DataFrame(
        {
            "scenario": scenario,
            "circuit_hash": hashlib.sha256(str(circuit).encode()).hexdigest(),
            "physical_error_rate": [
                s.json_metadata["physical_error_rate"] for s in stats
            ],
            "total_shots": [s.shots for s in stats],
            "surviving_shots": [s.shots - s.discards for s in stats],
            "logical_errors": [s.errors for s in stats],
        }
    )

    surviving_shots = results["surviving_shots"].where(results["surviving_shots"] > 0)
    logical_error_rates = results["logical_errors"] / surviving_shots
    results["logical_error_rate"] = logical_error_rates
    results["logical_error_rate_wald_ci"] = 1.96 * np.sqrt(
        logical_error_rates * (1 - logical_error_rates) / surviving_shots
    )
    results["surviving_shots_rate"] = (
        results["surviving_shots"] / results["total_shots"]
    )
    results["discarded_shots_rate"] = 1.0 - results["surviving_shots_rate"]

    results = results.sort_values("physical_error_rate", ignore_index=True)

    if file_tags is not None:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        directory = Path("results/")
        directory.mkdir(exist_ok=True)
        tag = f"-{file_tags}" if file_tags else ""
        results.to_csv(
            directory / f"results-ler-{timestamp}{tag}.sinter.csv", index=False
        )

    return results

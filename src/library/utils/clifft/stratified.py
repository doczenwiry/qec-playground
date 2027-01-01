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
import os
from collections import Counter
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Optional, Iterable, cast

import clifft
import numpy as np
import pandas
import time

import stim
from rich.console import Console
from rich.progress import (
    Progress,
    SpinnerColumn,
    TextColumn,
    BarColumn,
    MofNCompleteColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
    TaskID,
)
from rich.table import Column
from scipy.stats import binom

from library.core.postselectors.complementary_gap import ComplementaryGapPostselector
from library.core.processing import StimConversion
from library.utils.clifft.evaluators.abstract_evaluator import (
    AbstractResultsEvaluator,
    EvaluatorFactory,
)
from library.core.postselectors.abstract_postselector import (
    AbstractPostselector,
    PostselectorFactory,
)

__all__ = ["compute_cer_curves", "compute_ler_curves"]


SEED = 42


def _append_csv(path: Path, frame: pandas.DataFrame, index: bool) -> None:
    frame.to_csv(path, mode="a", header=not path.exists(), index=index)


def _protocol_of(scenario: str, protocols: Sequence[str]) -> str:
    """The protocol of a scenario: the longest protocol name its key starts with."""
    matches = [p for p in protocols if scenario.startswith(p)]
    if not matches:
        raise ValueError(
            f"Scenario {scenario!r} matches none of the protocols {list(protocols)}."
        )
    return max(matches, key=len)


def _compute_cer_curve(
    scenario: str,
    circuit: stim.Circuit,
    program: clifft.Program,
    evaluator: AbstractResultsEvaluator,
    postselector: Optional[ComplementaryGapPostselector],
    strata: Iterable[int],
    shots_per_stratum: float,
    shots_per_batch: float = 1e6,
    max_errors: float = np.inf,
    cer_path: Optional[Path] = None,
    gap_path: Optional[Path] = None,
    workers: int = (os.cpu_count() or 2) - 1,
) -> tuple[pandas.DataFrame, pandas.DataFrame]:
    """Compute the Conditional Error Rates."""
    results_cer = pandas.DataFrame(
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
    )

    results_gap = pandas.DataFrame(
        {
            "scenario": pandas.Series(dtype=str),
            "k": pandas.Series(dtype=int),
            "complementary_gap": pandas.Series(dtype=float),
            "hard_surviving_shots": pandas.Series(dtype=float),
            "hard_logical_errors": pandas.Series(dtype=float),
        }
    )

    # Check that the circuit is deterministic.
    check = clifft.sample_k_survivors(program, shots=100_000, k=0, seed=SEED)
    if check.discards != 0 or check.logical_errors != 0:
        raise ValueError("Noiseless circuit is not deterministic.")

    # Check that the circuit contains noise sites
    if len(program.noise_site_probabilities) == 0:
        raise ValueError("Circuit doesn't contain any noise sites.")

    # Check that the noise probability is uniform across all noise sites.
    if not np.allclose(
        np.asarray(program.noise_site_probabilities),
        program.noise_site_probabilities[0],
    ):
        raise ValueError("Noise sites have non-uniform probabilities.")

    strata = list(strata)
    scenario_start = time.monotonic()
    shots_seen: Counter[int] = Counter()
    errors_seen: Counter[int] = Counter()

    with Progress(
        SpinnerColumn(finished_text="[green]✓"),
        TextColumn(
            "[bold]{task.description}", table_column=Column(width=32, no_wrap=True)
        ),
        BarColumn(bar_width=24),
        MofNCompleteColumn(table_column=Column(width=24, justify="right")),
        TextColumn(
            "{task.fields[errors]}", justify="right", table_column=Column(width=32)
        ),
        TimeElapsedColumn(table_column=Column(width=8)),
        TimeRemainingColumn(table_column=Column(width=8)),
        console=Console(width=160),
        transient=False,
    ) as bars:
        scenario_task = bars.add_task(scenario, total=len(strata), errors="")

        tasks: dict[int, TaskID] = {}
        for k in strata:
            tasks[k] = bars.add_task(
                f"  k={k}",
                total=int(shots_per_stratum),
                start=False,
                errors="0 undetected logical error(s)",
            )

        for k in strata:
            task = tasks[k]
            bars.start_task(task)
            start = time.monotonic()

            def update_progress(shots: int, errors: int) -> None:
                shots_seen[k] += shots
                errors_seen[k] += errors
                bars.update(
                    task,
                    advance=shots,
                    errors=f"{errors_seen[k]} undetected logical error(s)",
                )

            total_shots = 0.0
            surviving_shots = 0.0
            discarded_shots = 0.0
            logical_errors = 0.0
            surviving_gaps: Counter[float] = Counter()
            logical_errors_gaps: Counter[float] = Counter()

            batch = 0
            while total_shots < shots_per_stratum and logical_errors < max_errors:
                seed = SEED + 250204928 * k + batch
                results = clifft.sample_k_survivors(
                    program,
                    seed=seed,
                    threads=workers,
                    shots=int(shots_per_batch),
                    k=k,
                    keep_records=True,
                )

                # Ensure that the sampling produced valid results.
                assert results.total_shots is not None

                # Perform the evaluation of which shot contains a logical error
                errors = evaluator.evaluate(results)
                # Perform the filtering of which shot survives postselection
                gaps = np.full(len(errors), np.inf)
                surviving = np.ones(len(errors), dtype=bool)
                if postselector is not None:
                    gaps = postselector.compute_complementary_gaps(results.detectors)
                    surviving = gaps >= postselector.gap_threshold

                # Update the statistics
                total_shots += results.total_shots
                surviving_shots += int(surviving.sum())
                discarded_shots += results.total_shots - int(surviving.sum())

                errors_found = int((errors & surviving).sum())
                logical_errors += errors_found

                update_progress(results.total_shots, errors_found)

                bins = np.floor(gaps)
                values, counts = np.unique(bins, return_counts=True)
                surviving_gaps.update(dict(zip(values.tolist(), counts.tolist())))
                values, counts = np.unique(bins[errors], return_counts=True)
                logical_errors_gaps.update(dict(zip(values.tolist(), counts.tolist())))

                batch += 1

            gap_start = len(results_gap)
            for gap in sorted(surviving_gaps):
                results_gap.loc[len(results_gap)] = {
                    "scenario": scenario,
                    "k": k,
                    "complementary_gap": gap,
                    "hard_surviving_shots": surviving_gaps[gap],
                    "hard_logical_errors": logical_errors_gaps[gap],
                }

            bars.update(
                task,
                total=shots_seen[k],
                description=f"  k={k} ({time.monotonic() - start:.1f}s)",
                refresh=True,
            )
            bars.advance(scenario_task)

            # Compute the derived statistics
            if surviving_shots > 0:
                logical_error_rate = logical_errors / surviving_shots
                logical_error_rate_wald_ci = 1.96 * np.sqrt(
                    logical_error_rate * (1 - logical_error_rate) / surviving_shots
                )
            else:
                logical_error_rate = np.nan
                logical_error_rate_wald_ci = np.nan

            # Append the series for k to the overall DataFrame
            results_cer.loc[k] = {
                "scenario": scenario,
                "circuit_hash": hashlib.sha256(str(circuit).encode()).hexdigest(),
                "noise_sites": len(program.noise_site_probabilities),
                "total_shots": total_shots,
                "hard_gap_discarded_shots": discarded_shots,
                "hard_gap_surviving_shots": surviving_shots,
                "hard_gap_logical_errors": logical_errors,
                "gap_threshold": np.nan
                if postselector is None
                else postselector.gap_threshold,
                "logical_error_rate": logical_error_rate,
                "logical_error_rate_wald_ci": logical_error_rate_wald_ci,
            }
            if cer_path is not None:
                _append_csv(cer_path, results_cer.loc[[k]], index=True)
            if gap_path is not None:
                _append_csv(gap_path, results_gap.loc[gap_start:], index=False)

        bars.update(
            scenario_task,
            description=f"{scenario} ({time.monotonic() - scenario_start:.1f}s)",
            refresh=True,
        )

    return results_cer, results_gap


def compute_cer_curves(
    scenarios: dict[str, stim.Circuit],
    strata: Iterable[int],
    evaluator_factory: EvaluatorFactory,
    postselector_factory: Optional[PostselectorFactory] = None,
    shots_per_stratum: float = 1e6,
    shots_per_batch: float = 1e6,
    max_errors: float = np.inf,
    protocols: Sequence[str] = (),
    workers: int = (os.process_cpu_count() or 2) - 1,
) -> tuple[pandas.DataFrame, pandas.DataFrame]:
    """Computes the PER/LER curves using reweighted Stratified Monte Carlo Sampling."""
    results_cer: pandas.DataFrame = pandas.DataFrame(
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
    )

    results_gap = pandas.DataFrame(
        {
            "scenario": pandas.Series(dtype=str),
            "k": pandas.Series(dtype=int),
            "complementary_gap": pandas.Series(dtype=float),
            "hard_surviving_shots": pandas.Series(dtype=float),
            "hard_logical_errors": pandas.Series(dtype=float),
        }
    )

    # Resolve every scenario's protocol before any simulation starts.
    names = {scenario: _protocol_of(scenario, protocols) for scenario in scenarios}
    # One timestamp for the whole call: each protocol's points share a pair of files.
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    directory = Path("results/")
    directory.mkdir(exist_ok=True)

    for index, (scenario, circuit) in enumerate(scenarios.items()):
        cer_path = directory / f"results-cer-{timestamp}-{names[scenario]}.csv"
        gap_path = directory / f"results-gap-{timestamp}-{names[scenario]}.csv"

        # Compile the Clifft program to compute the Conditional Error Rates (w/ postselected detectors).
        program = StimConversion.to_clifft(
            circuit, replace_proxies=True, deterministic=True
        )

        # Decomposition is only needed to build a matching graph for decoded detectors.
        decompose = any(
            not d.is_postselected for d in StimConversion.parse_detectors(circuit)
        )
        dem = StimConversion.to_stim(circuit).detector_error_model(
            decompose_errors=decompose, ignore_decomposition_failures=decompose
        )
        # Prepare the evaluator strategy that will count the logical errors among the shots
        evaluator: AbstractResultsEvaluator = evaluator_factory(
            circuit, program, dem=dem
        )
        # Prepare the postselector that will determine which shots survive
        postselector: Optional[AbstractPostselector] = None
        if postselector_factory is not None:
            postselector = postselector_factory(circuit, dem=dem)

        scenario_cer, scenario_gap = _compute_cer_curve(
            scenario,
            circuit,
            program,
            evaluator=evaluator,
            postselector=cast(Optional[ComplementaryGapPostselector], postselector),
            strata=strata,
            shots_per_stratum=shots_per_stratum,
            shots_per_batch=shots_per_batch,
            max_errors=max_errors,
            workers=workers,
            cer_path=cer_path,
            gap_path=gap_path,
        )

        results_cer = pandas.concat([results_cer, scenario_cer])
        results_gap = pandas.concat([results_gap, scenario_gap], ignore_index=True)

    return results_cer, results_gap


# Based on Clifft's documentation about Importance Sampling
# cfr. https://unitaryfoundation.github.io/clifft/stable/guide/importance-sampling/
# cfr. https://unitaryfoundation.github.io/clifft/stable/guide/importance-sampling-tutorial/
def compute_ler_curves(
    scenario: str,
    circuit: stim.Circuit,
    results_cer: pandas.DataFrame,
    noise_levels: Optional[np.ndarray] = None,
    file_tags: Optional[str] = None,
) -> pandas.DataFrame:
    """Computes the PER/LER curves using reweighted Stratified Monte Carlo Sampling."""
    if noise_levels is None:
        noise_levels = np.logspace(-7, -2, num=11)

    results_ler = pandas.DataFrame(
        {
            "scenario": pandas.Series(dtype=str),
            "circuit_hash": pandas.Series(dtype=str),
            "physical_error_rate": pandas.Series(dtype=float),
            "logical_error_count": pandas.Series(dtype=int),
            "logical_error_rate": pandas.Series(dtype=float),
            "logical_error_rate_wald_ci": pandas.Series(dtype=float),
            "discarded_shots_rate": pandas.Series(dtype=float),
            "surviving_shots_rate": pandas.Series(dtype=float),
        }
    )

    # Retrieve the relevant CER curve
    cer_curve = results_cer[results_cer["scenario"] == scenario]

    # Retrieve the number of noise sites in the circuit.
    noise_sites = int(cer_curve["noise_sites"].iloc[0])
    for per in noise_levels:
        pmf = pandas.Series(
            binom.pmf(cer_curve.index, noise_sites, per),
            index=cer_curve.index,
            name="P(k)",
        )

        total_shots = cer_curve["total_shots"]
        surviving_rate_k = cer_curve["hard_gap_surviving_shots"] / total_shots.where(
            total_shots != 0.0
        )
        logical_error_rate_k = cer_curve["hard_gap_logical_errors"] / total_shots.where(
            total_shots != 0.0
        )

        weighted_logical_error_rate = sum(pmf * logical_error_rate_k)
        weighted_surviving_rate = sum(pmf * surviving_rate_k)
        variance = sum(
            pmf**2 * logical_error_rate_k * (1.0 - logical_error_rate_k) / total_shots
        )

        results_ler.loc[len(results_ler)] = {
            "scenario": scenario,
            "circuit_hash": hashlib.sha256(str(circuit).encode()).hexdigest(),
            "physical_error_rate": per,
            "logical_error_count": cer_curve["hard_gap_logical_errors"].sum(),
            "logical_error_rate": weighted_logical_error_rate / weighted_surviving_rate,
            "logical_error_rate_wald_ci": 1.96
            * np.sqrt(variance)
            / weighted_surviving_rate,
            "discarded_shots_rate": 1.0 - weighted_surviving_rate / sum(pmf),
            "surviving_shots_rate": weighted_surviving_rate / sum(pmf),
        }

    if file_tags is not None:
        directory = Path("results/")
        directory.mkdir(exist_ok=True)
        filename = f"results-ler-{datetime.now().strftime('%Y%m%d-%H%M%S')}" + (
            f"-{file_tags}" if file_tags else ""
        )
        results_ler.to_csv(directory / f"{filename}.csv", index=False)

    return results_ler

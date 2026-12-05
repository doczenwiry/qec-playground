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
from datetime import datetime
from pathlib import Path
from typing import Optional, Iterable, cast

import clifft
import numpy as np
import pandas
import time

import stim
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


def _compute_cer_curve(
    scenario: str,
    circuit: stim.Circuit,
    program: clifft.Program,
    evaluator: AbstractResultsEvaluator,
    postselector: ComplementaryGapPostselector,
    strata: Iterable[int],
    shots_per_stratum: float,
    shots_per_batch: float = 1e6,
    max_errors: float = np.inf,
    workers: int = (os.cpu_count() or 2) - 1,
) -> tuple[pandas.DataFrame, pandas.DataFrame]:
    """Compute the Conditional Error Rates."""
    results_cer = pandas.DataFrame(
        {
            "scenario": pandas.Series(dtype=str),
            "circuit_hash": pandas.Series(dtype=str),
            "total_shots": pandas.Series(dtype=float),
            "discarded_shots": pandas.Series(dtype=float),
            "surviving_shots": pandas.Series(dtype=float),
            "logical_errors": pandas.Series(dtype=float),
            "logical_error_rate": pandas.Series(dtype=float),
            "logical_error_rate_wald_ci": pandas.Series(dtype=float),
        },
        index=pandas.Index([], dtype=int, name="k"),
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

    gap_records: list[dict] = []
    for k in strata:
        total_shots = 0.0
        discarded_shots = 0.0
        surviving_shots = 0.0
        logical_errors = 0.0
        complementary_gaps: Counter[float] = Counter()

        print(f"{'>' if k == 0 else ','}k={k}:", end="")
        start = time.monotonic()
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
            gaps = postselector.compute_complementary_gaps(results.detectors)
            surviving = gaps >= postselector.gap_threshold

            # Update the statistics
            total_shots += results.total_shots
            surviving_shots += int(surviving.sum())
            discarded_shots += results.total_shots - int(surviving.sum())
            logical_errors += int((errors & surviving).sum())

            undetected = errors & surviving
            bins, counts = np.unique(np.floor(gaps[undetected]), return_counts=True)
            complementary_gaps.update(dict(zip(bins.tolist(), counts.tolist())))

            batch += 1

        final = time.monotonic()
        print(f"{round(final - start, 1)}s", end="")

        gap_records.extend(
            {"scenario": scenario, "k": k, "complementary_gap": g, "count": c}
            for g, c in sorted(complementary_gaps.items())
        )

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
            "total_shots": total_shots,
            "discarded_shots": discarded_shots,
            "surviving_shots": surviving_shots,
            "logical_errors": logical_errors,
            "logical_error_rate": logical_error_rate,
            "logical_error_rate_wald_ci": logical_error_rate_wald_ci,
        }
    print()

    return results_cer, pandas.DataFrame(gap_records)


def compute_cer_curves(
    scenarios: dict[str, stim.Circuit],
    evaluator_factory: EvaluatorFactory,
    postselector_factory: PostselectorFactory,
    strata: Iterable[int],
    shots_per_stratum: float = 1e6,
    shots_per_batch: float = 1e6,
    max_errors: float = np.inf,
    replace_proxies: bool = False,
    workers: int = (os.process_cpu_count() or 2) - 1,
    file_tags: Optional[str] = None,
) -> pandas.DataFrame:
    """Computes the PER/LER curves using reweighted Stratified Monte Carlo Sampling."""
    results_cer: pandas.DataFrame = pandas.DataFrame(
        {
            "scenario": pandas.Series(dtype=str),
            "circuit_hash": pandas.Series(dtype=str),
            "total_shots": pandas.Series(dtype=float),
            "discarded_shots": pandas.Series(dtype=float),
            "surviving_shots": pandas.Series(dtype=float),
            "logical_errors": pandas.Series(dtype=float),
            "logical_error_rate": pandas.Series(dtype=float),
            "logical_error_rate_wald_ci": pandas.Series(dtype=float),
        },
        index=pandas.Index([], dtype=int, name="k"),
    )

    results_gap: pandas.DataFrame = pandas.DataFrame(
        {
            "scenario": pandas.Series(dtype=str),
            "k": pandas.Series(dtype=int),
            "complementary_gap": pandas.Series(dtype=float),
            "count": pandas.Series(dtype=float),
        }
    )

    for index, (scenario, circuit) in enumerate(scenarios.items()):
        # Compile the Clifft program to compute the Conditional Error Rates (w/ postselected detectors).
        program = StimConversion.to_clifft(
            circuit,
            per=float(0.001),
            replace_proxies=replace_proxies,
            deterministic=True,
        )

        dem = StimConversion.to_stim(circuit, per=1e-3).detector_error_model(
            decompose_errors=True, ignore_decomposition_failures=True
        )
        # Prepare the evaluator strategy that will count the logical errors among the shots
        evaluator: AbstractResultsEvaluator = evaluator_factory(
            circuit, program, dem=dem
        )
        # Prepare the postselector that will determine which shots survive
        postselector: AbstractPostselector = postselector_factory(circuit, dem=dem)

        start = time.monotonic()
        print(f"Computing Conditional Error Rates for {scenario} ...")
        scenario_cer, scenario_gap = _compute_cer_curve(
            scenario,
            circuit,
            program,
            evaluator=evaluator,
            postselector=cast(ComplementaryGapPostselector, postselector),
            strata=strata,
            shots_per_stratum=shots_per_stratum,
            shots_per_batch=shots_per_batch,
            max_errors=max_errors,
            workers=workers,
        )
        final = time.monotonic()
        print(f"> {round(final - start, 2)}s")

        results_cer = pandas.concat([results_cer, scenario_cer])
        results_gap = pandas.concat([results_gap, scenario_gap], ignore_index=True)

    if file_tags is not None:
        directory = Path("results/")
        directory.mkdir(exist_ok=True)
        filename = f"results-cer-{datetime.now().strftime('%Y%m%d-%H%M%S')}" + (
            f"-{file_tags}" if file_tags else ""
        )
        results_cer.to_csv(directory / f"{filename}.csv")

        filename = f"results-gap-{datetime.now().strftime('%Y%m%d-%H%M%S')}" + (
            f"-{file_tags}" if file_tags else ""
        )
        results_gap.to_csv(directory / f"{filename}.csv", index=False)

    return results_cer


# Based on Clifft's documentation about Importance Sampling
# cfr. https://unitaryfoundation.github.io/clifft/stable/guide/importance-sampling/
# cfr. https://unitaryfoundation.github.io/clifft/stable/guide/importance-sampling-tutorial/
def compute_ler_curves(
    scenario: str,
    circuit: stim.Circuit,
    results_cer: pandas.DataFrame,
    noise_levels: Optional[np.ndarray] = None,
    replace_proxies: bool = False,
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
            "logical_error_rate": pandas.Series(dtype=float),
            "logical_error_rate_wald_ci": pandas.Series(dtype=float),
            "discarded_shots_rate": pandas.Series(dtype=float),
            "surviving_shots_rate": pandas.Series(dtype=float),
        }
    )

    # Retrieve the relevant CER curve
    cer_curve = results_cer[results_cer["scenario"] == scenario]

    # Compile the Clifft program to compute the Conditional Error Rates (w/ postselected detectors).
    program = StimConversion.to_clifft(
        circuit,
        per=float(0.001),
        replace_proxies=replace_proxies,
        deterministic=True,
    )

    for per in noise_levels:
        pmf = pandas.Series(
            binom.pmf(cer_curve.index, len(program.noise_site_probabilities), per),
            index=cer_curve.index,
            name="P(k)",
        )

        total_shots = cer_curve["total_shots"]
        surviving_rate_k = cer_curve["surviving_shots"] / total_shots.where(
            total_shots != 0.0
        )
        logical_error_rate_k = cer_curve["logical_errors"] / total_shots.where(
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

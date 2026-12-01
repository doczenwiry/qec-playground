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

import os
from typing import Optional, Callable

import clifft
import numpy as np
import pandas
import time

import stim
from scipy.stats import binom

from library.core.processing import StimConversion
from library.utils.clifft.evaluators.abstract_result_evaluator import (
    AbstractResultsEvaluator,
)

__all__ = ["compute_ler_curves"]


SEED = 42


def _compute_stratum_data(
    program: clifft.Program,
    workers: int,
    strata_count: int,
    shots_per_stratum: float,
    shots_per_batch: float = 1e6,
    max_errors: float = np.inf,
    evaluator: Optional[AbstractResultsEvaluator] = None,
) -> pandas.DataFrame:
    strata = pandas.DataFrame(
        {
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

    # Check that the circuit contain noise sites
    if len(program.noise_site_probabilities) == 0:
        raise ValueError("Circuit doesn't contain any noise sites.")

    # Check that the noise probability is uniform across all noise sites.
    if not np.allclose(
        np.asarray(program.noise_site_probabilities),
        program.noise_site_probabilities[0],
    ):
        raise ValueError("Noise sites have non-uniform probabilities.")

    for k in range(strata_count + 1):
        total_shots = 0.0
        discarded_shots = 0.0
        surviving_shots = 0.0
        logical_errors = 0.0

        batch = 0
        while total_shots < shots_per_stratum and logical_errors < max_errors:
            seed = SEED + 250204928 * k + batch
            results = clifft.sample_k_survivors(
                program,
                seed=seed,
                threads=workers,
                shots=int(shots_per_batch),
                k=k,
                keep_records=evaluator is not None,
            )

            # Ensure that the sampling produced valid results.
            assert results.total_shots is not None
            assert results.logical_errors is not None
            assert results.passed_shots is not None
            assert results.discards is not None

            total_shots += results.total_shots
            discarded_shots += results.discards
            surviving_shots += results.passed_shots

            if evaluator is not None:
                errors, accepted = evaluator.evaluate(results)
                logical_errors += int((errors & accepted).sum())
                rejected = int((~accepted).sum())
                surviving_shots -= rejected
                discarded_shots += rejected
            else:
                logical_errors += results.logical_errors

            batch += 1

        if total_shots > 0:
            logical_error_rate = logical_errors / total_shots
            logical_error_rate_wald_ci = 1.96 * np.sqrt(
                logical_error_rate * (1 - logical_error_rate) / total_shots
            )
        else:
            logical_error_rate = np.nan
            logical_error_rate_wald_ci = np.nan

        strata.loc[k] = pandas.Series(
            {
                "total_shots": total_shots,
                "discarded_shots": discarded_shots,
                "surviving_shots": surviving_shots,
                "logical_errors": logical_errors,
                "logical_error_rate": logical_error_rate,
                "logical_error_rate_wald_ci": logical_error_rate_wald_ci,
            }
        )

    return strata


# Based on Clifft's documentation about Importance Sampling
# cfr. https://unitaryfoundation.github.io/clifft/stable/guide/importance-sampling/
# cfr. https://unitaryfoundation.github.io/clifft/stable/guide/importance-sampling-tutorial/
def compute_ler_curves(
    scenarios: dict[str, stim.Circuit],
    evaluator_factory: Callable[
        [stim.Circuit, clifft.Program], AbstractResultsEvaluator
    ],
    shots_per_stratum: float = 1e6,
    shots_per_batch: float = 1e6,
    max_errors: float = np.inf,
    strata_count: int = 16,
    noise_levels: Optional[np.ndarray] = None,
    workers: Optional[int] = None,
    exclude: Optional[list[str]] = None,
    replace_proxies: bool = False,
) -> tuple[dict[str, pandas.DataFrame], dict[str, pandas.DataFrame]]:
    """Computes the PER/LER curves using Stratified Monte Carlo Sampling."""
    if exclude is None:
        exclude = []

    if workers is None:
        workers = (os.process_cpu_count() or 2) - 1

    if noise_levels is None:
        noise_levels = np.logspace(-7, -2, num=11)

    results_ler: dict[str, pandas.DataFrame] = {}
    results_cer: dict[str, pandas.DataFrame] = {}
    for index, (scenario, circuit) in enumerate(scenarios.items()):
        if scenario in exclude:
            continue

        # Compile the Clifft program to compute the Conditional Error Rates.
        program = StimConversion.to_clifft(
            circuit,
            per=float(0.001),
            replace_proxies=replace_proxies,
            deterministic=True,
        )

        # Prepare the specific evaluator strategy for the shots
        evaluator: AbstractResultsEvaluator = evaluator_factory(circuit, program)

        start = time.monotonic()
        print(f"Computing Conditional Error Rates for {scenario} ...")
        strata = _compute_stratum_data(
            program,
            workers=workers,
            evaluator=evaluator,
            strata_count=strata_count,
            shots_per_stratum=shots_per_stratum,
            shots_per_batch=shots_per_batch,
            max_errors=max_errors,
        )
        final = time.monotonic()
        print(f"> {round(final - start, 2)}s")

        ler = pandas.DataFrame(
            {
                "physical_error_rate": pandas.Series(dtype=float),
                "logical_error_rate": pandas.Series(dtype=float),
                "logical_error_rate_wald_ci": pandas.Series(dtype=float),
                "discarded_shots_rate": pandas.Series(dtype=float),
                "surviving_shots_rate": pandas.Series(dtype=float),
            }
        )

        for per in noise_levels:
            pmf = pandas.Series(
                binom.pmf(strata.index, len(program.noise_site_probabilities), per),
                index=strata.index,
                name="P(k)",
            )

            total_shots = strata["total_shots"]
            surviving_rate_k = strata["surviving_shots"] / total_shots.where(
                total_shots != 0.0
            )
            logical_error_rate_k = strata["logical_errors"] / total_shots.where(
                total_shots != 0.0
            )

            weighted_logical_error_rate = sum(pmf * logical_error_rate_k)
            weighted_surviving_rate = sum(pmf * surviving_rate_k)
            variance = sum(
                pmf**2
                * logical_error_rate_k
                * (1.0 - logical_error_rate_k)
                / total_shots
            )

            ler.loc[len(ler)] = pandas.Series(
                {
                    "physical_error_rate": per,
                    "logical_error_rate": weighted_logical_error_rate
                    / weighted_surviving_rate,
                    "logical_error_rate_wald_ci": 1.96
                    * np.sqrt(variance)
                    / weighted_surviving_rate,
                    "discarded_shots_rate": 1.0 - weighted_surviving_rate / sum(pmf),
                    "surviving_shots_rate": weighted_surviving_rate / sum(pmf),
                }
            )

        results_ler[scenario] = ler
        results_cer[scenario] = strata

    return results_ler, results_cer

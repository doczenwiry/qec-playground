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


import numpy as np
import pandas
from scipy.stats import binom


def _compute_overhead_curve(
    scenario: str,
    results_cer: pandas.DataFrame,
    results_gap: pandas.DataFrame,
    noise_sites: int,
    per: float = 1e-3,
) -> pandas.DataFrame:

    scenario_gaps = results_gap[
        (results_gap["scenario"] == scenario)
        & np.isfinite(results_gap["complementary_gap"])
    ]
    scenario_cers = results_cer[results_cer["scenario"] == scenario]

    pivot = dict(index="k", columns="complementary_gap", aggfunc="sum", fill_value=0)

    # Surviving shots (with default values of 0 for missing)
    surviving_shots = (
        scenario_gaps.pivot_table(values="hard_surviving_shots", **pivot)
        .iloc[:, ::-1]
        .cumsum(axis=1)
        .iloc[:, ::-1]
    )
    surviving_shots = surviving_shots.reindex(scenario_cers.index, fill_value=0)

    # Logical errors (with default values of 0 for missing)
    logical_errors = (
        scenario_gaps.pivot_table(values="hard_logical_errors", **pivot)
        .iloc[:, ::-1]
        .cumsum(axis=1)
        .iloc[:, ::-1]
    )
    logical_errors = logical_errors.reindex(scenario_cers.index, fill_value=0)

    total_shots = scenario_cers.loc[surviving_shots.index, "total_shots"]
    pmf = np.asarray(
        binom.pmf(surviving_shots.index.to_numpy(), noise_sites, per), dtype=np.float64
    )
    normalization: float = pmf.sum()

    shot_survival_rate = (
        surviving_shots.div(total_shots, axis=0).mul(pmf, axis=0).sum() / normalization
    )
    probability_of_logical_error = (
        logical_errors.div(total_shots, axis=0).mul(pmf, axis=0).sum() / normalization
    )

    logical_error_rate = logical_errors.div(total_shots, axis=0)
    ler_variance = (
        logical_error_rate.mul(1.0 - logical_error_rate)
        .div(total_shots, axis=0)
        .mul(pmf**2, axis=0)
        .sum()
    )

    return pandas.DataFrame(
        {
            "scenario": scenario,
            "physical_error_rate": per,
            "complementary_gap": shot_survival_rate.index,
            "surviving_shots_rate": shot_survival_rate,
            "logical_error_rate": probability_of_logical_error / shot_survival_rate,
            "logical_error_rate_wald_ci": 1.96
            * np.sqrt(ler_variance)
            / (shot_survival_rate * normalization),
        }
    )


def compute_overhead_curves(
    results_cer: pandas.DataFrame,
    results_gap: pandas.DataFrame,
    noise_sites: dict[str, int],
    per: float = 1e-3,
) -> pandas.DataFrame:
    return pandas.concat(
        [
            _compute_overhead_curve(
                scenario, results_cer, results_gap, noise_sites[scenario], per
            )
            for scenario in results_gap["scenario"].unique()
        ],
        ignore_index=True,
    )

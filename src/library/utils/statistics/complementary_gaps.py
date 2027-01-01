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


import pandas
from scipy.stats import binom


def compute_gap_distribution(
    results_cer: pandas.DataFrame,
    results_gap: pandas.DataFrame,
    scenario: str,
    per: float = 1e-3,
) -> pandas.DataFrame:
    """Distribution of the complementary gap of a scenario at a physical error rate.

    Per gap bin, the strata are reweighted by the binomial probability of k faults:
    - shots: probability that a shot survives hard postselection with this gap,
    - errors: probability that it does so and carries a logical error,
    - survival_rate, logical_error_rate, expected_attempts: the rates obtained when
      keeping every shot whose gap is at least this bin (shots with an infinite gap,
      i.e. with no gap computed, are always kept).
    """
    cer = results_cer[results_cer["scenario"] == scenario]
    gap = results_gap[results_gap["scenario"] == scenario]
    if cer.empty:
        raise ValueError(f"No conditional error rates found for scenario {scenario}.")
    noise_sites = int(cer["noise_sites"].iloc[0])

    pmf = pandas.Series(binom.pmf(cer.index, noise_sites, per), index=cer.index)
    weight = (pmf / cer["total_shots"].where(cer["total_shots"] > 0)).fillna(0.0)
    normalization = float(pmf.sum())

    weighted = gap.assign(w=gap["k"].map(weight).fillna(0.0))
    table = (
        weighted.assign(
            shots=weighted["hard_surviving_shots"] * weighted["w"],
            errors=weighted["hard_logical_errors"] * weighted["w"],
        )
        .groupby("complementary_gap")[["shots", "errors"]]
        .sum()
        .div(normalization)
        .sort_index()
    )

    # Keeping every shot with gap >= T: cumulative sums from the top (inf, i.e. no gap, always kept).
    kept = table[::-1].cumsum()[::-1]
    table["survival_rate"] = kept["shots"]
    table["logical_error_rate"] = kept["errors"] / kept["shots"].where(
        kept["shots"] > 0
    )
    table["expected_attempts"] = 1.0 / table["survival_rate"]
    return table.reset_index()

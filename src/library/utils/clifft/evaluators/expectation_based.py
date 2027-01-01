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

import clifft
import numpy as np

from typing import override, Mapping, Optional

from dataclasses import dataclass

import stim

from library.core.common import Pauli
from library.core.decoders.abstract_decoder import AbstractDecoder
from library.core.decoders.matching import MatchingDecoder
from library.core.processing import StimConversion
from library.utils.clifft.evaluators.abstract_evaluator import (
    AbstractResultsEvaluator,
)


@dataclass(frozen=True)
class ExpectationBasedEvaluator(AbstractResultsEvaluator):
    """Evaluator to determine which shots contain an undetected logical error.

    A logical error occurs when the decoder corrections fails to turn the state reported
    by the expectation probes into the one described by the provided expectations.
    """

    decoders: dict[Pauli, AbstractDecoder]
    """Decoder for each of the Pauli observables."""
    expectations: np.ndarray
    """Expectation for each of the Pauli observables."""

    @staticmethod
    def build(
        circuit: stim.Circuit,
        program: clifft.Program,
        expectations: Optional[Mapping[str, float]] = None,
        dem: Optional[stim.DetectorErrorModel] = None,
    ) -> AbstractResultsEvaluator:
        # Ensure there are three probes available to extract the expectations.
        if program.num_exp_vals < 3:
            raise ValueError("Program does not contain the X/Y/Z expectation probes.")
        # Ensure the detectors are consistent between the circuit and the program.
        if program.num_detectors != circuit.num_detectors:
            raise ValueError("Program and circuit do not have the same detectors.")

        if dem is None:
            dem = StimConversion.to_stim(circuit, per=1e-3).detector_error_model(
                decompose_errors=True, ignore_decomposition_failures=True
            )

        # Only build decoders for the bases that have decoded (non-postselected) detectors.
        bases = {
            d.basis
            for d in StimConversion.parse_detectors(circuit)
            if not d.is_postselected
        }
        decoders: dict[Pauli, AbstractDecoder] = {
            basis: MatchingDecoder.build(circuit, basis, dem=dem)
            for basis in (Pauli.X, Pauli.Z)
            if basis in bases
        }

        # Learn the expectations from noiseless shots; they must agree to be a reference.
        if expectations is None:
            clean = clifft.sample_k_survivors(
                program, shots=8, k=0, seed=0, keep_records=True
            )
            values = np.asarray(clean.exp_vals)[:, :3]
            if not np.allclose(values, values[0], atol=1e-6):
                raise ValueError(
                    "Noiseless expectation values differ between shots: the state is not fixed."
                )
            expectations = dict(zip("XYZ", values[0].tolist()))

        return ExpectationBasedEvaluator(
            decoders=decoders,
            expectations=np.array([expectations[p] for p in "XYZ"]),
        )

    @override
    def evaluate(self, results: clifft.SampleResult) -> np.ndarray:
        if (
            results.exp_vals is None
            or np.ndim(results.exp_vals) != 2
            or np.shape(results.exp_vals)[1] < 3
        ):
            raise ValueError(
                "Results do not contain enough values of Pauli-expectation probes."
            )

        unflipped = np.zeros(len(results.exp_vals), dtype=np.int8)
        flips = {
            basis: (
                self.decoders[basis].decode(results.detectors).astype(np.int8)
                if basis in self.decoders
                else unflipped
            )
            for basis in (Pauli.X, Pauli.Z)
        }

        corrected = results.exp_vals[:, :3] * np.column_stack(
            [
                1 - 2 * flips[Pauli.X],
                1 - 2 * (flips[Pauli.X] ^ flips[Pauli.Z]),
                1 - 2 * flips[Pauli.Z],
            ]
        )

        return np.asarray(
            ~np.isclose(corrected, self.expectations, atol=1e-6).all(axis=1), dtype=bool
        )

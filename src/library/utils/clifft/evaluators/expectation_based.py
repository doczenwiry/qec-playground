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

from typing import override, Mapping

from dataclasses import dataclass

import stim

from library.core.common import Pauli
from library.core.decoders.abstract_decoder import AbstractDecoder
from library.core.decoders.matching import MatchingDecoder
from library.utils.clifft.evaluators.abstract_evaluator import (
    AbstractResultsEvaluator,
)


@dataclass(frozen=True)
class ExpectationBasedEvaluator(AbstractResultsEvaluator):
    """Used to evaluate the logical errors.

    A logical error occurs when the decoder corrections fails to turn the state reported
    by the expectation probes into the one described by the provided expectations.
    """

    decoders: dict[Pauli, AbstractDecoder]
    expectations: np.ndarray

    @staticmethod
    def build(
        circuit: stim.Circuit,
        program: clifft.Program,
        expectations: Mapping[str, float],
    ) -> AbstractResultsEvaluator:
        if program.num_exp_vals < 3:
            raise ValueError("Program does not contain the X/Y/Z expectation probes.")
        if program.num_detectors != circuit.num_detectors:
            raise ValueError("Program and circuit do not have the same detectors.")

        decoders: dict[Pauli, AbstractDecoder] = {}
        for observable in (Pauli.X, Pauli.Z):
            decoders[observable] = MatchingDecoder.build(circuit, observable)

        return ExpectationBasedEvaluator(
            decoders=decoders,
            expectations=np.array([expectations[p] for p in "XYZ"]),
        )

    @override
    def evaluate(self, results: clifft.SampleResult) -> np.ndarray:
        assert results.passed_shots is not None

        if (
            results.exp_vals is None
            or np.ndim(results.exp_vals) != 2
            or np.shape(results.exp_vals)[1] < 3
        ):
            raise ValueError(
                "Results do not contain enough values of Pauli-expectation probes."
            )

        n = int(results.passed_shots)
        flips = {basis: np.zeros(n, dtype=np.uint8) for basis in (Pauli.X, Pauli.Z)}
        for observable, decoder in self.decoders.items():
            flips[observable], _ = decoder.decode(results.detectors)

        flip_x = flips[Pauli.X].astype(np.int8)
        flip_z = flips[Pauli.Z].astype(np.int8)
        decoded = results.exp_vals[:, :3] * np.column_stack(
            [1 - 2 * flip_x, 1 - 2 * (flip_x ^ flip_z), 1 - 2 * flip_z]
        )

        return np.asarray(
            ~np.isclose(decoded, self.expectations, atol=1e-6).all(axis=1), dtype=bool
        )

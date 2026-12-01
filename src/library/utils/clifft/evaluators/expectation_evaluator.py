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

from typing import override

from dataclasses import dataclass
from library.core.common import Pauli
from library.core.decoders.abstract_decoder import AbstractDecoder
from library.utils.clifft.evaluators.abstract_result_evaluator import (
    AbstractResultEvaluator,
)


@dataclass(frozen=True)
class ProbeEvaluator(AbstractResultEvaluator):
    """Logical error = decoder corrections don't map the probed triplet onto the expected one."""

    decoders: dict[Pauli, AbstractDecoder]
    expected: np.ndarray
    gap_threshold: float = 0.0

    @override
    def evaluate(self, result: clifft.SampleResult) -> tuple[np.ndarray, np.ndarray]:
        assert result.passed_shots is not None

        n = int(result.passed_shots)
        flips = {basis: np.zeros(n, dtype=np.uint8) for basis in (Pauli.X, Pauli.Z)}
        accepted = np.ones(n, dtype=bool)
        for observable, decoder in self.decoders.items():
            flips[observable], gaps = decoder.decode(result.detectors)
            accepted &= gaps >= self.gap_threshold

        flip_x = flips[Pauli.X].astype(np.int8)
        flip_z = flips[Pauli.Z].astype(np.int8)
        decoded = result.exp_vals[:, :3] * np.column_stack(
            [1 - 2 * flip_x, 1 - 2 * (flip_x ^ flip_z), 1 - 2 * flip_z]
        )
        errors = np.asarray(
            ~np.isclose(decoded, self.expected, atol=1e-6).all(axis=1), dtype=bool
        )
        return errors, accepted

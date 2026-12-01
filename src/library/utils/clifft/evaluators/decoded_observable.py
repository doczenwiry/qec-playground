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

from dataclasses import dataclass

import clifft
import numpy as np

from library.core.decoders.abstract_decoder import AbstractDecoder
from library.utils.clifft.evaluators.abstract_result_evaluator import (
    AbstractResultsEvaluator,
)


@dataclass(frozen=True)
class DecodedObservableEvaluator(AbstractResultsEvaluator):
    """Logical error = the decoded readout observable flipped."""

    decoder: AbstractDecoder

    def evaluate(self, result: clifft.SampleResult) -> tuple[np.ndarray, np.ndarray]:
        flips, _ = self.decoder.decode(result.detectors)
        errors = result.observables[:, 0].astype(bool) ^ flips.astype(bool)
        return errors, np.ones(len(errors), dtype=bool)

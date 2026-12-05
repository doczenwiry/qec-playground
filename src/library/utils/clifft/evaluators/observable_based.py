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
from typing import Optional, override

import clifft
import numpy as np
import pymatching
import stim

from library.core.decoders.matching import MatchingDecoder
from library.core.processing import StimConversion
from library.utils.clifft.evaluators.abstract_evaluator import AbstractResultsEvaluator


@dataclass(frozen=True)
class ObservableBasedEvaluator(AbstractResultsEvaluator):
    graph: Optional[pymatching.Matching]
    decoded: np.ndarray
    index: int = 0

    @staticmethod
    def build(
        circuit: stim.Circuit,
        program: clifft.Program,
        index: int = 0,
        dem: Optional[stim.DetectorErrorModel] = None,
    ) -> AbstractResultsEvaluator:
        detectors = StimConversion.parse_detectors(circuit)
        decoded = np.array(
            [d.index for d in detectors if not d.is_postselected], dtype=int
        )
        excluded = np.array([d.is_postselected for d in detectors], dtype=bool)

        if dem is None:
            dem = StimConversion.to_stim(circuit, per=1e-3).detector_error_model(
                decompose_errors=True, ignore_decomposition_failures=True
            )

        graph = None
        if len(decoded) > 0:
            graph = MatchingDecoder.build_graph(circuit, decoded, excluded, dem=dem)
        return ObservableBasedEvaluator(graph, decoded, index)

    @override
    def evaluate(self, results) -> np.ndarray:
        observables = np.asarray(results.observables)[:, self.index]

        predicted = np.zeros_like(observables)
        if self.graph is not None:
            detectors = np.asarray(results.detectors)[:, self.decoded]
            predicted = self.graph.decode_batch(detectors)[:, self.index]

        return np.asarray(predicted != observables, dtype=bool)

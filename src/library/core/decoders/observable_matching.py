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
from typing import override, Optional

import numpy as np
import pymatching
import stim

from library.core.common import Pauli
from library.core.decoders.abstract_decoder import AbstractDecoder
from library.core.processing import StimConversion


@dataclass(frozen=True)
class ObservableMatchingDecoder(AbstractDecoder):
    """MWPM over every detector, predicting the flip of observable 0."""

    graph: pymatching.Matching

    @override
    @staticmethod
    def build(
        circuit: stim.Circuit, observable: Pauli
    ) -> Optional[ObservableMatchingDecoder]:
        dem = StimConversion.to_stim(circuit, per=1e-3).detector_error_model(
            decompose_errors=True, ignore_decomposition_failures=True
        )
        return ObservableMatchingDecoder(
            pymatching.Matching.from_detector_error_model(dem)
        )

    @override
    def decode(self, detection_events: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        flips = self.graph.decode_batch(detection_events)[:, 0].astype(np.uint8)
        return flips, np.full(len(flips), np.inf)

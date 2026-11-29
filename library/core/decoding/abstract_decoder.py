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

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np
import stim

from library.core.circuitry import Circuitry
from library.core.common import Pauli

__all__ = ["AbstractDecoder"]


class AbstractDecoder(ABC):
    @staticmethod
    @abstractmethod
    def build(circuitry: Circuitry, observable: Pauli) -> Optional[AbstractDecoder]:
        pass

    @abstractmethod
    def decode(self, detection_events: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pass

    @staticmethod
    def _split_components(
        targets: list[stim.DemTarget],
    ) -> list[tuple[list[int], set[int]]]:
        components: list[tuple[list[int], set[int]]] = [([], set())]
        for target in targets:
            if target.is_separator():
                components.append(([], set()))
            elif target.is_relative_detector_id():
                components[-1][0].append(target.val)
            elif target.is_logical_observable_id():
                components[-1][1].add(target.val)
        return components

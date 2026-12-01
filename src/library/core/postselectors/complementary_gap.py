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
from typing import override

import numpy as np
import pymatching  # type: ignore[import-untyped]
import stim

from library.core.common import Pauli
from library.core.decoders.matching import MatchingDecoder
from library.core.postselectors.abstract_postselector import AbstractPostselector
from library.core.processing import StimConversion

_DECIBELS_PER_NEPER = 10 / np.log(10)


@dataclass(frozen=True)
class ComplementaryGapPostselector(AbstractPostselector):
    graphs: dict[Pauli, tuple[pymatching.Matching, np.ndarray]]
    gap_threshold: float = 0.0

    @staticmethod
    def build(
        circuit: stim.Circuit, gap_threshold: float = 0.0
    ) -> AbstractPostselector:
        detectors = StimConversion.parse_detectors(circuit)
        excluded = np.array(
            [not d.is_complementary_gap or d.is_postselected for d in detectors],
            dtype=bool,
        )
        graphs: dict[Pauli, tuple[pymatching.Matching, np.ndarray]] = {}
        for observable in (Pauli.X, Pauli.Z):
            window = np.array(
                [
                    d.index
                    for d in detectors
                    if d.is_complementary_gap
                    and not d.is_postselected
                    and d.basis == observable
                ],
                dtype=int,
            )
            graph = MatchingDecoder.build_graph(
                circuit, window, excluded, observable_node=True
            )
            if not any(
                b is not None and len(window) in (a, b) for a, b, _ in graph.edges()
            ):
                raise ValueError(
                    f"No error mechanism flips the {observable.name} observable: the gap is undefined."
                )
            graphs[observable] = (graph, window)
        return ComplementaryGapPostselector(graphs=graphs, gap_threshold=gap_threshold)

    @override
    def postselect(self, detectors: np.ndarray) -> np.ndarray:
        surviving = np.ones(len(detectors), dtype=bool)
        for graph, window in self.graphs.values():
            syndromes = detectors[:, window]
            toggle = np.zeros((len(syndromes), 1), dtype=syndromes.dtype)
            _, weights_0 = graph.decode_batch(
                np.hstack([syndromes, toggle]), return_weights=True
            )
            _, weights_1 = graph.decode_batch(
                np.hstack([syndromes, 1 - toggle]), return_weights=True
            )
            surviving &= (
                np.abs(weights_1 - weights_0) * _DECIBELS_PER_NEPER
                >= self.gap_threshold
            )
        return surviving

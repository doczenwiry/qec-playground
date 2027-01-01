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

import itertools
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
    graphs: dict[tuple[int, Pauli], tuple[pymatching.Matching, np.ndarray]]
    """The graphs together with their """
    gap_threshold: float = 0.0

    @staticmethod
    def build(
        circuit: stim.Circuit,
        gap_threshold: float = 0.0,
        dem: Optional[stim.DetectorErrorModel] = None,
    ) -> AbstractPostselector:

        # Extract the detectors from the circuit
        detectors = StimConversion.parse_detectors(circuit)

        # Store the detectors that this decoder must ignore
        excluded = np.array(
            [not d.is_complementary_gap or d.is_postselected for d in detectors],
            dtype=bool,
        )

        graphs: dict[tuple[int, Pauli], tuple[pymatching.Matching, np.ndarray]] = {}
        identifiers = sorted({d.msc for d in detectors if d.msc is not None})

        # Ensure that every Complementary Gap detector belongs to an MSC.
        orphans = [
            d.index for d in detectors if d.is_complementary_gap and d.msc is None
        ]
        if orphans:
            raise ValueError(
                f"Complementary gap detectors without an MSC identifier: {orphans}."
            )

        if not any(d.is_complementary_gap and not d.is_postselected for d in detectors):
            return ComplementaryGapPostselector(graphs={}, gap_threshold=gap_threshold)

        if not identifiers:
            raise ValueError(
                "No MSC identifier found: the complementary gap is undefined."
            )

        if dem is None:
            dem = StimConversion.to_stim(circuit, per=1e-3).detector_error_model(
                decompose_errors=True, ignore_decomposition_failures=True
            )

        # Build the graphs with their window of detectors for each cultivation and basis.
        for identifier, observable in itertools.product(
            identifiers, (Pauli.X, Pauli.Z)
        ):
            decoded = np.array(
                [
                    d.index
                    for d in detectors
                    if d.msc == identifier
                    and d.is_complementary_gap
                    and not d.is_postselected
                    and d.basis == observable
                ],
                dtype=int,
            )
            graph = MatchingDecoder.build_graph(
                circuit, decoded, excluded, encoded_observable=identifier, dem=dem
            )

            # Ensure the observable can be flipped by some error mechanism.
            if not any(
                b is not None and len(decoded) in (a, b) for a, b, _ in graph.edges()
            ):
                raise ValueError(
                    f"No error mechanism flips the {observable.name} observable of MSC {identifier}: the gap is undefined."
                )
            graphs[(identifier, observable)] = (graph, decoded)

        return ComplementaryGapPostselector(graphs=graphs, gap_threshold=gap_threshold)

    def compute_complementary_gaps(self, detectors: np.ndarray) -> np.ndarray:
        gaps = np.full(len(detectors), np.inf, dtype=float)
        for graph, window in self.graphs.values():
            syndromes = detectors[:, window]
            toggle = np.zeros((len(syndromes), 1), dtype=syndromes.dtype)
            _, weights_0 = graph.decode_batch(
                np.hstack([syndromes, toggle]), return_weights=True
            )
            _, weights_1 = graph.decode_batch(
                np.hstack([syndromes, 1 - toggle]), return_weights=True
            )
            gaps = np.minimum(gaps, np.abs(weights_1 - weights_0) * _DECIBELS_PER_NEPER)
        return gaps

    @override
    def postselect(self, detectors: np.ndarray) -> np.ndarray:
        return self.compute_complementary_gaps(detectors) >= self.gap_threshold

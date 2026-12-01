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

from typing import Optional, cast, override

import numpy as np
import pymatching  # type: ignore[import-untyped]
import stim

from library.core.common import Pauli
from library.core.decoders.abstract_decoder import AbstractDecoder
from library.core.processing import StimConversion

__all__ = ["MatchingDecoder"]


@dataclass(frozen=True)
class MatchingDecoder(AbstractDecoder):
    observable: Pauli
    graph: pymatching.Matching
    decoded_detectors: np.ndarray

    @override
    @staticmethod
    def build(circuit: stim.Circuit, observable: Pauli) -> MatchingDecoder:
        if observable not in (Pauli.X, Pauli.Z):
            raise ValueError("Can only build Decoder for Pauli X or Z observables.")
        detectors = StimConversion.parse_detectors(circuit)
        decoded = np.array(
            [
                d.index
                for d in detectors
                if not d.is_postselected and d.basis == observable
            ],
            dtype=int,
        )
        excluded = np.array([d.is_postselected for d in detectors], dtype=bool)
        graph = MatchingDecoder.build_graph(
            circuit, decoded, excluded, observable_node=False
        )
        return MatchingDecoder(observable, graph, decoded)

    @staticmethod
    def build_graph(
        circuit: stim.Circuit,
        decoded: np.ndarray,
        excluded: np.ndarray,
        observable_node: bool,
    ) -> pymatching.Matching:
        """Graph on the `decoded` detectors, skipping every error touching an `excluded` one.
        With observable_node, observable flips become edges to node len(decoded) instead of fault_ids."""
        if len(decoded) == 0:
            raise ValueError("No detectors suitable for a decoder found.")

        mapping = {int(old): new for new, old in enumerate(decoded)}
        node = len(decoded) if observable_node else None
        dem = StimConversion.to_stim(circuit, per=1e-3).detector_error_model(
            decompose_errors=True, ignore_decomposition_failures=True
        )
        graph = pymatching.Matching()

        for instruction in dem.flattened():
            if instruction.type == "error":
                components = AbstractDecoder._split_components(
                    instruction.targets_copy()
                )
                if not any(excluded[d] for ds, _ in components for d in ds):
                    for ds, observables in components:
                        inside = [d in mapping for d in ds]
                        if ds and all(inside):
                            MatchingDecoder._add_component(
                                graph,
                                [mapping[d] for d in ds],
                                observables,
                                instruction.args_copy()[0],
                                node,
                            )
                        elif any(inside):
                            raise ValueError(
                                f"Component {ds} straddles the decoded graph."
                            )

        nodes = len(decoded) + int(observable_node)
        if graph.num_detectors < nodes:
            graph.add_boundary_edge(nodes - 1, weight=1e9)
        return graph

    @override
    def decode(self, detection_events: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per shot, the predicted flip of this decoder's logical observable and a cretinous confidence."""
        predictions = cast(
            np.ndarray,
            self.graph.decode_batch(detection_events[:, self.decoded_detectors]),
        )
        flips = np.zeros(len(detection_events), dtype=np.uint8)
        if predictions.shape[1] > 0:
            flips = predictions[:, 0].astype(np.uint8)
        return flips, np.full(len(flips), np.inf)

    @staticmethod
    def _add_component(
        matching: pymatching.Matching,
        detectors: list[int],
        observables: set[int],
        probability: float,
        observable_node: Optional[int],
    ):
        if len(detectors) > 2:
            raise ValueError(f"Non-graphlike error on decoded detectors {detectors}.")
        flips = len(observables) % 2 == 1
        if observable_node is not None and flips and len(detectors) == 2:
            raise ValueError(
                f"Observable flipped by a non-boundary component {detectors}."
            )

        fault_ids = observables if observable_node is None else set()
        options = dict(
            weight=np.log((1 - probability) / probability),
            error_probability=probability,
            merge_strategy="independent",
        )
        if observable_node is not None and flips:
            matching.add_edge(detectors[0], observable_node, **options)
        elif len(detectors) == 2:
            matching.add_edge(
                detectors[0], detectors[1], fault_ids=fault_ids, **options
            )
        else:
            matching.add_boundary_edge(detectors[0], fault_ids=fault_ids, **options)

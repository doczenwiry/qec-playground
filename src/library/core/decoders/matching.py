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
    """Abstracts the details of working with a PyMatching decoder for convenience."""

    observable: Pauli
    """The observable that this decoder is working on."""
    graph: pymatching.Matching
    """The graph of error mechanisms that this decoder will be using."""
    decoded_detectors: np.ndarray
    """The detectors whose events this decoder will rely on."""

    @override
    @staticmethod
    def build(
        circuit: stim.Circuit,
        observable: Pauli,
        dem: Optional[stim.DetectorErrorModel] = None,
    ) -> MatchingDecoder:
        if observable not in (Pauli.X, Pauli.Z):
            raise ValueError("Can only build Decoder for Pauli X or Z observables.")

        # Extract the detectors from the circuit
        detectors = StimConversion.parse_detectors(circuit)

        # Store the detectors that are relevant to this decoder
        decoded = np.array(
            [
                d.index
                for d in detectors
                if not d.is_postselected and d.basis == observable
            ],
            dtype=int,
        )
        # Store the detectors that this decoder must ignore
        excluded = np.array([d.is_postselected for d in detectors], dtype=bool)

        if dem is None:
            dem = StimConversion.to_stim(circuit, per=1e-3).detector_error_model(
                decompose_errors=True, ignore_decomposition_failures=True
            )

        # Build the matching graph this decoder must operate on
        graph = MatchingDecoder.build_graph(circuit, decoded, excluded, dem=dem)

        return MatchingDecoder(observable, graph, decoded)

    @staticmethod
    def build_graph(
        circuit: stim.Circuit,
        decoded: np.ndarray,
        excluded: np.ndarray,
        encoded_observable: Optional[int] = None,
        dem: Optional[stim.DetectorErrorModel] = None,
    ) -> pymatching.Matching:
        """Graph on the `decoded` detectors, skipping every error touching an `excluded` one.

        Args:
            circuit: the circuit on which the decoding will be performed.
            decoded: the detectors whose events will be decoded.
            excluded: the detectors that must be ignored by this decoder.
            encoded_observable: the index of the observable to encode as a node of the graph, if any.
            dem: a DetectorErrorModel to use for the circuit.

        """

        if len(decoded) == 0:
            raise ValueError("No detectors suitable for a decoder found.")

        # Renumber the old detector identifiers within a range starting from 0.
        mapping = {int(old): new for new, old in enumerate(decoded)}
        # Assign the identifier to the observable node if required
        node = len(decoded) if encoded_observable is not None else None

        # Build the DEM for this problem.
        if dem is None:
            dem = StimConversion.to_stim(circuit, per=1e-3).detector_error_model(
                decompose_errors=True, ignore_decomposition_failures=True
            )
        graph = pymatching.Matching()

        # Build the graph from the DEM
        for instruction in dem.flattened():
            if instruction.type == "error":
                # Separate the components of the error mechanism (i.e. D*, L*)
                components = AbstractDecoder._split_components(
                    instruction.targets_copy()
                )

                # If the error mechanism contains no excluded detector and all its components
                # only involve the decoded detectors, add all those components to the graph.
                if not any(excluded[d] for ds, _ in components for d in ds):
                    for ds, os in components:
                        inside = [d in mapping for d in ds]
                        if ds and all(inside):
                            MatchingDecoder._add_component(
                                graph,
                                [mapping[d] for d in ds],
                                os,
                                instruction.args_copy()[0],
                                node,
                                encoded_observable,
                            )
                        elif any(inside):
                            raise ValueError(
                                f"Component {ds} of error mechanism straddles the decoded graph."
                            )

        # Ensure the observable_node is included in the graph by adding a boundary edge to it.
        nodes = len(decoded) + int(encoded_observable is not None)
        if graph.num_detectors < nodes:
            graph.add_boundary_edge(
                nodes - 1,
                weight=max(
                    (float(data["weight"]) for _, _, data in graph.edges()), default=1.0
                ),
            )

        return graph

    @override
    def decode(self, detection_events: np.ndarray) -> np.ndarray:
        """Per shot, the flip of the logical observable predicted by the decoder."""
        predictions = cast(
            np.ndarray,
            self.graph.decode_batch(detection_events[:, self.decoded_detectors]),
        )

        if predictions.shape[1] > 0:
            return predictions[:, 0].astype(np.uint8)
        else:
            return np.zeros(len(detection_events), dtype=np.uint8)

    @staticmethod
    def _add_component(
        matching: pymatching.Matching,
        detectors: list[int],
        observables: set[int],
        probability: float,
        observable_node: Optional[int],
        encoded_observable: Optional[int],
    ):
        if len(detectors) > 2:
            raise ValueError(f"Non-graphlike error on decoded detectors {detectors}.")

        flips = (
            encoded_observable in observables
            if encoded_observable is not None
            else len(observables) % 2 == 1
        )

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

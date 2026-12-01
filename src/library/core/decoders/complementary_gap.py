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
import logging
import numpy as np
import pymatching  # type: ignore[import-untyped]
import stim

from library.core.common import Pauli
from library.core.decoders.abstract_decoder import AbstractDecoder
from library.core.processing import StimConversion

__all__ = ["ComplementaryGapDecoder"]


@dataclass(frozen=True)
class ComplementaryGapDecoder(AbstractDecoder):
    observable: Pauli
    graph: pymatching.Matching
    decoded_detectors: np.ndarray

    DECIBELS_PER_NEPER = 10 / np.log(10)

    @override
    @staticmethod
    def build(
        circuit: stim.Circuit, observable: Pauli
    ) -> Optional[ComplementaryGapDecoder]:
        if observable not in (Pauli.X, Pauli.Z):
            raise ValueError(
                "Can only build ComplementaryGapDecoder for Pauli X or Z observables."
            )

        # Only keep the detectors that contribute to the ComplementaryGap computation.
        detectors = StimConversion.parse_detectors(circuit)
        in_gap = np.array([d.is_complementary_gap for d in detectors], dtype=bool)
        decoded_detectors = np.array(
            [
                d.index
                for d in detectors
                if d.is_complementary_gap and d.basis == observable
            ],
            dtype=int,
        )

        decoder: Optional[ComplementaryGapDecoder] = None
        if len(decoded_detectors) > 0:
            mapping = {int(old): new for new, old in enumerate(decoded_detectors)}
            observable_node = len(decoded_detectors)
            dem = StimConversion.to_stim(circuit, per=1e-3).detector_error_model(
                decompose_errors=True, ignore_decomposition_failures=True
            )
            graph = pymatching.Matching()
            undetectable_probability = 0.0

            for instruction in dem.flattened():
                if instruction.type == "error":
                    probability = instruction.args_copy()[0]
                    components = AbstractDecoder._split_components(
                        instruction.targets_copy()
                    )
                    if any(not in_gap[d] for ds, _ in components for d in ds):
                        continue
                    for ds, observables in components:
                        inside = [d in mapping for d in ds]
                        if all(inside):
                            if ComplementaryGapDecoder._add_component(
                                graph,
                                [mapping[d] for d in ds],
                                observables,
                                probability,
                                observable_node,
                            ):
                                undetectable_probability += probability
                        elif any(inside):
                            raise ValueError(
                                f"Component {ds} straddles the {observable.name}-type graph."
                            )

            if undetectable_probability > 0:
                logging.warning(
                    "%s observable flipped by undetectable mechanisms (total probability %.2e at p=1e-3).",
                    observable.name,
                    undetectable_probability,
                )
            if not any(observable_node in (a, b) for a, b, _ in graph.edges()):
                raise ValueError(
                    f"No error mechanism flips the {observable.name} observable: the gap is undefined."
                )
            if graph.num_detectors < observable_node + 1:
                graph.add_boundary_edge(observable_node, weight=1e9)

            decoder = ComplementaryGapDecoder(observable, graph, decoded_detectors)

        return decoder

    @override
    def decode(self, detection_events: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per shot, the predicted flip of this decoder's logical observable and its gap in dB."""
        syndromes = detection_events[:, self.decoded_detectors]
        observable = np.zeros((len(syndromes), 1), dtype=syndromes.dtype)
        _, weights_0 = self.graph.decode_batch(
            np.hstack([syndromes, observable]), return_weights=True
        )
        _, weights_1 = self.graph.decode_batch(
            np.hstack([syndromes, 1 - observable]), return_weights=True
        )
        flips = (weights_1 < weights_0).astype(np.uint8)
        gaps = (
            np.abs(weights_1 - weights_0) * ComplementaryGapDecoder.DECIBELS_PER_NEPER
        )
        return flips, gaps

    @staticmethod
    def _add_component(
        matching: pymatching.Matching,
        detectors: list[int],
        observables: set[int],
        probability: float,
        observable_node: int,
    ) -> bool:
        """Add one graphlike component as an edge (two detectors) or a boundary edge (one).
        Returns True if the component flips the observable without touching any detector."""
        weight = np.log((1 - probability) / probability)
        if len(detectors) > 2:
            raise ValueError(f"Non-graphlike error on decoded detectors {detectors}.")

        flips_observable = len(observables) % 2 == 1
        if flips_observable and len(detectors) == 2:
            raise ValueError(
                f"Observable flipped by a non-boundary component {detectors}."
            )

        if flips_observable and len(detectors) == 1:
            matching.add_edge(
                detectors[0],
                observable_node,
                weight=weight,
                error_probability=probability,
                merge_strategy="independent",
            )
        elif not flips_observable and len(detectors) == 2:
            matching.add_edge(
                detectors[0],
                detectors[1],
                weight=weight,
                error_probability=probability,
                merge_strategy="independent",
            )
        elif not flips_observable and len(detectors) == 1:
            matching.add_boundary_edge(
                detectors[0],
                weight=weight,
                error_probability=probability,
                merge_strategy="independent",
            )

        return flips_observable and len(detectors) == 0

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

from collections import defaultdict
from contextlib import contextmanager
from typing import Union, Iterable, Optional, Iterator
import logging

import numpy as np
import clifft
import stim
from IPython.core.display import Markdown

from library.core.detector import Detector, DetectorTag
from library.core.processing import StimConversion, NOISELESS
from library.core.qubit_array import QubitArray


class Circuitry:
    """A wrapper to easily move between Stim and Clifft when switching between Clifford and non-Clifford."""

    def __init__(self, qubits: QubitArray, opacity: float = 0.0):
        self.__msc_id: Optional[int] = None
        self.__physical_qubits = qubits
        self.__circuit: stim.Circuit = stim.Circuit()
        self.__polygon_qubits: set[int] = set()
        self.__detectors: list[Detector] = []
        self.__polygons: dict[int, list[str]] = defaultdict(list)

        for location, qubit in self.__physical_qubits.qubits.items():
            self.append("QUBIT_COORDS", [qubit], location)

        if opacity > 0.0:
            self.annotate_polygons(
                [
                    f"POLYGON(0,1,0,{opacity}) {' '.join(map(str, self.__physical_qubits.corners))}"
                ]
            )
            self.append_tick()

    @contextmanager
    def msc_id(self, identifier: int) -> Iterator[None]:
        """Marks every detector annotated within this context as belonging to the cultivation `identifier`."""
        if identifier < 1:
            raise ValueError(f"MSC identifiers start from 1. [req. {identifier}]")
        previous = self.__msc_id
        self.__msc_id = identifier
        try:
            yield
        finally:
            self.__msc_id = previous

    @property
    def used_qubits(self):
        return StimConversion.used_qubits(self.__circuit)

    @property
    def circuit(self) -> stim.Circuit:
        return self.__circuit.copy()

    def as_text(
        self,
        per: Optional[float] = None,
        replace_proxies: bool = False,
        expectation_probes: Optional[bool] = None,
        keep_polygons: bool = True,
        keep_tags: bool = True,
    ) -> str:
        probes = replace_proxies if expectation_probes is None else expectation_probes
        circuit, offsets, mapping = StimConversion.prepare(
            self.__circuit,
            per,
            polygon_qubits=self.__polygon_qubits if keep_polygons else (),
        )
        text = StimConversion.render_lines(
            circuit,
            replace_proxies=replace_proxies,
            expectation_probes=probes,
            keep_tags=keep_tags,
        )

        if keep_polygons:
            text = [
                f"#!pragma {line}" if line.startswith("POLYGON") else line
                for line in self.__insert_polygons(text, offsets, mapping)
            ]

        return "\n".join(text)

    def as_stim(
        self, per: Optional[float] = None, keep_polygons: bool = True
    ) -> stim.Circuit:
        return stim.Circuit(
            self.as_text(per, expectation_probes=False, keep_polygons=keep_polygons)
        )

    def as_clifft(
        self,
        replace_proxies: bool = False,
        per: Optional[float] = None,
        deterministic: bool = False,
    ) -> clifft.Program:
        return StimConversion.to_clifft(
            self.__circuit,
            per=per,
            replace_proxies=replace_proxies,
            deterministic=deterministic,
        )

    @property
    def detectors(self) -> tuple[Detector, ...]:
        return tuple(self.__detectors)

    @property
    def postselection_mask(self):
        return [detector.is_postselected for detector in self.__detectors]

    @property
    def complementary_gap_detectors(self):
        return np.flatnonzero(
            [detector.is_complementary_gap for detector in self.__detectors]
        )

    def missing_detectors(self, unknown_input: bool = False) -> list:
        return self.as_stim().missing_detectors(unknown_input=unknown_input)

    @staticmethod
    def __remap_polygon(polygon: str, mapping: dict[int, int]) -> str:
        head, *qubits = polygon.split(" ")
        return " ".join([head, *(str(mapping[int(q)]) for q in qubits)])

    def __insert_polygons(
        self,
        lines: list[str],
        offsets: list[int],
        mapping: dict[int, int],
        spacing: bool = False,
    ):
        inserted = 0

        # Insert all registered polygons where they belong
        for line_number, polygons in self.__polygons.items():
            for polygon in polygons:
                lines.insert(
                    offsets[line_number] + inserted,
                    self.__remap_polygon(polygon, mapping),
                )
                inserted += 1
            if spacing:
                lines.insert(offsets[line_number] + inserted, "TICK")
                inserted += 1

        return lines

    @property
    def num_qubits(self) -> int:
        return len(self.used_qubits)

    @property
    def num_detectors(self):
        return len(self.__detectors)

    def __len__(self):
        return len(self.__circuit)

    def to_crumble_url(
        self,
        label: str = "",
        polygons: bool = True,
        spacing: bool = False,
        location: str = "https://algassert.com/crumble.html",
        marks: Optional[list[tuple[int, dict[int, str], int]]] = None,
    ) -> Markdown:
        compact, offsets, mapping = StimConversion.prepare(
            self.__circuit, polygon_qubits=self.__polygon_qubits
        )
        lines = StimConversion.render_lines(compact, keep_tags=False)

        if marks:
            for op_idx, pauli, mk_idx in sorted(
                marks, key=lambda m: m[0], reverse=True
            ):
                lines[op_idx + 1 : op_idx + 1] = ["TICK"] + [
                    f"MARK{p}({mk_idx}) {q}" for q, p in sorted(pauli.items())
                ]
        elif polygons:
            lines = self.__insert_polygons(lines, offsets, mapping, spacing=spacing)

        complete_url = location + "#circuit=" + ";".join(lines).replace(" ", "_")

        return Markdown(f"[Open in Crumble ({label})]({complete_url})")

    def to_file(
        self,
        filename: str,
        polygons: bool = True,
        per: Optional[float] = None,
        replace_proxies: bool = False,
        keep_tags: bool = True,
    ):
        circuit_text = self.as_text(
            per,
            replace_proxies=replace_proxies,
            keep_polygons=polygons,
            keep_tags=keep_tags,
        )

        filename += ".clifft" if replace_proxies else ".stim"
        with open(filename, "w", encoding="utf-8") as file:
            file.write(circuit_text)

    def annotate_polygons(self, polygons: list[str]):
        for polygon in polygons:
            for qb in polygon.split(" ")[1:]:
                self.__polygon_qubits.add(int(qb))
        self.__polygons[len(self.__circuit)].extend(polygons)

    def annotate_detector(
        self, *labels: str, tags: DetectorTag = DetectorTag.DEFAULT
    ) -> bool:
        if DetectorTag.COMPLEMENTARY_GAP in tags and self.__msc_id is None:
            raise ValueError(
                f"Complementary Gap detector requires an MSC context. [labels:{labels}]"
            )

        is_recorded = all(self.__physical_qubits.has_record(label) for label in labels)

        if is_recorded:
            latest = max(labels, key=self.__physical_qubits.retrieve_measurement)
            location = self.__physical_qubits.location_of(latest)
            coordinates = (
                None if location is None else (*location, self.__circuit.num_ticks)
            )
            detector = Detector(
                len(self.__detectors), tuple(labels), tags, msc=self.__msc_id
            )
            self.append(
                "DETECTOR",
                map(self.__physical_qubits.retrieve_target_rec, labels),
                coordinates,
                tag=",".join(
                    filter(
                        None,
                        [
                            StimConversion.msc_tag(detector.msc),
                            tags.text,
                            StimConversion.basis_tag(detector.basis),
                        ],
                    )
                ),
            )
            self.__detectors.append(detector)
        else:
            logging.warning(f"Requested some unrecorded measurement [request:{labels}]")
            for label in labels:
                if not self.__physical_qubits.has_record(label):
                    logging.warning(f"> {label} not recorded")
        return is_recorded

    def attach_observable(self, index: int, *extras: str, tag: str = ""):
        self.append(
            "OBSERVABLE_INCLUDE",
            map(self.__physical_qubits.retrieve_target_rec, [*extras]),
            index,
            tag=tag,
        )

    def append_pauli_observable(self, index: int, pauli: dict[int, str], tag: str = ""):
        """Includes a Pauli product (without measuring it) and some records in an observable."""
        self.append(
            "OBSERVABLE_INCLUDE",
            [stim.target_pauli(qubit, p) for qubit, p in pauli.items()],
            index,
            tag=tag,
        )

    def append_observable(
        self,
        index: int,
        label: str,
        observable: dict[int, str],
        *extras: str,
        flip: bool = False,
        noiseless: bool = True,
    ):
        tag = NOISELESS if noiseless else ""
        pauli = stim.PauliString(observable)
        self.append("MPP", -pauli if flip else pauli, tag=tag)
        self.__physical_qubits.record_measurement(label)
        self.append(
            "OBSERVABLE_INCLUDE",
            map(self.__physical_qubits.retrieve_target_rec, [label, *extras]),
            index,
        )
        self.append_tick(tag=tag)

    def append_tick(self, tag: str = ""):
        self.__circuit.append("TICK", [], tag=tag)

    def append(
        self,
        name: str,
        targets: Union[
            int,
            stim.GateTarget,
            stim.PauliString,
            Iterable[Union[int, stim.GateTarget, stim.PauliString]],
        ],
        arg: Union[float, Iterable[float], None] = None,
        tag: str = "",
    ):
        targets = list(targets) if isinstance(targets, Iterable) else [targets]

        self.__circuit.append(name, targets, arg, tag=tag)

    def detectors_report(self, open_boundaries: bool = False):
        # print("Detector statistics : ")
        print(
            f"> Measurement records : {len(self.__physical_qubits.measurements_index)}"
        )
        print(
            f"> Number of detectors : {self.num_detectors} [postselected:{sum(int(ps) for ps in self.postselection_mask)}]"
        )

        gauge_found = False
        try:
            self.as_stim().detector_error_model(allow_gauge_detectors=False)
        except ValueError:
            gauge_found = True
        missing_detectors = self.missing_detectors(unknown_input=open_boundaries)
        print(
            f"> Missing detectors : {len(missing_detectors)} [Gauge:{'FOUND' if gauge_found else 'NONE'}]"
        )
        for detector in missing_detectors:
            records = list(
                map(
                    lambda neg: self.__physical_qubits.retrieve_record(neg.value),
                    detector.targets_copy(),
                )
            )
            print(f">> Detector : {records}")

    def __str__(self):
        return str(self.__circuit)

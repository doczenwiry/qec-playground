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

import logging
import itertools
from enum import Enum

from typing import List, Optional

import stim

from library.core.circuitry import Circuitry
from library.core.detector import DetectorTag
from library.core.qubit_array import QubitArray
from library.core.common import Pauli
from library.utils.stim.noise import NOISELESS

logger = logging.getLogger(__name__)


class SteaneCodePatch:
    class Injection(Enum):
        S = 0
        T = 1

    QUBITS = {
        "D0": (2.0, 2.0),
        "D1": (0.5, 1.5),
        "D2": (2.0, 1.0),
        "D3": (3.0, 2.0),
        "D4": (2.5, 0.5),
        "D5": (1.0, 0.0),
        "D6": (1.0, 1.0),
        "RD": (3.0, 1.0),
        "RX": (3.5, 1.5),
        "RZ": (2.5, 1.5),
        "GD": (2.0, 0.0),
        "GX": (1.5, -0.5),
        "GZ": (1.5, 0.5),
        "BD": (1.0, 2.0),
        "BX": (1.5, 2.5),
        "BZ": (1.5, 1.5),
        "EX0": (0.5, 0.5),
        "EX1": (0.5, 2.5),
        "d1": (0.0, 2.0),
        "d4": (3.0, 0.0),
    }

    SUPPORTS = {
        "START": {
            "R": ["D0", "D2", "D4", "RZ"],
            "G": ["D2", "D6", "GD", "D4"],
            "B": ["D0", "BZ", "D6", "D2"],
        },
        "COMPACT": {
            "R": ["D0", "D2", "D4", "D3"],
            "G": ["D2", "D6", "D5", "D4"],
            "B": ["D0", "D1", "D6", "D2"],
        },
        "DIFFUSE": {
            "R": ["D0", "D2", "d4", "D3"],
            "G": ["D2", "D6", "D5", "d4"],
            "B": ["D0", "d1", "D6", "D2"],
        },
        "FINAL": {
            "R": ["D0", "D2", "d4", "D3"],
            "G": ["D2", "D6", "D5", "d4"],
            "B": ["D0", "BD", "D6", "D2"],
        },
    }

    Z_FLAG_COUNT: int = 2

    def __init__(
        self,
        qubits: QubitArray,
        anchor: tuple[int, int] = (0, 1),
    ):
        self.__anchor = anchor
        self.__injection_gate = "S"
        self.__injection_gate_tag = "proxy:T"
        self.__inversion_gate = "S_DAG"
        self.__inversion_gate_tag = "proxy:T_DAG"
        self.__available_qubits = qubits
        px, py = anchor
        self.__used_qubits = {
            label: qubits[(px + dx, py + dy)]
            for label, (dx, dy) in SteaneCodePatch.QUBITS.items()
        }

    def __translate_qubit_ids(self, *qubits: str) -> List[int]:
        return list(map(lambda q: self.__used_qubits[q], qubits))

    def support(self, compact: bool = True) -> List[int]:
        if compact:
            return [self.__used_qubits[f"D{q}"] for q in range(7)]
        else:
            return [
                self.__used_qubits[q]
                for q in ["D0", "d1", "D2", "D3", "d4", "D5", "D6"]
            ]

    def logical(self, basis: Pauli, compact: bool = True, final: bool = False):
        match basis:
            case Pauli.X:
                return {self.__used_qubits[f"D{q}"]: "X" for q in [1, 5, 6]}
            case Pauli.Y:
                # TODO: study the effect of using the weight-5 Y-observable (i.e. Z0*Y1*Z3*X5*X6)
                if compact:
                    return {self.__used_qubits[f"D{q}"]: "Y" for q in range(7)}
                elif final:
                    return {
                        self.__used_qubits[q]: "Y"
                        for q in ["D0", "BD", "D2", "D3", "d4", "D5", "D6"]
                    }
                else:
                    return {
                        self.__used_qubits[q]: "Y"
                        for q in ["D0", "d1", "D2", "D3", "d4", "D5", "D6"]
                    }
            case Pauli.Z:
                return {self.__used_qubits[f"D{q}"]: "Z" for q in [0, 1, 3]}

    def stabilizers(self, style: str = "COMPACT"):
        return {
            color: self.__translate_qubit_ids(*stabs)
            for color, stabs in SteaneCodePatch.SUPPORTS[style].items()
        }

    def pauli_stabilizers(self, style: str = "COMPACT") -> dict[str, dict[int, str]]:
        if style not in SteaneCodePatch.SUPPORTS:
            raise ValueError(f"Unknown stabilizer style : {style}")
        return {
            stabilizer + color: {
                qubit: stabilizer for qubit in self.__translate_qubit_ids(*support)
            }
            for stabilizer, (color, support) in itertools.product(
                ["X", "Z"], SteaneCodePatch.SUPPORTS[style].items()
            )
        }

    def __get_polygons(self, stabilizers: dict[str, list[str]], opacity: float = 0.5):
        polygons = []
        for color, support in stabilizers.items():
            x, y, z = int(color == "R"), int(color == "G"), int(color == "B")
            polygons.append(
                f"POLYGON({x},{y},{z},{opacity}) {
                    ' '.join(map(str, self.__translate_qubit_ids(*support)))
                }"
            )
        return polygons

    def get_polygons(
        self,
        initial: bool = False,
        compact: bool = True,
        final: bool = False,
        opacity: float = 0.5,
    ):
        if initial:
            return self.__get_polygons(SteaneCodePatch.SUPPORTS["START"], opacity)
        elif final:
            return self.__get_polygons(SteaneCodePatch.SUPPORTS["FINAL"], opacity)
        elif compact:
            return self.__get_polygons(SteaneCodePatch.SUPPORTS["COMPACT"], opacity)
        else:
            return self.__get_polygons(SteaneCodePatch.SUPPORTS["DIFFUSE"], opacity)

    def annotate_detectors(
        self,
        circuitry: Circuitry,
        sdc_rounds: int = 0,
        prefix: str = "STN",
    ):
        # Annotate all SUPERDENSE detectors
        for color in self.stabilizers().keys():
            if sdc_rounds >= 1:
                circuitry.annotate_detector(
                    f"{prefix}:SDC0:X{color}", tags=DetectorTag.POSTSELECTED
                )
                circuitry.annotate_detector(
                    f"{prefix}:SDC0:Z{color}", tags=DetectorTag.POSTSELECTED
                )
            for prev, curr in itertools.pairwise(range(sdc_rounds)):
                circuitry.annotate_detector(
                    f"{prefix}:SDC{curr}:Z{color}",
                    f"{prefix}:SDC{prev}:Z{color}",
                    tags=DetectorTag.POSTSELECTED,
                )

        for prev, curr in itertools.pairwise(range(sdc_rounds)):
            circuitry.annotate_detector(
                f"{prefix}:SDC{curr}:XR", tags=DetectorTag.POSTSELECTED
            )
            circuitry.annotate_detector(
                f"{prefix}:SDC{curr}:XG",
                f"{prefix}:SDC{prev}:XR",
                f"{prefix}:SDC{prev}:XG",
                tags=DetectorTag.POSTSELECTED,
            )
            circuitry.annotate_detector(
                f"{prefix}:SDC{curr}:XB",
                f"{prefix}:SDC{prev}:XG",
                tags=DetectorTag.POSTSELECTED,
            )

        # Annotate the DOUBLE-CHECK detectors
        for label in ["CC", "RZ", "GZ", "D1", "BZ", "EX0", "EX1", "D4"]:
            circuitry.annotate_detector(
                f"{prefix}:CULT:{label}", tags=DetectorTag.POSTSELECTED
            )
        for number in range(SteaneCodePatch.Z_FLAG_COUNT):
            circuitry.annotate_detector(
                f"{prefix}:CULT:Z{number}", tags=DetectorTag.POSTSELECTED
            )

        # Annotate the TELEPORTATION stabilized detectors
        last = sdc_rounds - 1
        for color in self.stabilizers().keys():
            circuitry.annotate_detector(
                f"{prefix}:TPT0:Z{color}",
                f"{prefix}:SDC{last}:Z{color}",
                tags=DetectorTag.POSTSELECTED,
            )
            for prev, curr in itertools.pairwise(range(2)):
                circuitry.annotate_detector(
                    f"{prefix}:TPT{curr}:Z{color}",
                    f"{prefix}:TPT{prev}:Z{color}",
                    tags=DetectorTag.POSTSELECTED,
                )

        circuitry.annotate_detector(
            f"{prefix}:TPT0:XR", f"{prefix}:SDC{last}:XG", tags=DetectorTag.POSTSELECTED
        )
        circuitry.annotate_detector(
            f"{prefix}:TPT0:XG", f"{prefix}:SDC{last}:XR", tags=DetectorTag.POSTSELECTED
        )
        circuitry.annotate_detector(f"{prefix}:TPT0:XB", tags=DetectorTag.POSTSELECTED)

        for color in self.stabilizers().keys():
            circuitry.annotate_detector(
                f"{prefix}:TPT1:X{color}", tags=DetectorTag.POSTSELECTED
            )

    PREPARATION_MOMENTS = range(11)

    def append_injection(self, circuit: Circuitry, moment: Optional[int] = None):
        if moment is None:
            for moment in self.PREPARATION_MOMENTS:
                self.append_injection(circuit, moment)
                circuit.append_tick()
            return

        match moment:
            case 0:
                circuit.append("RX", self.__translate_qubit_ids("D0", "D2", "D4", "D6"))
                circuit.append(
                    "RZ",
                    self.__translate_qubit_ids(
                        "D1", "D3", "D5", "RD", "RZ", "GD", "GZ", "BD", "BZ"
                    ),
                )
            case 1:
                circuit.append(
                    "CX", self.__translate_qubit_ids("D0", "BZ", "D2", "RZ", "D4", "GD")
                )
            case 2:
                circuit.append(
                    "CX",
                    self.__translate_qubit_ids(
                        "D0", "RZ", "D2", "BZ", "D4", "RD", "GD", "GZ"
                    ),
                )
            case 3:
                circuit.append(
                    "CX", self.__translate_qubit_ids("D6", "BZ", "RD", "RZ", "GZ", "GD")
                )
            case 4:
                circuit.append(
                    "CX",
                    self.__translate_qubit_ids(
                        "D4", "RD", "D6", "GZ", "RZ", "D3", "BZ", "BD"
                    ),
                )
            case 5:
                circuit.append(
                    "CX", self.__translate_qubit_ids("D2", "GZ", "D3", "RZ", "BD", "D1")
                )
            case 6:
                circuit.append("CX", self.__translate_qubit_ids("D1", "D6", "BD", "BZ"))
            case 7:
                circuit.append("CX", self.__translate_qubit_ids("D1", "BD", "GZ", "D6"))
            case 8:
                circuit.append(
                    self.__injection_gate,
                    self.__translate_qubit_ids("D6"),
                    tag=self.__injection_gate_tag,
                )
                circuit.append("CX", self.__translate_qubit_ids("GZ", "D5"))
            case 9:
                circuit.append("CX", self.__translate_qubit_ids("GZ", "D6"))
            case 10:
                circuit.append("CX", self.__translate_qubit_ids("D1", "D6", "D5", "GZ"))
            case _:
                raise ValueError(f"Invalid moment requested [moment={moment}, max=10]")

    SUPERDENSE_MOMENTS = range(11)

    def append_superdense_cycle(
        self, circuitry: Circuitry, moment: Optional[int] = None, prefix: str = "SDC"
    ):
        if moment is None:
            for moment in self.SUPERDENSE_MOMENTS:
                self.append_superdense_cycle(circuitry, moment, prefix)
                circuitry.append_tick()
            return

        match moment:
            # Initialization
            case 0:
                circuitry.append("RX", self.__translate_qubit_ids("RD", "GD", "BD"))
                circuitry.append(
                    "RZ",
                    self.__translate_qubit_ids(
                        "RZ", "GZ", "BZ", "RX", "GX", "BX", "d1", "d4"
                    ),
                )
            # Prepare Bell pairs
            case 1:
                circuitry.append(
                    "CX", self.__translate_qubit_ids("RD", "RZ", "GD", "GZ", "BD", "BZ")
                )
            # Perform extractions
            case 2:
                circuitry.append(
                    "ZCX",
                    self.__translate_qubit_ids("BZ", "D0", "GZ", "D2", "RZ", "D3"),
                )
            case 3:
                circuitry.append(
                    "ZCX",
                    self.__translate_qubit_ids(
                        "RZ", "D0", "BZ", "D2", "RD", "D4", "GZ", "D6"
                    ),
                )
            case 4:
                circuitry.append(
                    "ZCX",
                    self.__translate_qubit_ids(
                        "BD", "D1", "RZ", "D2", "GD", "D4", "GZ", "D5", "BZ", "D6"
                    ),
                )
            case 5:
                circuitry.append(
                    "XCZ",
                    self.__translate_qubit_ids(
                        "BD", "D1", "RZ", "D2", "GD", "D4", "GZ", "D5", "BZ", "D6"
                    ),
                )
            case 6:
                circuitry.append(
                    "XCZ",
                    self.__translate_qubit_ids(
                        "BZ", "D0", "GZ", "D2", "RZ", "D3", "RD", "D4"
                    ),
                )
            case 7:
                circuitry.append(
                    "ZCX",
                    self.__translate_qubit_ids("D0", "RZ", "D2", "BZ", "D6", "GZ"),
                )
                circuitry.append(
                    "CX", self.__translate_qubit_ids("RD", "RX", "GD", "GX", "BD", "BX")
                )
            # Contract Bell pairs and move the X component onto the X-ancillas
            case 8:
                circuitry.append(
                    "CX",
                    self.__translate_qubit_ids(
                        "D1", "d1", "D4", "d4", "RD", "RZ", "GD", "GZ", "BD", "BZ"
                    ),
                )
            case 9:
                circuitry.append(
                    "CX",
                    self.__translate_qubit_ids(
                        "d1", "D1", "d4", "D4", "RX", "RD", "GX", "GD", "BX", "BD"
                    ),
                )
            case 10:
                measured_x_ancilla = self.__translate_qubit_ids("RX", "GX", "BX")
                circuitry.append("MX", measured_x_ancilla)
                for xa, color in zip(measured_x_ancilla, ["R", "G", "B"]):
                    self.__available_qubits.record_measurement(f"{prefix}:X{color}", xa)
                measured_z_ancilla = self.__translate_qubit_ids("RZ", "GZ", "BZ")
                circuitry.append("MZ", measured_z_ancilla)
                for za, color in zip(measured_z_ancilla, ["R", "G", "B"]):
                    self.__available_qubits.record_measurement(f"{prefix}:Z{color}", za)
            case _:
                logger.warning(f"Nothing to do at requested moment [{moment}]")

    DOUBLECHECK_MOMENTS = range(16)

    def append_doublecheck(
        self,
        circuitry: Circuitry,
        moment: Optional[int] = None,
        prefix: str = "STN:CULT",
    ):
        if moment is None:
            for moment in self.DOUBLECHECK_MOMENTS:
                self.append_doublecheck(circuitry, moment, prefix)
                circuitry.append_tick()
            return

        match moment:
            case 0:
                circuitry.append(
                    f"{self.__injection_gate}",
                    self.__translate_qubit_ids("D0", "d4", "D6"),
                    tag=self.__injection_gate_tag,
                )
                circuitry.append(
                    f"{self.__inversion_gate}",
                    self.__translate_qubit_ids("d1", "D2", "D3", "D5"),
                    tag=self.__inversion_gate_tag,
                )
                circuitry.append(
                    "RX",
                    self.__translate_qubit_ids(
                        "RD", "BD", "RZ", "GZ", "D1", "BZ", "D4", "EX0", "EX1"
                    ),
                )
                circuitry.append("RZ", self.__translate_qubit_ids("RX", "BX"))
            case 1:
                circuitry.append(
                    "CX",
                    self.__translate_qubit_ids(
                        "D1",
                        "d1",
                        "BZ",
                        "D2",
                        "RZ",
                        "D3",
                        "D4",
                        "d4",
                        "GZ",
                        "D5",
                        "EX0",
                        "D6",
                    ),
                )
                circuitry.append(
                    "CX", self.__translate_qubit_ids("RD", "RX", "BD", "BX")
                )
            case 2:
                circuitry.append(
                    "CX", self.__translate_qubit_ids("D0", "BX", "RZ", "RD")
                )
            case 3:
                circuitry.append(
                    "CX", self.__translate_qubit_ids("D1", "BD", "D4", "RD")
                )
            case 4:
                circuitry.append(
                    "CX", self.__translate_qubit_ids("D6", "D1", "D2", "D4", "RZ", "D0")
                )
            case 5:
                circuitry.append(
                    "CX", self.__translate_qubit_ids("GZ", "D6", "D2", "RZ")
                )
            case 6:
                circuitry.append("CX", self.__translate_qubit_ids("GZ", "D2"))
            case 7:
                circuitry.append("MX", self.__translate_qubit_ids("GZ"))
                self.__available_qubits.record_measurement(
                    f"{prefix}:CC", *self.__translate_qubit_ids("GZ")
                )
            case 8:
                circuitry.append("RX", self.__translate_qubit_ids("GZ"))
            case 9:
                circuitry.append("CX", self.__translate_qubit_ids("GZ", "D2"))
            case 10:
                circuitry.append(
                    "CX", self.__translate_qubit_ids("GZ", "D6", "D2", "RZ")
                )
            case 11:
                circuitry.append(
                    "CX", self.__translate_qubit_ids("D6", "D1", "D2", "D4", "RZ", "D0")
                )
            case 12:
                circuitry.append(
                    "CX", self.__translate_qubit_ids("D1", "BD", "D4", "RD")
                )
            case 13:
                circuitry.append(
                    "CX", self.__translate_qubit_ids("BD", "BX", "RZ", "RD")
                )
            case 14:
                circuitry.append(
                    "CX",
                    self.__translate_qubit_ids(
                        "D1",
                        "d1",
                        "BZ",
                        "D2",
                        "RZ",
                        "D3",
                        "D4",
                        "d4",
                        "GZ",
                        "D5",
                        "EX0",
                        "D6",
                        "EX1",
                        "BD",
                        "D0",
                        "BX",
                        "RD",
                        "RX",
                    ),
                )
            case 15:
                labels = ["RZ", "GZ", "D1", "BZ", "D4", "EX0", "EX1"]
                measured_ancilla = self.__translate_qubit_ids(*labels)
                circuitry.append("MX", measured_ancilla)
                for label, xa in zip(labels, measured_ancilla):
                    self.__available_qubits.record_measurement(f"{prefix}:{label}", xa)

                measured_ancilla = self.__translate_qubit_ids("RX", "BX")
                circuitry.append("MZ", measured_ancilla)
                for index, za in enumerate(measured_ancilla):
                    self.__available_qubits.record_measurement(f"{prefix}:Z{index}", za)

                circuitry.append(
                    f"{self.__inversion_gate}",
                    self.__translate_qubit_ids("D0", "d4", "D6"),
                    tag=self.__inversion_gate_tag,
                )
                circuitry.append(
                    f"{self.__injection_gate}",
                    self.__translate_qubit_ids("d1", "D2", "D3", "D5"),
                    tag=self.__injection_gate_tag,
                )
            case _:
                raise ValueError(f"Invalid moment requested [moment={moment}, max=19]")

    NOISELESS_MEASUREMENT_MOMENTS = range(6)

    def append_noiseless_measurement(
        self,
        circuitry: Circuitry,
        moment: Optional[int] = None,
        prefix: str = "STN:NOISELESS",
        compact: bool = True,
    ):
        if compact:
            self.__append_noiseless_compact_measurement(circuitry, moment, prefix)
        else:
            self.__append_noiseless_diffuse_measurement(circuitry, moment, prefix)

    def __append_noiseless_compact_measurement(
        self,
        circuitry: Circuitry,
        moment: Optional[int] = None,
        prefix: str = "STN:NOISELESS",
    ):
        if moment is None:
            for moment in self.NOISELESS_MEASUREMENT_MOMENTS:
                self.__append_noiseless_compact_measurement(circuitry, moment, prefix)
                circuitry.append_tick(tag=NOISELESS)
        else:
            injection_tag = NOISELESS
            if self.__injection_gate_tag != "":
                injection_tag += "," + self.__injection_gate_tag
            inversion_tag = NOISELESS
            if self.__inversion_gate_tag != "":
                inversion_tag += "," + self.__inversion_gate_tag
            match moment:
                case 0:
                    circuitry.append(
                        f"{self.__injection_gate}",
                        self.__translate_qubit_ids("D0", "D4", "D6"),
                        tag=injection_tag,
                    )
                    circuitry.append(
                        f"{self.__inversion_gate}",
                        self.__translate_qubit_ids("D1", "D2", "D3", "D5"),
                        tag=inversion_tag,
                    )
                    circuitry.append(
                        "RX", self.__translate_qubit_ids("RZ", "GZ"), tag=NOISELESS
                    )
                case 1:
                    circuitry.append(
                        "CX",
                        self.__translate_qubit_ids(
                            "GZ", "D5", "D6", "D1", "D2", "D4", "RZ", "D3"
                        ),
                        tag=NOISELESS,
                    )
                case 2:
                    circuitry.append(
                        "CX",
                        self.__translate_qubit_ids("GZ", "D6", "RZ", "D0"),
                        tag=NOISELESS,
                    )
                case 3:
                    circuitry.append(
                        "CX", self.__translate_qubit_ids("D2", "RZ"), tag=NOISELESS
                    )
                case 4:
                    circuitry.append(
                        "CX", self.__translate_qubit_ids("GZ", "D2"), tag=NOISELESS
                    )
                case 5:
                    circuitry.append(
                        "MX", self.__translate_qubit_ids("GZ"), tag=NOISELESS
                    )
                    self.__available_qubits.record_measurement(
                        f"{prefix}:CC", *self.__translate_qubit_ids("GZ")
                    )

    def __append_noiseless_diffuse_measurement(
        self,
        circuitry: Circuitry,
        moment: Optional[int] = None,
        prefix: str = "STN:NOISELESS",
    ):
        if moment is None:
            for moment in self.NOISELESS_MEASUREMENT_MOMENTS:
                self.__append_noiseless_diffuse_measurement(circuitry, moment, prefix)
                circuitry.append_tick(tag=NOISELESS)
        else:
            injection_tag = NOISELESS
            if self.__injection_gate_tag != "":
                injection_tag += "," + self.__injection_gate_tag
            inversion_tag = NOISELESS
            if self.__inversion_gate_tag != "":
                inversion_tag += "," + self.__inversion_gate_tag
            match moment:
                case 0:
                    circuitry.append(
                        f"{self.__injection_gate}",
                        self.__translate_qubit_ids("D0", "d4", "D6"),
                        tag=injection_tag,
                    )
                    circuitry.append(
                        f"{self.__inversion_gate}",
                        self.__translate_qubit_ids("d1", "D2", "D3", "D5"),
                        tag=inversion_tag,
                    )
                    circuitry.append(
                        "RX",
                        self.__translate_qubit_ids("RZ", "GZ", "D1", "D4"),
                        tag=NOISELESS,
                    )
                case 1:
                    circuitry.append(
                        "CX",
                        self.__translate_qubit_ids(
                            "D1", "d1", "RZ", "D3", "D4", "d4", "GZ", "D5"
                        ),
                        tag=NOISELESS,
                    )
                case 2:
                    circuitry.append(
                        "CX",
                        self.__translate_qubit_ids("D6", "D1", "D2", "D4", "RZ", "D0"),
                        tag=NOISELESS,
                    )
                case 3:
                    circuitry.append(
                        "CX",
                        self.__translate_qubit_ids("GZ", "D6", "D2", "RZ"),
                        tag=NOISELESS,
                    )
                case 4:
                    circuitry.append(
                        "CX", self.__translate_qubit_ids("GZ", "D2"), tag=NOISELESS
                    )
                case 5:
                    circuitry.append(
                        "MX", self.__translate_qubit_ids("GZ"), tag=NOISELESS
                    )
                    self.__available_qubits.record_measurement(
                        f"{prefix}:CC", *self.__translate_qubit_ids("GZ")
                    )

    TELEPORTATION_ROUND_ONE_MOMENTS = range(11)

    def append_teleportation_round_one(
        self,
        circuitry: Circuitry,
        moment: Optional[int] = None,
        prefix: str = "STN:TPT0",
    ):
        if moment is None:
            for moment in self.TELEPORTATION_ROUND_ONE_MOMENTS:
                self.append_teleportation_round_one(circuitry, moment, prefix)
                circuitry.append_tick()
        else:
            match moment:
                # Initialization
                case 0:
                    circuitry.append("RX", self.__translate_qubit_ids("RD", "GD", "BD"))
                    circuitry.append(
                        "RZ",
                        self.__translate_qubit_ids(
                            "RZ", "GZ", "RX", "GX", "BZ", "D1", "D4"
                        ),
                    )
                # Prepare Bell pairs
                case 1:
                    circuitry.append(
                        "CX",
                        self.__translate_qubit_ids(
                            "d4", "D4", "RD", "RZ", "GD", "GZ", "BD", "BZ"
                        ),
                    )
                # Perform extractions
                case 2:
                    circuitry.append(
                        "ZCX",
                        self.__translate_qubit_ids("d1", "D1", "RZ", "D2", "GZ", "D5"),
                    )
                    circuitry.append("CX", self.__translate_qubit_ids("D4", "d4"))
                case 3:
                    circuitry.append(
                        "ZCX",
                        self.__translate_qubit_ids("RZ", "D0", "GD", "D4", "GZ", "D6"),
                    )
                case 4:
                    circuitry.append(
                        "ZCX",
                        self.__translate_qubit_ids("GZ", "D2", "RZ", "D3", "RD", "D4"),
                    )
                case 5:
                    circuitry.append(
                        "XCZ",
                        self.__translate_qubit_ids(
                            "BZ", "D0", "BD", "D1", "GZ", "D2", "RZ", "D3", "RD", "D4"
                        ),
                    )
                case 6:
                    circuitry.append(
                        "XCZ",
                        self.__translate_qubit_ids(
                            "RZ", "D2", "GD", "D4", "GZ", "D5", "BZ", "D6", "D1", "d1"
                        ),
                    )
                case 7:
                    circuitry.append(
                        "ZCX",
                        self.__translate_qubit_ids("D0", "RZ", "D2", "BZ", "D6", "GZ"),
                    )
                    circuitry.append(
                        "CX",
                        self.__translate_qubit_ids("RD", "RX", "GD", "GX", "BD", "D1"),
                    )
                # Contract Bell pairs and move the X component onto the X-ancillas
                case 8:
                    circuitry.append(
                        "CX",
                        self.__translate_qubit_ids(
                            "D4", "d4", "RD", "RZ", "GD", "GZ", "BD", "BZ"
                        ),
                    )
                case 9:
                    circuitry.append(
                        "CX",
                        self.__translate_qubit_ids(
                            "d4", "D4", "RX", "RD", "GX", "GD", "D1", "BD"
                        ),
                    )
                case 10:
                    measured_x_ancilla = self.__translate_qubit_ids("RX", "GX", "D1")
                    circuitry.append("MX", measured_x_ancilla)
                    for xa, color in zip(measured_x_ancilla, ["R", "G", "B"]):
                        self.__available_qubits.record_measurement(
                            f"{prefix}:X{color}", xa
                        )
                    measured_z_ancilla = self.__translate_qubit_ids("RZ", "GZ", "BZ")
                    circuitry.append("MZ", measured_z_ancilla)
                    for za, color in zip(measured_z_ancilla, ["R", "G", "B"]):
                        self.__available_qubits.record_measurement(
                            f"{prefix}:Z{color}", za
                        )
                case _:
                    logger.warning(f"Nothing to do at requested moment [{moment}]")

    TELEPORTATION_ROUND_TWO_MOMENTS = range(9)

    def append_teleportation_round_two(
        self,
        circuitry: Circuitry,
        moment: Optional[int] = None,
        prefix: str = "STN:TPT1",
    ):
        if moment is None:
            for moment in self.TELEPORTATION_ROUND_TWO_MOMENTS:
                self.append_teleportation_round_two(circuitry, moment, prefix)
                circuitry.append_tick()
        else:
            match moment:
                # Initialization
                case 0:
                    circuitry.append("RX", self.__translate_qubit_ids("RD", "GD", "BD"))
                    circuitry.append(
                        "RZ",
                        self.__translate_qubit_ids(
                            "RZ", "GZ", "BZ", "RX", "GX", "D1", "D4"
                        ),
                    )
                # Prepare Bell pairs
                case 1:
                    circuitry.append(
                        "CX",
                        self.__translate_qubit_ids(
                            "d4", "D4", "RD", "RZ", "GD", "GZ", "BD", "BZ"
                        ),
                    )
                # Perform extractions
                case 2:
                    circuitry.append(
                        "ZCX",
                        self.__translate_qubit_ids("d1", "D1"),
                    )
                    circuitry.append("CX", self.__translate_qubit_ids("D4", "d4"))
                case 3:
                    circuitry.append(
                        "XCZ",
                        self.__translate_qubit_ids(
                            "BZ", "D0", "BD", "D1", "GZ", "D5", "RZ", "D2", "RD", "D4"
                        ),
                    )
                case 4:
                    circuitry.append(
                        "XCZ",
                        self.__translate_qubit_ids(
                            "RZ", "D3", "GD", "D4", "GZ", "D2", "BZ", "D6", "D1", "d1"
                        ),
                    )
                case 5:
                    circuitry.append(
                        "ZCX",
                        self.__translate_qubit_ids(
                            "D0", "RZ", "D2", "BZ", "D6", "GZ", "BD", "D1"
                        ),
                    )
                    circuitry.append(
                        "CX",
                        self.__translate_qubit_ids("RD", "RX", "GD", "GX"),
                    )
                # Contract Bell pairs and move the X component onto the X-ancillas
                case 6:
                    circuitry.append(
                        "CX",
                        self.__translate_qubit_ids(
                            "D4", "d4", "RD", "RZ", "GD", "GZ", "BD", "BZ"
                        ),
                    )
                case 7:
                    circuitry.append(
                        "CX",
                        self.__translate_qubit_ids(
                            "D1", "BD", "d4", "D4", "RX", "RD", "GX", "GD"
                        ),
                    )
                case 8:
                    measured_x_ancilla = self.__translate_qubit_ids("RX", "GX", "D1")
                    circuitry.append("MX", measured_x_ancilla)
                    for xa, color in zip(measured_x_ancilla, ["R", "G", "B"]):
                        self.__available_qubits.record_measurement(
                            f"{prefix}:X{color}", xa
                        )
                    measured_z_ancilla = self.__translate_qubit_ids("RZ", "GZ", "BZ")
                    circuitry.append("MZ", measured_z_ancilla)
                    for za, color in zip(measured_z_ancilla, ["R", "G", "B"]):
                        self.__available_qubits.record_measurement(
                            f"{prefix}:Z{color}", za
                        )
                case _:
                    logger.warning(f"Nothing to do at requested moment [{moment}]")

    DESTRUCTION_MOMENTS = range(6)

    def append_destruction(
        self, circuit: Circuitry, moment: Optional[int] = None, prefix: str = "DST"
    ):
        if moment is None:
            for moment in self.DESTRUCTION_MOMENTS:
                self.append_destruction(circuit, moment, prefix)
                circuit.append_tick()
            return

        match moment:
            case 0:
                circuit.append(
                    "RZ",
                    self.__translate_qubit_ids(
                        "BZ", "D1", "GZ", "RZ", "D4", "GX", "EX0"
                    ),
                )
            case 2:
                circuit.append(
                    "ZCX",
                    self.__translate_qubit_ids(
                        "D0",
                        "BZ",
                        "d1",
                        "D1",
                        "D2",
                        "GZ",
                        "D3",
                        "RZ",
                        "d4",
                        "D4",
                        "D5",
                        "GX",
                        "D6",
                        "EX0",
                    ),
                )
            case 4:
                circuit.append(
                    "XCZ",
                    self.__translate_qubit_ids(
                        "D0",
                        "BZ",
                        "d1",
                        "D1",
                        "D2",
                        "GZ",
                        "D3",
                        "RZ",
                        "d4",
                        "D4",
                        "D5",
                        "GX",
                        "D6",
                        "EX0",
                    ),
                )
            case 5:
                measured_data_qubits = self.__translate_qubit_ids(
                    "BZ", "D1", "GZ", "RZ", "D4", "GX", "EX0"
                )
                circuit.append("MX", measured_data_qubits)
                for index, qd in enumerate(measured_data_qubits):
                    self.__available_qubits.record_measurement(f"{prefix}:X{index}", qd)

    def annotate_stabilizers(
        self, circuitry: Circuitry, style: str = "COMPACT", noiseless: bool = True
    ):
        tag = NOISELESS if noiseless else ""
        for stabilizer, pauli in self.pauli_stabilizers(style).items():
            circuitry.append("MPP", stim.PauliString(pauli), tag=tag)
            self.__available_qubits.record_measurement(f"STN:{stabilizer}")
            circuitry.append_tick(tag=tag)

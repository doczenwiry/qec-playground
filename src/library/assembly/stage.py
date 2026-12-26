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

import re
from collections.abc import Mapping
from dataclasses import dataclass
from importlib.resources.abc import Traversable
from pathlib import Path

import stim

Coordinates = tuple[float, ...]

_COORDINATES = re.compile(r"QUBIT_COORDS\((.*)\) (\d+)")
_LOCATOR = re.compile(r"I\[(\w+)] (\d+)")
_POLYGON = re.compile(r"#!pragma POLYGON\((.*?)\) ([\d ]+)")


@dataclass(frozen=True)
class Polygon:
    """Describes a polygon on the circuit. A color along with its vertices."""

    color: tuple[float, ...]
    vertices: tuple[Coordinates, ...]


@dataclass(frozen=True)
class Locators:
    """Describes where some relevant qubits reside at a given point in the circuit."""

    qubits: Mapping[str, Coordinates]
    polygons: tuple[Polygon, ...]


@dataclass(frozen=True)
class Stage:
    """Describes a self-contained circuit with locators for its beginning and its end.

    `circuit` is the core logic of the stage without its locators: the `QUBIT_COORDS` and one `TICK` per moment.
    `labels` are the tags of its measurements, in the order they are measured.
    """

    name: str
    circuit: stim.Circuit
    start: Locators
    final: Locators
    labels: tuple[str, ...]

    @staticmethod
    def load(path: Path | Traversable) -> "Stage":
        """Constructs a Stage from the contents of a stim file.

        :param path: location of the stim file (path or entry of a package in importlib.resources)
        :return: the constructed Stage
        """
        try:
            header, start, moments, final = _split_constituents(path.read_text())
            circuit = stim.Circuit(
                "\n".join(
                    header + [line for moment in moments for line in [*moment, "TICK"]]
                )
            )
            where = {}
            for line in header:
                if not (match := _COORDINATES.fullmatch(line)):
                    raise ValueError(f"not a qubit declaration: {line}")
                if int(match[2]) in where:
                    raise ValueError(f"qubit {match[2]} is declared twice")
                where[int(match[2])] = _coordinates(match[1])
            if len(set(where.values())) < len(where):
                raise ValueError("two qubits have the same coordinates")
            return Stage(
                name=path.name,
                circuit=circuit,
                start=_qubit_locators(start, where),
                final=_qubit_locators(final, where),
                labels=_measurement_tags(circuit),
            )
        except ValueError as error:
            raise ValueError(f"{path.name}: {error}") from error


def _coordinates(text: str) -> Coordinates:
    return tuple(float(number) for number in text.split(","))


def _split_constituents(
    text: str,
) -> tuple[list[str], list[str], list[list[str]], list[str]]:
    """Separates the text of a stim circuit into its constituents.

    - header: all the QUBIT_COORDS at the beginning
    - start and final: the locators of the relevant qubits (if any)
    - moments: all the operations forming the core logic of the circuit itself
    """
    header: list[str] = []
    layers: list[list[str]] = []
    tags: list[str] = []  # the tag of the TICK closing each layer, empty if it has none
    content: list[str] = []
    for line in text.splitlines():
        if line.startswith("REPEAT"):
            raise ValueError(f"a stage file has no REPEAT block: {line}")
        elif line.startswith("QUBIT_COORDS"):
            header.append(line)
        elif line == "TICK" or line.startswith("TICK["):
            layers.append(content)
            tags.append(line.removeprefix("TICK").strip("[]"))
            content = []
        else:
            content.append(line)

    if content:
        raise ValueError("a stage file must end with a TICK")

    if len(layers) < 3:
        raise ValueError(
            "a stage file must have at least a start, a moment and a final layer."
        )

    if tags != ["start"] + [""] * (len(layers) - 3) + ["final", ""]:
        raise ValueError(
            "a stage file has TICK[start] after its start layer and TICK[final] "
            "before its final layer."
        )

    start, *moments, final = layers
    for line in (line for moment in moments for line in moment):
        if line.startswith(("I[", "#!pragma")):
            raise ValueError(
                f"a locator is before TICK[start] or after TICK[final]: {line}"
            )
    return header, start, moments, final


def _position(where: dict[int, Coordinates], qubit: int) -> Coordinates:
    if qubit not in where:
        raise ValueError(f"a locator uses the undeclared qubit {qubit}")
    return where[qubit]


def _qubit_locators(layer: list[str], where: dict[int, Coordinates]) -> Locators:
    """The locators of the start or the final layer of a file, which holds nothing else."""
    qubits: dict[str, Coordinates] = {}
    polygons: list[Polygon] = []
    for line in layer:
        if match := _LOCATOR.fullmatch(line):
            if match[1] in qubits:
                raise ValueError(f"the data qubit {match[1]} is located twice")
            qubits[match[1]] = _position(where, int(match[2]))
        elif match := _POLYGON.fullmatch(line):
            vertices = tuple(_position(where, int(i)) for i in match[2].split())
            polygons.append(Polygon(_coordinates(match[1]), vertices))
        else:
            raise ValueError(f"not a locator, in a layer of locators: {line}")
    return Locators(qubits, tuple(polygons))


def _measurement_tags(circuit: stim.Circuit) -> tuple[str, ...]:
    """The tags of the measurements of the stage."""
    labels = []
    for instruction in circuit:
        if instruction.name == "MPP":
            raise ValueError(f"a stage file has no MPP: {instruction}")
        if stim.gate_data(instruction.name).produces_measurements:
            if not instruction.tag or len(instruction.targets_copy()) != 1:
                raise ValueError(
                    f"a measurement has a tag and one qubit: {instruction}"
                )
            labels.append(instruction.tag)
    for label in labels:
        if labels.count(label) > 1:
            raise ValueError(f"the measurement label {label} is used twice")
    return tuple(labels)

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
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import NamedTuple

import stim

from library.assembly.compatibility import check_compatibility
from library.assembly.stage import Coordinates, Locators, Stage

_DIGITS = 9
_CRUMBLE = "https://algassert.com/crumble.html#circuit="


class Assembler:
    """Concatenates the stages of stim files, checking that each one can follow the one before.

    The stages are taken in order, each under a prefix that goes in front of the labels of its
    measurements. A stage is moved by the translation that puts its start where the previous
    final is (see `compatibility.py`), and the qubits of all the stages are identified by their
    coordinates, so a qubit at the same place in two stages is the same qubit.
    """

    @staticmethod
    def assemble_circuit(
        files: dict[str, Path | Traversable],
        keep_locators: bool = False,
        tag_measurements: bool = False,
    ) -> tuple[stim.Circuit, dict[str, int]]:
        """The circuit of the stages in files, one after the other, and its measurements.

        The measurements are a dict from the label of each measurement, `prefix:tag`, to its
        position in the measurement record of the circuit. The measurement instructions are tagged
        with their label, and the other instructions keep the tags they have in their stage file.

        With `keep_locators`, the circuit keeps the `I` gates of the locators. The final locators
        of a stage and the start locators of the next are the same, since the stages are checked
        to be compatible, so they make a single layer: it follows `TICK[final]` and is closed by
        the `TICK[start]` of the next stage. The first stage also has a layer of start locators
        before its `TICK[start]`, and the last a layer of final locators, closed by a plain tick.
        The polygons are comments, which a stim circuit cannot hold: see `assemble_crumble`.

        :param files: the stim file of each stage, by prefix, in the order of the stages
        :param keep_locators: whether the stages keep their `I` gates and their marked ticks
        :param tag_measurements: whether the measurement instructions are tagged with their
            label. Without it they carry no tag, which lets the circuit be compared with one that
            does not label its measurements; the returned dict is the same either way.
        :return: the circuit and the position of each labelled measurement in its record
        :raises ValueError: if there is no file, a file is not a stage, a prefix is empty, or a
            stage cannot follow the previous one
        """
        return _assemble(_chain(files), keep_locators, tag_measurements)

    @staticmethod
    def assemble_crumble(
        files: dict[str, Path | Traversable], keep_locators: bool = False
    ) -> str:
        """The URL that opens the circuit of the stages in files in Crumble.

        With `keep_locators`, the `I` gates are kept as in `assemble_circuit`, and so are the
        polygons of the locators, which only the URL can carry. They are in the same layers as
        the `I` gates, and a layer shared by two stages has its polygons once.

        :param files: the stim file of each stage, by prefix, in the order of the stages
        :param keep_locators: whether the stages keep their `I` gates, marked ticks and polygons
        :raises ValueError: for the same reasons as `assemble_circuit`
        """
        parts = _chain(files)
        lines = str(_assemble(parts, keep_locators, True)[0]).splitlines()
        if keep_locators:
            lines = _with_polygons(parts, lines)
        # Crumble reads `S_DAG[tag]` as `S DAG` and refuses it, so the tag stays out of the URL.
        lines = [re.sub(r"^S_DAG\[[^]]*]", "S_DAG", line) for line in lines]
        return _CRUMBLE + ";".join(lines).replace(" ", "_")


class _Part(NamedTuple):
    """A stage of an assembly: with its prefix and the translation that puts it in place."""

    stage: Stage
    prefix: str
    translation: Coordinates


def _chain(files: dict[str, Path | Traversable]) -> list[_Part]:
    """The stages of the files, each checked to follow the one before it."""
    if not files:
        raise ValueError("there is no stage to assemble")

    parts: list[_Part] = []
    for prefix, path in files.items():
        if not prefix:
            raise ValueError("the prefix of a stage cannot be empty")

        stage = Stage.load(path)
        translation: Coordinates = ()
        if parts:
            previous = parts[-1]
            result = check_compatibility(previous.stage, stage)
            if not result.compatible:
                raise ValueError(
                    f"{stage.name} cannot follow {previous.stage.name}: "
                    + "; ".join(result.mismatches)
                )
            # The translation of the result is relative to the previous stage, which has moved.
            translation = _add(previous.translation, result.translation or ())
        parts.append(_Part(stage, prefix, translation))
    return parts


def _layout(
    parts: list[_Part],
) -> tuple[list[dict[int, Coordinates]], dict[Coordinates, int]]:
    """Where the qubits of each stage are once moved, and the number of each position."""
    moved = [
        {
            qubit: _moved(coordinates, part.translation)
            for qubit, coordinates in part.stage.circuit.get_final_qubit_coordinates().items()
        }
        for part in parts
    ]
    positions = sorted({c for where in moved for c in where.values()})
    return moved, {position: number for number, position in enumerate(positions)}


def _assemble(
    parts: list[_Part], keep_locators: bool, tag_measurements: bool
) -> tuple[stim.Circuit, dict[str, int]]:
    moved, index = _layout(parts)
    circuit = stim.Circuit()
    measurements: dict[str, int] = {}
    for coordinates, number in index.items():
        circuit.append("QUBIT_COORDS", [number], list(coordinates))

    for number, ((stage, prefix, translation), where) in enumerate(zip(parts, moved)):
        mapping = {qubit: index[coordinates] for qubit, coordinates in where.items()}
        if keep_locators:
            if (
                number == 0
            ):  # later stages start with the final locators of the one before
                _append_locators(circuit, stage.start, translation, index)
            circuit.append("TICK", [], [], tag="start")
        instructions = [i for i in stage.circuit if i.name != "QUBIT_COORDS"]
        for position, instruction in enumerate(instructions):
            tag = instruction.tag
            if stim.gate_data(instruction.name).produces_measurements:
                label = f"{prefix}:{tag}"
                measurements[label] = circuit.num_measurements
                tag = label if tag_measurements else ""
            elif keep_locators and position == len(instructions) - 1:
                tag = "final"  # the last instruction of a stage is its closing tick
            circuit.append(
                instruction.name,
                [_target(target, mapping) for target in instruction.targets_copy()],
                instruction.gate_args_copy(),
                tag=tag,
            )
        if keep_locators:
            _append_locators(circuit, stage.final, translation, index)
            if number == len(parts) - 1:  # otherwise the next stage closes the layer
                circuit.append("TICK", [], [])
    return circuit, measurements


def _with_polygons(parts: list[_Part], lines: list[str]) -> list[str]:
    """The lines of the circuit with the polygons of its layers of locators added."""
    _, index = _layout(parts)
    result: list[str] = []
    started = 0  # the number of stages whose start has been read
    finished = 0  # the number of stages whose final has been read
    for line in lines:
        if line == "TICK[start]":
            if started == 0:
                stage, _, translation = parts[0]
                result += _polygons(stage.start, translation, index)
            else:  # the layer is the final locators of the stage before
                stage, _, translation = parts[started - 1]
                result += _polygons(stage.final, translation, index)
            started += 1
        elif line == "TICK" and finished == len(
            parts
        ):  # closes the last final locators
            stage, _, translation = parts[-1]
            result += _polygons(stage.final, translation, index)
        result.append(line)
        finished += line == "TICK[final]"
    return result


def _add(first: Coordinates, second: Coordinates) -> Coordinates:
    """The sum of two translations, where an empty one is no translation."""
    if not first or not second:
        return first or second
    return tuple(a + b for a, b in zip(first, second, strict=True))


def _moved(coordinates: list[float], translation: Coordinates) -> Coordinates:
    shift = translation or (0.0,) * len(coordinates)
    return tuple(
        round(value + by, _DIGITS) + 0.0
        for value, by in zip(coordinates, shift, strict=True)
    )


def _target(target: stim.GateTarget, mapping: dict[int, int]):
    """The target of an instruction of a stage, on the qubits of the assembled circuit."""
    if target.is_qubit_target:
        return mapping[target.value]
    if target.is_inverted_result_target:
        return stim.target_inv(mapping[target.value])
    raise ValueError(f"a stage has no target like {target}")


def _append_locators(
    circuit: stim.Circuit,
    locators: Locators,
    translation: Coordinates,
    index: dict[Coordinates, int],
) -> None:
    for name, coordinates in locators.qubits.items():
        circuit.append(
            "I", [index[_moved(list(coordinates), translation)]], [], tag=name
        )


def _polygons(
    locators: Locators, translation: Coordinates, index: dict[Coordinates, int]
) -> list[str]:
    """The polygons as Crumble reads them, on the numbers of the qubits of the circuit."""
    return [
        f"POLYGON({','.join(f'{value:g}' for value in polygon.color)}) "
        + " ".join(
            str(index[_moved(list(vertex), translation)]) for vertex in polygon.vertices
        )
        for polygon in locators.polygons
    ]

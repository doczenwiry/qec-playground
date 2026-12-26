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
from importlib.resources import files

import pytest
import stim

from library.assembly.assembler import Assembler
from library.assembly.stage import Stage

DIRECTORY = files("library.assembly.steane_code")
NAMES = sorted(
    entry.name for entry in DIRECTORY.iterdir() if entry.name.endswith(".stim")
)
STAGES = {name: Stage.load(DIRECTORY / name) for name in NAMES}
INJECTION, SUPERDENSE, DOUBLECHECK, ROUND_ONE, ROUND_TWO, DESTRUCTION = NAMES
# the names are prefixed with the index of their stage, which sorts them in order
# the layers of locators: the start of the first stage, then the final of each stage, which is
# also the start of the next
LAYERS = [STAGES[INJECTION].start] + [stage.final for stage in STAGES.values()]
PREFIXES = ("INJ", "SDC0", "STN:CULT", "STN:TPT0", "STN:TPT1", "STN:TPT2")


def circuit_of(files, keep_locators=False, tag_measurements=False) -> stim.Circuit:
    """The assembled circuit alone, which is what most tests look at."""
    return Assembler.assemble_circuit(files, keep_locators, tag_measurements)[0]


def files_of(names=NAMES, prefixes=PREFIXES):
    """The files of stages by prefix, as the assembler takes them."""
    return {prefix: DIRECTORY / name for name, prefix in zip(names, prefixes)}


def shifted(name: str, dx: float, dy: float, tmp_path):
    """A copy of the file of a stage with its qubits moved by (dx, dy)."""

    def move(match: re.Match) -> str:
        x, y = (float(number) for number in match[1].split(","))
        return f"QUBIT_COORDS({x + dx}, {y + dy}) {match[2]}"

    path = tmp_path / name
    path.write_text(
        re.sub(r"QUBIT_COORDS\((.*)\) (\d+)", move, (DIRECTORY / name).read_text())
    )
    return path


def moments(circuit: stim.Circuit) -> list[list]:
    """The operations of every moment as (gate, coordinates), the order within a moment dropped."""
    where = circuit.get_final_qubit_coordinates()
    result: list[list] = [[]]
    for instruction in circuit:
        if instruction.name == "TICK":
            result.append([])
        elif instruction.name != "QUBIT_COORDS":
            targets = [tuple(where[t.value]) for t in instruction.targets_copy()]
            width = 2 if stim.gate_data(instruction.name).is_two_qubit_gate else 1
            result[-1] += [
                (instruction.name, tuple(targets[i : i + width]))
                for i in range(0, len(targets), width)
            ]
    return [sorted(moment) for moment in result[:-1]]  # the circuit ends with a tick


def labels(circuit: stim.Circuit) -> list[str]:
    """The tag of each measurement of a circuit, in the order of the measurement record."""
    return [
        instruction.tag
        for instruction in circuit
        if stim.gate_data(instruction.name).produces_measurements
    ]


def test_the_six_stages_make_one_circuit_with_their_qubits_moments_and_measurements():
    circuit = circuit_of(files_of())
    assert isinstance(circuit, stim.Circuit)
    assert circuit.num_qubits == 20
    assert circuit.num_ticks == sum(s.circuit.num_ticks for s in STAGES.values())
    assert circuit.num_measurements == sum(len(s.labels) for s in STAGES.values())
    tagged = circuit_of(files_of(), tag_measurements=True)
    assert len(labels(tagged)) == tagged.num_measurements


def test_the_assembled_moments_are_the_moments_of_the_stages_one_after_the_other():
    circuit = circuit_of(files_of())
    expected = [
        moment for stage in STAGES.values() for moment in moments(stage.circuit)
    ]
    assert moments(circuit) == expected


def test_the_assembled_circuit_holds_no_locator():
    circuit = circuit_of(files_of())
    assert all(instruction.name != "I" for instruction in circuit)
    assert all(i.tag == "" for i in circuit if i.name == "TICK")


def test_measurements_are_labelled_by_prefix_and_tag_at_their_place_in_the_record():
    circuit, measurements = Assembler.assemble_circuit(
        files_of(), tag_measurements=True
    )
    tags = labels(circuit)
    assert tags == [
        f"{prefix}:{label}"
        for stage, prefix in zip(STAGES.values(), PREFIXES)
        for label in stage.labels
    ]
    assert len(set(tags)) == len(tags)
    assert measurements["SDC0:XB"] == 0
    assert measurements["STN:CULT:X1"] == 6
    assert measurements["STN:TPT2:X6"] == 34


def test_the_measurements_are_the_position_of_each_label_in_the_record():
    circuit, measurements = Assembler.assemble_circuit(
        files_of(), tag_measurements=True
    )
    assert len(measurements) == circuit.num_measurements
    assert list(measurements.values()) == list(range(circuit.num_measurements))
    assert all(
        labels(circuit)[position] == label for label, position in measurements.items()
    )


def test_measurements_are_left_untagged_unless_asked_and_nothing_else_changes():
    bare, bare_measurements = Assembler.assemble_circuit(files_of())
    tagged, measurements = Assembler.assemble_circuit(files_of(), tag_measurements=True)
    assert bare_measurements == measurements
    assert set(labels(bare)) == {""}
    assert moments(bare) == moments(tagged)
    # the tags are all there is to tell the two apart
    # (stim fuses neighbouring measurements once they no longer differ by their tag)
    assert bare == stim.Circuit(re.sub(r"(M|MX|MR|MRX)\[[^]]*]", r"\1", str(tagged)))
    # the other tags are kept
    assert {i.tag for i in bare if i.name in ("S", "S_DAG")} == {
        "proxy:T",
        "proxy:T_DAG",
    }


def test_keeping_the_locators_does_not_change_the_measurements():
    _, plain = Assembler.assemble_circuit(files_of())
    _, kept = Assembler.assemble_circuit(files_of(), keep_locators=True)
    assert kept == plain


def test_the_other_tags_are_left_as_they_are():
    circuit = circuit_of(files_of())
    tags = {i.tag for i in circuit if i.name in ("S", "S_DAG")}
    assert tags == {"proxy:T", "proxy:T_DAG"}


def test_a_stage_alone_can_be_assembled_even_if_it_enters_data_qubits():
    circuit = circuit_of(files_of(NAMES[1:2], PREFIXES[1:2]))
    assert moments(circuit) == moments(STAGES[SUPERDENSE].circuit)


def test_a_file_that_cannot_follow_the_one_before_it_is_refused_by_its_name():
    files = files_of([INJECTION, DOUBLECHECK], PREFIXES[:2])
    with pytest.raises(
        ValueError, match=r"doublecheck.* cannot follow .*injection.*D1"
    ):
        circuit_of(files)


def test_a_file_that_is_not_a_stage_is_refused_by_its_name(tmp_path):
    path = tmp_path / "broken.stim"
    path.write_text("QUBIT_COORDS(0, 0) 0\nR 0\n")
    with pytest.raises(ValueError, match="broken.stim"):
        Assembler.assemble_circuit({"BRK": path})


def test_a_prefix_cannot_be_empty():
    with pytest.raises(ValueError, match="empty"):
        circuit_of(files_of(NAMES[:2], ("INJ", "")))


@pytest.mark.parametrize(
    "assemble", [Assembler.assemble_circuit, Assembler.assemble_crumble]
)
def test_nothing_to_assemble_is_refused(assemble):
    with pytest.raises(ValueError, match="no stage"):
        assemble({})


def test_a_stage_moved_as_a_whole_is_moved_back_onto_the_qubits_of_the_previous_one(
    tmp_path,
):
    reference = circuit_of(files_of(NAMES[1:3], PREFIXES[1:3]))
    moved = shifted(DOUBLECHECK, 10.0, 5.0, tmp_path)
    files = {"SDC0": DIRECTORY / SUPERDENSE, "STN:CULT": moved}
    assert circuit_of(files) == reference


def test_the_translation_of_each_stage_adds_to_the_ones_before_it(tmp_path):
    reference = circuit_of(files_of(NAMES[1:4], PREFIXES[1:4]))
    files = {
        "SDC0": DIRECTORY / SUPERDENSE,
        "STN:CULT": shifted(DOUBLECHECK, 10.0, 5.0, tmp_path),
        "STN:TPT0": shifted(ROUND_ONE, 10.0, 5.0, tmp_path),
    }
    assert circuit_of(files) == reference


def test_the_locators_of_each_stage_are_kept_as_i_gates_and_marked_by_ticks():
    result = circuit_of(files_of(), keep_locators=True)
    plain = circuit_of(files_of())
    ticks = [i.tag for i in result if i.name == "TICK"]
    assert ticks.count("start") == ticks.count("final") == 6
    # each stage adds its TICK[start], and the last has a tick after its final locators
    assert result.num_ticks == plain.num_ticks + 6 + 1
    assert sum(i.name == "I" for i in result) == sum(
        len(layer.qubits) for layer in LAYERS
    )
    tagged = circuit_of(files_of(), keep_locators=True, tag_measurements=True)
    assert labels(tagged) == labels(circuit_of(files_of(), tag_measurements=True))


def test_the_i_gates_of_a_stage_sit_where_its_locators_say():
    circuit = circuit_of(files_of(), keep_locators=True)
    where = circuit.get_final_qubit_coordinates()
    located = [
        (i.tag, tuple(where[i.targets_copy()[0].value]))
        for i in circuit
        if i.name == "I"
    ]
    expected = [
        (name, coordinates)
        for locators in LAYERS
        for name, coordinates in locators.qubits.items()
    ]
    assert located == expected


def decoded(url: str) -> list[str]:
    """The lines of the circuit of a Crumble URL, with the underscores of the qubits and polygons."""
    assert url.startswith("https://algassert.com/crumble.html#circuit=")
    lines = url.split("#circuit=")[1].split(";")
    # Crumble reads underscores as spaces, but QUBIT_COORDS and S_DAG are gates that have one.
    return [
        "QUBIT_COORDS" + line[len("QUBIT_COORDS") :].replace("_", " ")
        if line.startswith("QUBIT_COORDS")
        else line.replace("_", " ")
        if line.startswith("POLYGON")
        else line
        for line in lines
    ]


def test_the_url_of_a_circuit_without_locators_has_no_polygon_and_no_tag_on_s_dag():
    url = Assembler.assemble_crumble(files_of())
    lines = decoded(url)
    assert not any(line.startswith(("POLYGON", "I[", "TICK[")) for line in lines)
    assert " " not in url
    assert "S_DAG[" not in url
    assert any(line.startswith("S[proxy:T]_") for line in lines)


def test_the_url_with_locators_has_the_polygons_of_every_stage_in_order():
    lines = decoded(Assembler.assemble_crumble(files_of(), keep_locators=True))
    where = {}
    for line in lines:
        if match := re.fullmatch(r"QUBIT_COORDS\((.*)\) (\d+)", line):
            where[int(match[2])] = tuple(float(v) for v in match[1].split(","))
    shown = []
    for line in lines:
        if match := re.fullmatch(r"POLYGON\((.*)\) ([\d ]+)", line):
            shown.append(
                (
                    tuple(float(v) for v in match[1].split(",")),
                    frozenset(where[int(q)] for q in match[2].split()),
                )
            )
    expected = [
        (polygon.color, frozenset(polygon.vertices))
        for locators in LAYERS
        for polygon in locators.polygons
    ]
    assert len(shown) == 3 * 7
    assert shown == expected


def test_the_polygons_are_in_the_layer_of_their_locators():
    lines = decoded(Assembler.assemble_crumble(files_of(), keep_locators=True))
    layers: list[list[str]] = [[]]
    for line in lines:
        if line.startswith("TICK"):
            layers.append([])
        else:
            layers[-1].append(line)
    with_polygons = [
        layer for layer in layers if any(entry.startswith("POLYGON") for entry in layer)
    ]
    assert (
        len(with_polygons) == 7
    )  # the start of the first stage, then the final of each
    for layer in with_polygons:
        assert all(
            entry.startswith(("I[", "POLYGON", "QUBIT_COORDS")) for entry in layer
        )


def test_a_stage_moved_as_a_whole_gives_the_same_url(tmp_path):
    reference = Assembler.assemble_crumble(files_of(), keep_locators=True)
    moved = shifted(DOUBLECHECK, 10.0, 5.0, tmp_path)
    files = files_of()
    files[PREFIXES[2]] = moved  # the same prefix, so the same place in the order
    assert Assembler.assemble_crumble(files, keep_locators=True) == reference

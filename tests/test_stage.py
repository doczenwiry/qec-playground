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

from library.assembly.stage import Stage

DIRECTORY = files("library.assembly.steane_code")

# Where the data qubits sit in the compact layout, which the injection leaves and the superdense
# cycle enters, and in the diffuse layout, which all the other stages enter and leave.
COMPACT = {
    "D0": (3.0, 3.0), "D1": (1.5, 2.5), "D2": (3.0, 2.0), "D3": (4.0, 3.0),
    "D4": (3.5, 1.5), "D5": (2.0, 1.0), "D6": (2.0, 2.0),
}  # fmt: skip
DIFFUSE = {
    "D0": (3.0, 3.0), "D1": (1.0, 3.0), "D2": (3.0, 2.0), "D3": (4.0, 3.0),
    "D4": (4.0, 1.0), "D5": (2.0, 1.0), "D6": (2.0, 2.0),
}  # fmt: skip

BLUE, GREEN, RED = (0.0, 0.0, 1.0, 0.5), (0.0, 1.0, 0.0, 0.5), (1.0, 0.0, 0.0, 0.5)

SYNDROMES = ("XB", "XG", "XR", "ZB", "ZG", "ZR")

# file -> (qubits, moments, measurement labels, where the data qubits enter, where they leave)
EXPECTED = {
    "cultivation-stage0-unitary-injection-to-compact-d3.stim": (13, 11, (), {}, COMPACT),
    "cultivation-stage1-superdense-cycle-compact-to-diffuse-d3.stim": (18, 11, SYNDROMES, COMPACT, DIFFUSE),
    "cultivation-stage2-doublecheck-diffuse-d3.stim": (
        18, 16,
        ("X1", "X0", "X2", "X3", "X4", "X5", "X6", "X7", "Z0", "Z1"),
        DIFFUSE, DIFFUSE,
    ),
    "cultivation-stage3-teleportation-round-one-diffuse-d3.stim": (17, 11, SYNDROMES, DIFFUSE, DIFFUSE),
    "cultivation-stage3-teleportation-round-two-diffuse-d3.stim": (17, 9, SYNDROMES, DIFFUSE, DIFFUSE),
    "cultivation-stage4-destruction-diffuse-d3.stim": (14, 7, tuple(f"X{n}" for n in range(7)), DIFFUSE, {}),
}  # fmt: skip


def stage_of(name: str) -> Stage:
    return Stage.load(DIRECTORY / name)


def test_the_directory_holds_exactly_the_expected_stage_files():
    found = {
        entry.name for entry in DIRECTORY.iterdir() if entry.name.endswith(".stim")
    }
    assert found == set(EXPECTED)


@pytest.mark.parametrize("name", EXPECTED)
def test_stage_has_its_name_qubits_moments_and_labels(name):
    qubits, moments, labels, _, _ = EXPECTED[name]
    stage = stage_of(name)
    assert stage.name == name
    assert stage.circuit.num_qubits == qubits
    assert stage.circuit.num_ticks == moments
    assert stage.labels == labels
    assert stage.circuit.num_measurements == len(labels)


@pytest.mark.parametrize("name", EXPECTED)
def test_stage_locates_the_data_qubits_at_its_start_and_its_final(name):
    *_, entering, leaving = EXPECTED[name]
    stage = stage_of(name)
    assert dict(stage.start.qubits) == entering
    assert dict(stage.final.qubits) == leaving


@pytest.mark.parametrize("name", EXPECTED)
def test_stage_has_a_blue_green_and_red_polygon_at_each_end(name):
    stage = stage_of(name)
    declared = {
        tuple(instruction.gate_args_copy())
        for instruction in stage.circuit
        if instruction.name == "QUBIT_COORDS"
    }
    for locators in (stage.start, stage.final):
        assert [polygon.color for polygon in locators.polygons] == [BLUE, GREEN, RED]
        for polygon in locators.polygons:
            assert len(polygon.vertices) == 4
            assert set(polygon.vertices) <= declared


@pytest.mark.parametrize("name", EXPECTED)
def test_the_circuit_of_a_stage_holds_no_locator_and_ends_with_a_tick(name):
    circuit = stage_of(name).circuit
    names = [instruction.name for instruction in circuit]
    assert "I" not in names
    assert names[-1] == "TICK"
    assert all(
        instruction.tag == "" for instruction in circuit if instruction.name == "TICK"
    )


@pytest.mark.parametrize("name", EXPECTED)
def test_the_circuit_of_a_stage_is_the_file_between_its_start_and_its_final(name):
    lines = (DIRECTORY / name).read_text().splitlines()
    declarations = [line for line in lines if line.startswith("QUBIT_COORDS")]
    first, last = lines.index("TICK[start]"), lines.index("TICK[final]")
    core = lines[first + 1 : last] + [
        "TICK"
    ]  # the last moment is closed by TICK[final]
    assert stage_of(name).circuit == stim.Circuit("\n".join(declarations + core))


@pytest.mark.parametrize("name", EXPECTED)
def test_loading_from_a_path_gives_the_same_stage(name, tmp_path):
    copy = tmp_path / name
    copy.write_text((DIRECTORY / name).read_text())
    assert Stage.load(copy) == stage_of(name)


def test_the_superdense_cycle_moves_d1_and_d4_between_its_start_and_its_final():
    stage = stage_of("cultivation-stage1-superdense-cycle-compact-to-diffuse-d3.stim")
    moved = {
        name for name in COMPACT if stage.start.qubits[name] != stage.final.qubits[name]
    }
    assert moved == {"D1", "D4"}


# A file that breaks the format, made from a real one: (what to replace, what replaces it, why).
BROKEN = {
    "no start tag": ("TICK[start]", "TICK", "TICK[start]"),
    "no final tag": ("TICK[final]", "TICK", "TICK[final]"),
    "operation in the start layer": ("TICK[start]", "H 0\nTICK[start]", "not a locator"),
    "I gate in a moment": ("\nCX 15 13", "\nI[D0] 11\nCX 15 13", "a locator is before"),
    "polygon in a moment": (
        "\nCX 15 13", "\n#!pragma POLYGON(0,0,1,0.5) 11 1 3 10\nCX 15 13", "a locator is before",
    ),
    "REPEAT block": ("\nCX 15 13", "\nREPEAT 2 {\n}\nCX 15 13", "no REPEAT block"),
    "undeclared qubit in an I gate": ("I[D0] 11", "I[D0] 99", "undeclared qubit 99"),
    "undeclared qubit in a polygon": (
        "POLYGON(0,0,1,0.5) 11 1 3 10", "POLYGON(0,0,1,0.5) 11 1 3 98", "undeclared qubit 98",
    ),
    "untagged measurement": ("MX[XB] 8", "MX 8", "has a tag and one qubit"),
    "measurement of two qubits": ("MX[XB] 8", "MX[XB] 8 5", "has a tag and one qubit"),
    "not a gate": ("\nCX 15 13", "\nFOO 15 13", "FOO"),
    "MPP": ("\nCX 15 13", "\nMPP[XB] X0\nCX 15 13", "no MPP"),
    "a label used twice": ("M[ZR] 13", "M[ZB] 13", "label ZB is used twice"),
    "a data qubit located twice": ("I[D1] 0", "I[D0] 0", "data qubit D0 is located twice"),
    "a qubit declared twice": (
        "QUBIT_COORDS(1, 3) 0\n", "QUBIT_COORDS(1, 3) 0\nQUBIT_COORDS(9, 9) 0\n", "qubit 0 is declared twice",
    ),
    "two qubits at the same place": (
        "QUBIT_COORDS(1.5, 2.5) 1", "QUBIT_COORDS(1, 3) 1", "same coordinates",
    ),
}  # fmt: skip


@pytest.mark.parametrize("case", BROKEN)
def test_a_broken_file_is_refused_with_its_name_and_the_reason(case, tmp_path):
    old, new, reason = BROKEN[case]
    text = (
        DIRECTORY / "cultivation-stage1-superdense-cycle-compact-to-diffuse-d3.stim"
    ).read_text()
    assert text.count(old) >= 1, f"the file has no {old!r} to break"
    broken = tmp_path / "broken.stim"
    broken.write_text(text.replace(old, new, 1))
    with pytest.raises(ValueError, match=f"broken.stim: .*{re.escape(reason)}"):
        Stage.load(broken)


def test_a_file_that_does_not_end_with_a_tick_is_refused(tmp_path):
    text = (
        DIRECTORY / "cultivation-stage1-superdense-cycle-compact-to-diffuse-d3.stim"
    ).read_text()
    assert text.endswith("\nTICK\n")
    broken = tmp_path / "broken.stim"
    broken.write_text(text.removesuffix("TICK\n"))
    with pytest.raises(ValueError, match="broken.stim: .*must end with a TICK"):
        Stage.load(broken)


@pytest.mark.parametrize(
    "text",
    [
        "QUBIT_COORDS(0, 0) 0\nTICK[start]\nTICK\n",
        "QUBIT_COORDS(0, 0) 0\nTICK[start]\nTICK[final]\n",
        "",
    ],
)
def test_a_file_without_both_ends_is_refused(text, tmp_path):
    path = tmp_path / "short.stim"
    path.write_text(text)
    with pytest.raises(ValueError, match="short.stim"):
        Stage.load(path)


def test_the_smallest_stage_has_a_start_a_moment_and_a_final(tmp_path):
    path = tmp_path / "smallest.stim"
    path.write_text("QUBIT_COORDS(0, 0) 0\nTICK[start]\nTICK[final]\nTICK\n")
    stage = Stage.load(path)
    assert stage.circuit.num_ticks == 1
    assert stage.labels == ()
    assert dict(stage.start.qubits) == dict(stage.final.qubits) == {}

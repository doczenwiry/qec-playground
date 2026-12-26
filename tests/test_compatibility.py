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

from library.assembly.compatibility import check_compatibility
from library.assembly.stage import Stage

DIRECTORY = files("library.assembly.steane_code")
NAMES = sorted(
    entry.name for entry in DIRECTORY.iterdir() if entry.name.endswith(".stim")
)
STAGES = {name: Stage.load(DIRECTORY / name) for name in NAMES}
INJECTION, SUPERDENSE, DOUBLECHECK, ROUND_ONE, ROUND_TWO, DESTRUCTION = (
    STAGES[name] for name in NAMES
)  # the names are prefixed with the index of their stage, which sorts them in order


def shifted(stage: Stage, dx: float, dy: float, tmp_path) -> Stage:
    """The stage of a copy of the file of `stage` with its qubits moved by (dx, dy)."""

    def move(match: re.Match) -> str:
        x, y = (float(number) for number in match[1].split(","))
        return f"QUBIT_COORDS({x + dx}, {y + dy}) {match[2]}"

    text = (DIRECTORY / stage.name).read_text()
    path = tmp_path / stage.name
    path.write_text(re.sub(r"QUBIT_COORDS\((.*)\) (\d+)", move, text))
    return Stage.load(path)


@pytest.mark.parametrize("index", range(len(NAMES) - 1))
def test_consecutive_stages_of_the_cultivation_fit_together_without_a_shift(index):
    result = check_compatibility(STAGES[NAMES[index]], STAGES[NAMES[index + 1]])
    assert result.mismatches == ()
    assert result.compatible
    assert result.translation == (0.0, 0.0)


def test_a_stage_that_enters_on_another_layout_names_the_data_qubits_that_move():
    # The injection leaves the compact layout, the doublecheck enters the diffuse one.
    result = check_compatibility(INJECTION, DOUBLECHECK)
    assert not result.compatible
    assert result.translation == (0.0, 0.0)  # D0, D2, D3, D5 and D6 agree
    moved = [m.split()[0] for m in result.mismatches if " is left at " in m]
    assert moved == ["D1", "D4"]


def test_the_polygons_that_differ_are_reported_on_both_sides():
    result = check_compatibility(INJECTION, DOUBLECHECK)
    ending = [m for m in result.mismatches if m.startswith("the previous stage ends")]
    starting = [m for m in result.mismatches if m.startswith("the next stage starts")]
    assert len(ending) == len(starting) == 3


def test_a_stage_cannot_follow_itself_when_it_enters_where_it_does_not_leave():
    result = check_compatibility(SUPERDENSE, SUPERDENSE)
    assert not result.compatible
    assert [m.split()[0] for m in result.mismatches if " is left at " in m] == [
        "D1",
        "D4",
    ]


def test_data_qubits_that_are_not_left_or_not_entered_are_named():
    leaving = check_compatibility(ROUND_TWO, INJECTION)  # the injection enters none
    assert [m for m in leaving.mismatches if "is left by the previous" in m] == [
        f"D{n} is left by the previous stage but not entered by the next one"
        for n in range(7)
    ]
    assert leaving.translation is None
    entering = check_compatibility(
        DESTRUCTION, SUPERDENSE
    )  # the destruction leaves none
    assert [m.split()[0] for m in entering.mismatches if "is entered by" in m] == [
        f"D{n}" for n in range(7)
    ]


def test_a_stage_that_leaves_nothing_cannot_be_followed_by_one_that_enters_data_qubits():
    assert not check_compatibility(DESTRUCTION, ROUND_ONE).compatible


@pytest.mark.parametrize("dx, dy", [(10.0, 5.0), (-1.5, 0.5), (0.0, 3.0)])
def test_a_stage_moved_as_a_whole_fits_with_the_translation_that_moves_it_back(
    dx, dy, tmp_path
):
    moved = shifted(DOUBLECHECK, dx, dy, tmp_path)
    result = check_compatibility(SUPERDENSE, moved)
    assert result.mismatches == ()
    assert result.translation == (-dx, -dy)


def test_a_stage_moved_as_a_whole_still_fits_the_one_before_it_with_polygons_included(
    tmp_path,
):
    moved = shifted(ROUND_ONE, 2.0, -1.0, tmp_path)
    assert check_compatibility(DOUBLECHECK, moved).compatible


def test_an_odd_data_qubit_out_is_the_one_named_when_the_rest_shares_a_shift(tmp_path):
    moved = shifted(ROUND_ONE, 2.0, -1.0, tmp_path)
    # Moving one data qubit's locator more than the rest: D6 is moved on its own.
    path = tmp_path / "odd.stim"
    text = (tmp_path / moved.name).read_text()
    path.write_text(re.sub(r"(I\[D6\]) (\d+)", r"\1 0", text, count=1))
    result = check_compatibility(DOUBLECHECK, Stage.load(path))
    assert not result.compatible
    assert result.translation == (-2.0, 1.0)
    assert [m.split()[0] for m in result.mismatches if " is left at " in m] == ["D6"]


def test_stages_with_no_data_qubit_and_no_polygon_fit_without_a_translation(tmp_path):
    path = tmp_path / "smallest.stim"
    path.write_text("QUBIT_COORDS(0, 0) 0\nTICK[start]\nTICK[final]\nTICK\n")
    smallest = Stage.load(path)
    result = check_compatibility(smallest, smallest)
    assert result.compatible
    assert result.translation is None

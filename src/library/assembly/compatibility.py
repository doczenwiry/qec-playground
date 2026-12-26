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

from collections import Counter
from dataclasses import dataclass

from library.assembly.stage import Coordinates, Polygon, Stage

_DIGITS_KEPT = 9


@dataclass(frozen=True)
class Compatibility:
    """Implements the compatibility checks between successive stages.

    `translation` is the offset between the coordinates of the start locators of following stage
    and the final locations of the preceding stage. None in the absence of any data qubit.
    `mismatches` lists every incompatibility between two Stages.
    """

    translation: Coordinates | None
    mismatches: tuple[str, ...]

    @property
    def compatible(self) -> bool:
        return not self.mismatches


def check_compatibility(preceding: Stage, following: Stage) -> Compatibility:
    """Checks that `following` can come right after `previous`."""
    terminals, initials = preceding.final.qubits, following.start.qubits
    mismatches = [
        f"{name} is left by the previous stage but not entered by the next one"
        for name in sorted(terminals.keys() - initials.keys())
    ] + [
        f"{name} is entered by the next stage but not left by the previous one"
        for name in sorted(initials.keys() - terminals.keys())
    ]

    shared = sorted(terminals.keys() & initials.keys())
    offsets = {}
    for name in shared:
        if len(terminals[name]) != len(initials[name]):
            mismatches.append(f"{name} has coordinates of different dimensions")
        else:
            offsets[name] = _key(
                tuple(a - b for a, b in zip(terminals[name], initials[name]))
            )

    translation = None
    if offsets:
        # The shift most data qubits agree on, so that the odd ones out are the ones named.
        translation = Counter(offsets.values()).most_common(1)[0][0]
        mismatches += [
            f"{name} is left at {terminals[name]} and entered at {initials[name]}, "
            f"which is not the shift {translation} of the others"
            for name, offset in offsets.items()
            if offset != translation
        ]

    mismatches += _polygon_mismatches(preceding, following, translation or ())
    return Compatibility(translation, tuple(mismatches))


def _key(coordinates: Coordinates) -> Coordinates:
    return tuple(round(value, _DIGITS_KEPT) + 0.0 for value in coordinates)


def _shape(polygon: Polygon, translation: Coordinates) -> tuple:
    """A polygon as its colour and its set of vertices, moved by the translation."""
    shifted = {
        _key(tuple(v + t for v, t in zip(vertex, translation or (0,) * len(vertex))))
        for vertex in polygon.vertices
    }
    return polygon.color, frozenset(shifted)


def _polygon_mismatches(
    previous: Stage, following: Stage, translation: Coordinates
) -> list[str]:
    left = Counter(_shape(polygon, ()) for polygon in previous.final.polygons)
    entered = Counter(
        _shape(polygon, translation) for polygon in following.start.polygons
    )
    return [
        f"the previous stage ends with a polygon {_describe(shape)} that the next one does not start with"
        for shape in sorted(left - entered, key=repr)
    ] + [
        f"the next stage starts with a polygon {_describe(shape)} that the previous one does not end with"
        for shape in sorted(entered - left, key=repr)
    ]


def _describe(shape: tuple) -> str:
    color, vertices = shape
    return f"of colour {color} on {sorted(vertices)}"

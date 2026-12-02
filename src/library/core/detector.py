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
from enum import Flag, auto
from typing import Optional

from library.core.common import Pauli


class DetectorTag(Flag):
    DEFAULT = 0
    DECODED = auto()
    POSTSELECTED = auto()
    COMPLEMENTARY_GAP = auto()

    @property
    def text(self) -> str:
        return ",".join(
            (member.name or "").lower().replace("_", "-") for member in self
        )


@dataclass(frozen=True)
class Detector:
    index: int
    labels: tuple[str, ...]
    tags: DetectorTag
    msc: Optional[int] = None
    """Identifier of the Magic State Cultivation that this detector belongs to, if any."""

    @property
    def is_postselected(self) -> bool:
        return DetectorTag.POSTSELECTED in self.tags

    @property
    def is_complementary_gap(self) -> bool:
        return DetectorTag.COMPLEMENTARY_GAP in self.tags

    @property
    def basis(self) -> Optional[Pauli]:
        """Stabilizer type of the detector, or None when the labels mix types (or name none)."""
        types = {label.rsplit(":", 1)[-1][:1] for label in self.labels} & {
            "X",
            "Y",
            "Z",
        }
        basis: Optional[Pauli] = None
        if len(types) == 1:
            basis = Pauli[types.pop()]
        return basis

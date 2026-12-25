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

import argparse
import itertools
from pathlib import Path
import sys

from library.core.circuitry import Circuitry
from library.core.common import Pauli
from library.core.detector import DetectorTag
from library.magic_state_cultivation import MagicStateCultivation
from library.surface_code.patch import SurfaceCodePatch


def generate_injection_superdense_doublecheck(target_distance: int):
    if target_distance % 2 != 1 or target_distance < 7:
        raise ValueError("Target distance must be odd and at least 7.")
    minimum_anchoring = int(target_distance == 7) + 1

    qubits = SurfaceCodePatch.make_array(target_distance, (2, 2))
    circuitry = Circuitry(qubits)
    magic = SurfaceCodePatch(
        qubits, distance=target_distance, anchor=(minimum_anchoring, minimum_anchoring)
    )
    msc = MagicStateCultivation(qubits, target=magic, only_active_polygons=True)

    msc.append_injection(circuitry)
    msc.append_superdense_cycle(circuitry, prefix="STN:SDC0")
    msc.append_doublecheck(circuitry)

    return circuitry, msc


def make_doublechecked_circuit(target_distance: int):
    circuitry, msc = generate_injection_superdense_doublecheck(target_distance)
    assert circuitry.num_detectors == 0, "Circuit contains some detectors ..."

    msc.annotate_detectors(circuitry, sdc_rounds=1, exp_rounds=0)

    with circuitry.msc_id(msc.identifier):
        msc.steane.annotate_stabilizers(circuitry, style="DIFFUSE", noiseless=True)
        for stabilizer, color in itertools.product("XZ", "RGB"):
            circuitry.annotate_detector(
                f"STN:{stabilizer}{color}", tags=DetectorTag.POSTSELECTED
            )

    msc.steane.append_noiseless_measurement(circuitry, compact=False)
    circuitry.attach_observable(0, "STN:NOISELESS:CC")

    return circuitry


def make_teleported_circuit(target_distance: int):
    circuitry, msc = generate_injection_superdense_doublecheck(target_distance)
    assert circuitry.num_detectors == 0, "Circuit contains some detectors ..."

    msc.append_teleportation(circuitry)
    msc.annotate_detectors(circuitry, sdc_rounds=1, exp_rounds=0)
    msc.append_cultivation_observable(circuitry)

    # Noiseless readout closing the gap window, for standalone simulation only.
    with circuitry.msc_id(msc.identifier):
        msc.source.annotate_stabilizers(circuitry, prefix="SRC:STB", noiseless=True)
        circuitry.annotate_detector(
            "JCT:TPT2:X0", "SRC:STB:X0", tags=DetectorTag.COMPLEMENTARY_GAP
        )
        circuitry.annotate_detector(
            "JCT:TPT2:X1", "SRC:STB:X6", tags=DetectorTag.COMPLEMENTARY_GAP
        )

        for stabilizer in "XZ":
            for location, (_, index) in msc.source.qubits[stabilizer].items():
                if not msc.is_inactive_source(location):
                    circuitry.annotate_detector(
                        f"SRC:TPT2:{stabilizer}{index}",
                        f"SRC:STB:{stabilizer}{index}",
                        tags=DetectorTag.COMPLEMENTARY_GAP,
                    )

    msc.source.append_decode_measurement(
        circuitry,
        prefix="SRC:DCD",
        noiseless=True,
        x_corrections=[f"JCT:TPT2:Z{mz}" for mz in [0, 1, 2]],
        z_corrections=[f"STN:TPT2:X{mx}" for mx in [1, 5, 6]],
        expectation_probes=True,
    )
    circuitry.attach_observable(0, "SRC:DCD:X")

    return circuitry


def make_expanded_circuit(target_distance: int):
    circuitry, msc = generate_injection_superdense_doublecheck(target_distance)
    assert circuitry.num_detectors == 0, "Circuit contains some detectors ..."

    msc.append_teleportation(circuitry)
    exp_rounds = msc.append_expansion(circuitry)

    msc.annotate_detectors(circuitry, sdc_rounds=1, exp_rounds=exp_rounds)
    msc.append_cultivation_observable(circuitry, expanded=True)

    # Noiseless readout closing the gap window, for standalone simulation only.
    with circuitry.msc_id(msc.identifier):
        msc.target.annotate_stabilizers(circuitry, prefix="TGT:STB", noiseless=True)
        for stabilizer, index in itertools.product(
            "XZ", range((msc.target.distance**2 - 1) // 2)
        ):
            circuitry.annotate_detector(
                f"TGT:EXP:R{exp_rounds - 1}:{stabilizer}{index}",
                f"TGT:STB:{stabilizer}{index}",
                tags=DetectorTag.COMPLEMENTARY_GAP,
            )

    msc.target.append_decode_measurement(
        circuitry,
        prefix="TGT:DCD",
        noiseless=True,
        x_corrections=[
            *(f"JCT:TPT2:Z{mx}" for mx in [0, 1, 2]),
            *msc.expansion_byproducts(Pauli.Z),
        ],
        z_corrections=[
            *(f"STN:TPT2:X{mx}" for mx in [1, 5, 6]),
            *msc.expansion_byproducts(Pauli.X),
        ],
        expectation_probes=True,
    )

    circuitry.attach_observable(0, "TGT:DCD:X")

    return circuitry


CIRCUITS = Path(__file__).resolve().parent / "circuits"
DISTANCES = [7, 9]
STAGES = {
    "point2-doublechecked": make_doublechecked_circuit,
    "point3-teleported": make_teleported_circuit,
    "point4-expanded": make_expanded_circuit,
}


def reference_path(stage: str, distance: int) -> Path:
    return CIRCUITS / f"{stage}-d{distance}-t-state-circuit.stim"


def sidecar_path(stage: str, distance: int) -> Path:
    return reference_path(stage, distance).with_suffix(".json")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate the golden reference circuits."
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="Write the reference circuits. Without it, nothing is written.",
    )
    parser.add_argument(
        "--stage", nargs="+", choices=list(STAGES), default=list(STAGES)
    )
    parser.add_argument("--distance", nargs="+", type=int, default=DISTANCES)
    args = parser.parse_args(argv)

    for stage, target_distance in itertools.product(args.stage, args.distance):
        path = reference_path(stage, target_distance)

        if not args.update:
            state = "would overwrite" if path.exists() else "would create"
            print(f"[dry run] {path.name}: {state}")
            continue

        circuitry = STAGES[stage](target_distance)
        circuitry.detectors_report()
        circuitry.circuit.to_file(path)
        print(f"wrote {path.name}")

    if not args.update:
        print("Nothing written. Re-run with --update to regenerate the references.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

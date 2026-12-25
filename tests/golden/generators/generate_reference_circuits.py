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

"""Golden reference circuits for the magic state cultivation stages.

Each stage (doublechecked, teleported, expanded) is built at the distances in
DISTANCES and compared by the tests against a stored reference:

    circuits/<stage>-d<distance>-t-state-circuit.stim   the circuit text
    circuits/<stage>-d<distance>-t-state-circuit.json   its sidecar: counts of
        detectors (total and per tag), observables, measurements, qubits,
        unrecorded labels and detector error model errors

The references pin the behavior of the current code. They show that a change
left the circuits unchanged, not that the circuits are correct.

Run the tests (from the repository root):

    uv run pytest tests/golden

Regenerate the references (from the repository root):

    uv run python tests/golden/generators/generate_reference_circuits.py            # dry run
    uv run python tests/golden/generators/generate_reference_circuits.py --update
    uv run python tests/golden/generators/generate_reference_circuits.py --update \\
        --stage point4-expanded --distance 7

Without --update nothing is written and the exit code is 1. With --update, each
case is written only if it passes the invariants (an observable exists, no
missing detectors, the detector error model builds) and builds to identical text
in two fresh processes with different PYTHONHASHSEED values. Otherwise the case
is refused and the exit code is 2.

A behavior-preserving refactor must leave every reference unchanged. If a test
fails, find out why before regenerating. When a change is deliberate, such as a
new design or a schedule tweak, regenerate the references in their own commit,
so the diff shows exactly what changed.
"""

import argparse
import itertools
import json
import logging
import os
from pathlib import Path
import subprocess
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


class _UnrecordedCounter(logging.Handler):
    """Counts the `> <label> not recorded` warnings emitted while building."""

    def __init__(self):
        super().__init__()
        self.count = 0

    def emit(self, record):
        if record.getMessage().startswith("> "):
            self.count += 1


def build_counting_warnings(stage: str, distance: int):
    counter = _UnrecordedCounter()
    logging.getLogger().addHandler(counter)
    try:
        circuitry = STAGES[stage](distance)
    finally:
        logging.getLogger().removeHandler(counter)
    return circuitry, counter.count


def summarize(circuitry: Circuitry, unrecorded_labels: int) -> dict:
    by_tag: dict[str, int] = {}
    for detector in circuitry.detectors:
        key = detector.tags.text or "default"
        by_tag[key] = by_tag.get(key, 0) + 1

    dem = circuitry.as_stim(per=1e-3).detector_error_model(allow_gauge_detectors=False)
    return {
        "qubits": circuitry.num_qubits,
        "measurements": circuitry.circuit.num_measurements,
        "detectors": circuitry.num_detectors,
        "detectors_by_tag": dict(sorted(by_tag.items())),
        "observables": circuitry.circuit.num_observables,
        "unrecorded_labels": unrecorded_labels,
        "dem_errors": dem.num_errors,
    }


def check_invariants(circuitry: Circuitry) -> list[str]:
    """Properties that must hold for any reference, whatever its stored content."""
    problems = []
    if circuitry.circuit.num_observables < 1:
        problems.append("circuit has no observable")
    missing = circuitry.missing_detectors()
    if missing:
        problems.append(f"{len(missing)} missing detectors")
    try:
        circuitry.as_stim(per=1e-3).detector_error_model(allow_gauge_detectors=False)
    except Exception as error:
        problems.append(f"detector error model failed: {error}")
    return problems


def build_in_subprocess(stage: str, distance: int, seed: int) -> str:
    """Circuit text built in a fresh process, to expose PYTHONHASHSEED dependence."""
    environment = {**os.environ, "PYTHONHASHSEED": str(seed)}
    result = subprocess.run(
        [sys.executable, __file__, "--emit", stage, str(distance)],
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout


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
    parser.add_argument(
        "--emit", nargs=2, metavar=("STAGE", "DISTANCE"), help=argparse.SUPPRESS
    )
    args = parser.parse_args(argv)

    if args.emit:
        # Internal: print the circuit text, used by build_in_subprocess.
        logging.disable(logging.CRITICAL)
        stage, distance = args.emit
        print(STAGES[stage](int(distance)).circuit, end="")
        return 0

    for stage, target_distance in itertools.product(args.stage, args.distance):
        path = reference_path(stage, target_distance)

        if not args.update:
            state = "would overwrite" if path.exists() else "would create"
            print(f"[dry run] {path.name}: {state}")
            continue

        circuitry, unrecorded = build_counting_warnings(stage, target_distance)
        circuitry.detectors_report()

        problems = check_invariants(circuitry)
        if problems:
            print(f"refusing {path.name}: {'; '.join(problems)}")
            return 2

        text = str(circuitry.circuit)
        if not all(
            build_in_subprocess(stage, target_distance, seed) == text for seed in (0, 1)
        ):
            print(f"refusing {path.name}: output differs across PYTHONHASHSEED values")
            return 2

        circuitry.circuit.to_file(path)
        sidecar_path(stage, target_distance).write_text(
            json.dumps(summarize(circuitry, unrecorded), indent=2, sort_keys=True)
            + "\n"
        )
        print(f"wrote {path.name} and its sidecar")

    if not args.update:
        print("Nothing written. Re-run with --update to regenerate the references.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

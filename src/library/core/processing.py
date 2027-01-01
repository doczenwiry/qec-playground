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

from dataclasses import dataclass, replace
from typing import Optional, Iterable

import itertools
import stim
import clifft

from library.core.common import Pauli
from library.core.detector import DetectorTag

NOISELESS: str = "noiseless"

MSC_PREFIX = "msc:"
MSC_X_CORRECTIONS = "x-corrections"
MSC_Z_CORRECTIONS = "z-corrections"
MSC_STABILIZERS = "magic-stabilizers"
MSC_OBSERVABLE = "observable"
BASIS_PREFIX = "basis:"
PROXY_PREFIX = "proxy:"
EXPECTATIONS_PREFIX = "expectations:"
IGNORED_INSTRUCTIONS = ("QUBIT_COORDS", "DETECTOR", "OBSERVABLE_INCLUDE")


@dataclass(frozen=True)
class TaggedDetector:
    """Detector metadata recovered from the tag of a DETECTOR instruction."""

    index: int
    tags: DetectorTag
    basis: Optional[Pauli]
    msc: Optional[int] = None

    @property
    def is_postselected(self) -> bool:
        return DetectorTag.POSTSELECTED in self.tags

    @property
    def is_complementary_gap(self) -> bool:
        return DetectorTag.COMPLEMENTARY_GAP in self.tags


class StimConversion:
    @staticmethod
    def basis_tag(basis: Optional[Pauli]) -> str:
        return "" if basis is None else f"{BASIS_PREFIX}{basis.name}"

    @staticmethod
    def msc_tag(msc: Optional[int]) -> str:
        return "" if msc is None else f"{MSC_PREFIX}{msc}"

    @staticmethod
    def is_msc_observable(instruction: stim.CircuitInstruction) -> bool:
        """Whether the instruction contributes to the observable of a magic state cultivation."""
        return instruction.name == "OBSERVABLE_INCLUDE" and any(
            tag.startswith(MSC_PREFIX) for tag in instruction.tag.split(",")
        )

    @staticmethod
    def parse_detectors(circuit: stim.Circuit) -> list[TaggedDetector]:
        detectors: list[TaggedDetector] = []
        for instruction in circuit.flattened():
            if instruction.name == "DETECTOR":
                flags = DetectorTag.DEFAULT
                basis: Optional[Pauli] = None
                msc: Optional[int] = None
                for tag in filter(None, instruction.tag.split(",")):
                    if tag.startswith(BASIS_PREFIX):
                        basis = Pauli[tag[len(BASIS_PREFIX) :]]
                    elif tag.startswith(MSC_PREFIX):
                        msc = int(tag[len(MSC_PREFIX) :])
                    else:
                        flags |= DetectorTag[tag.upper().replace("-", "_")]
                detectors.append(TaggedDetector(len(detectors), flags, basis, msc))
        return detectors

    @staticmethod
    def infer_bases(
        circuit: stim.Circuit, detectors: list[TaggedDetector]
    ) -> list[TaggedDetector]:
        """Give each detector without a basis the basis of the cultivation it is matched with.

        Complementary gap detectors of the same cultivation joined by graphlike error components
        form clusters; each one takes the basis of its tagged detectors when they all agree.
        """
        dem = StimConversion.to_stim(circuit, per=1e-3).detector_error_model(
            decompose_errors=True, ignore_decomposition_failures=True
        )
        cluster = list(range(len(detectors)))

        def root(d: int) -> int:
            while cluster[d] != d:
                d = cluster[d]
            return d

        for instruction in dem.flattened():
            if instruction.type == "error":
                component: list[int] = []
                for t in [*instruction.targets_copy(), stim.target_separator()]:
                    if t.is_relative_detector_id():
                        component.append(t.val)
                    elif t.is_separator():
                        pair = [detectors[d] for d in component]
                        if (
                            len(pair) == 2
                            and not any(d.is_postselected for d in pair)
                            and (
                                pair[0].msc == pair[1].msc
                                or any(d.msc is None for d in pair)
                            )
                        ):
                            cluster[root(component[0])] = root(component[1])
                        component = []
        bases: dict[int, set[Pauli]] = {}
        for d in detectors:
            if d.basis is not None:
                bases.setdefault(root(d.index), set()).add(d.basis)
        agreed = {r: b.pop() for r, b in bases.items() if len(b) == 1}
        return [
            replace(d, basis=agreed.get(root(d.index))) if d.basis is None else d
            for d in detectors
        ]

    @staticmethod
    def tag_bases(
        circuit: stim.Circuit, detectors: list[TaggedDetector]
    ) -> stim.Circuit:
        """Copy of the circuit whose DETECTORs without a basis carry the one of `detectors`."""

        def tag(source: stim.Circuit, first: int) -> stim.Circuit:
            result, index = stim.Circuit(), first
            for instruction in source:
                if isinstance(instruction, stim.CircuitRepeatBlock):
                    body = instruction.body_copy()
                    result.append(
                        stim.CircuitRepeatBlock(
                            instruction.repeat_count, tag(body, index)
                        )
                    )
                    index += body.num_detectors * instruction.repeat_count
                elif instruction.name == "DETECTOR":
                    basis, tags = detectors[index].basis, instruction.tag
                    if basis is not None and "basis:" not in tags:
                        tags = ",".join(t for t in (tags, f"basis:{basis.name}") if t)
                    result.append(
                        stim.CircuitInstruction(
                            "DETECTOR",
                            instruction.targets_copy(),
                            instruction.gate_args_copy(),
                            tag=tags,
                        )
                    )
                    index += 1
                else:
                    result.append(instruction)
            return result

        return tag(circuit, 0)

    @staticmethod
    def used_qubits(circuit: stim.Circuit) -> set[int]:
        """Qubits acted upon by an operation (coordinates and annotations excluded)."""
        return {
            target.value
            for instruction in circuit.flattened()
            if instruction.name not in IGNORED_INSTRUCTIONS
            for target in instruction.targets_copy()
            if not (target.is_combiner or target.is_measurement_record_target)
        }

    @staticmethod
    def _remap_cached(
        t: stim.GateTarget,
        mapping: dict[int, int],
        cache: dict[tuple[int, bool, bool, bool, bool], stim.GateTarget],
    ) -> stim.GateTarget:
        remapped = t
        if t.is_qubit_target or t.is_x_target or t.is_y_target or t.is_z_target:
            key = (
                t.value,
                t.is_x_target,
                t.is_y_target,
                t.is_z_target,
                t.is_inverted_result_target,
            )
            if key not in cache:
                cache[key] = StimConversion._remap_target(t, mapping)
            remapped = cache[key]
        return remapped

    @staticmethod
    def _remap_target(t: stim.GateTarget, mapping: dict[int, int]) -> stim.GateTarget:
        remapped = t
        if t.is_x_target:
            remapped = stim.target_x(mapping[t.value], t.is_inverted_result_target)
        elif t.is_y_target:
            remapped = stim.target_y(mapping[t.value], t.is_inverted_result_target)
        elif t.is_z_target:
            remapped = stim.target_z(mapping[t.value], t.is_inverted_result_target)
        elif t.is_qubit_target:
            remapped = stim.GateTarget(
                stim.target_inv(mapping[t.value])
                if t.is_inverted_result_target
                else mapping[t.value]
            )
        return remapped

    @staticmethod
    def compact_qubits(
        circuit: stim.Circuit, extra: Iterable[int] = ()
    ) -> tuple[stim.Circuit, dict[int, int]]:
        cache: dict[tuple[int, bool, bool, bool, bool], stim.GateTarget] = {}
        flattened = circuit.flattened()

        used = sorted(
            {
                t.value
                for ins in flattened
                for t in ins.targets_copy()
                if t.is_qubit_target or t.is_x_target or t.is_y_target or t.is_z_target
            }
            | set(extra)
        )
        mapping = {q: i for i, q in enumerate(used)}
        compact = stim.Circuit()
        for ins in flattened:
            compact.append(
                stim.CircuitInstruction(
                    ins.name,
                    [
                        StimConversion._remap_cached(t, mapping, cache)
                        for t in ins.targets_copy()
                    ],
                    ins.gate_args_copy(),
                    tag=ins.tag,
                )
            )
        return compact, mapping

    @staticmethod
    def prepare(
        circuit: stim.Circuit,
        per: Optional[float] = None,
        polygon_qubits: Iterable[int] = (),
    ) -> tuple[stim.Circuit, list[int], dict[int, int]]:
        """Noisy and compacted circuit, with the instruction offsets and qubit mapping.

        `polygon_qubits` are kept (coordinates and compaction) even when idle; the
        offsets and mapping are only needed to re-insert polygons afterwards.
        """
        polygons = set(polygon_qubits)
        noisy, offsets = StimConversion.make_noisy(
            circuit,
            StimConversion.used_qubits(circuit),
            polygons,
            per,
            keep_polygon_coords=len(polygons) > 0,
        )
        compact, mapping = StimConversion.compact_qubits(noisy, extra=polygons)
        return compact, offsets, mapping

    @staticmethod
    def _render_instruction(
        instruction: stim.CircuitInstruction,
        replace_proxies: bool,
        expectation_probes: bool,
        keep_tags: bool,
    ) -> str:
        line = str(
            stim.CircuitInstruction(
                instruction.name,
                instruction.targets_copy(),
                instruction.gate_args_copy(),
                tag=instruction.tag if keep_tags else "",
            )
        )

        proxied = 0
        expected = 0
        for tag in instruction.tag.split(","):
            if replace_proxies and tag.startswith(PROXY_PREFIX):
                if proxied != 0:
                    raise ValueError(
                        "An instruction should have at most a single proxy tag."
                    )
                line = tag[len(PROXY_PREFIX) :] + line[len(instruction.name) :]
                proxied += 1
            elif (
                expectation_probes
                and instruction.name == "I"
                and tag.startswith(EXPECTATIONS_PREFIX)
            ):
                if expected != 0:
                    raise ValueError(
                        "An instruction should have at most a single expectation tag."
                    )
                line = "EXP_VAL " + " ".join(
                    f"{pauli}{qubit}"
                    for pauli, qubit in itertools.product(
                        tag[len(EXPECTATIONS_PREFIX) :],
                        [target.value for target in instruction.targets_copy()],
                    )
                )
                expected += 1
        return line

    @staticmethod
    def render_lines(
        circuit: stim.Circuit,
        replace_proxies: bool = False,
        expectation_probes: bool = False,
        keep_tags: bool = True,
    ) -> list[str]:
        """One text line per (flattened) instruction, with tags turned into Clifft syntax."""
        return [
            StimConversion._render_instruction(
                instruction, replace_proxies, expectation_probes, keep_tags
            )
            for instruction in circuit.flattened()
        ]

    @staticmethod
    def to_stim(circuit: stim.Circuit, per: Optional[float] = None) -> stim.Circuit:
        """Noisy, compacted Clifford circuit (proxies kept), e.g. for building a DEM."""
        noisy, _, _ = StimConversion.prepare(circuit, per)
        return noisy

    @staticmethod
    def to_clifft(
        circuit: stim.Circuit,
        per: Optional[float] = None,
        replace_proxies: bool = False,
        deterministic: bool = False,
    ) -> clifft.Program:
        noisy, _, _ = StimConversion.prepare(circuit, per)

        # Strip the MSC observables from the circuit.
        kept = stim.Circuit()
        for instruction in noisy.flattened():
            if not StimConversion.is_msc_observable(instruction):
                kept.append(instruction)

        text = "\n".join(
            StimConversion.render_lines(
                kept,
                replace_proxies=replace_proxies,
                expectation_probes=True,
                keep_tags=False,
            )
        )
        return clifft.compile(
            text,
            postselection_mask=[
                int(d.is_postselected) for d in StimConversion.parse_detectors(circuit)
            ],
            normalize_syndromes=deterministic,
        )

    @staticmethod
    def make_noisy(
        circuit: stim.Circuit,
        used_qubits: set[int],
        polygon_qubits: set[int],
        per: Optional[float] = None,
        keep_polygon_coords: bool = True,
    ) -> tuple[stim.Circuit, list[int]]:
        used_in_tick: set[int] = set()
        active_qubits: set[int] = set()
        noisy = stim.Circuit()
        offsets: list[int] = []
        for instruction in circuit.flattened():
            offsets.append(len(noisy))
            instruction_tags = instruction.tag.split(",")
            if instruction.name == "QUBIT_COORDS":
                qubit = instruction.targets_copy()[0].value
                if qubit in used_qubits or (
                    keep_polygon_coords and qubit in polygon_qubits
                ):
                    noisy.append(instruction)
                continue
            elif instruction.name in IGNORED_INSTRUCTIONS:
                noisy.append(instruction)
                continue

            gate = stim.gate_data(instruction.name)

            qubits = [
                t.value
                for t in instruction.targets_copy()
                if not (t.is_combiner or t.is_measurement_record_target)
            ]
            # Make qubits that underwent a reset or a unitary operation active
            if gate.is_reset or gate.is_unitary:
                active_qubits.update(qubits)
            # Make qubits that underwent a measurement inactive
            elif gate.produces_measurements and instruction.name != "MPP":
                active_qubits.difference_update(qubits)

            if gate.is_unitary:
                used_in_tick.update(
                    map(lambda tgt: tgt.value, instruction.targets_copy())
                )
                noisy.append(instruction)
                if NOISELESS in instruction_tags or per is None:
                    continue

                if gate.is_single_qubit_gate:
                    noisy.append("DEPOLARIZE1", instruction.targets_copy(), per)
                if gate.is_two_qubit_gate:
                    noisy.append("DEPOLARIZE2", instruction.targets_copy(), per)
            elif gate.is_reset or gate.produces_measurements:
                used_in_tick.update(
                    tgt.value
                    for tgt in instruction.targets_copy()
                    if not tgt.is_combiner
                )
                if gate.produces_measurements:
                    if NOISELESS in instruction_tags or per is None:
                        noisy.append(instruction)
                    else:
                        noisy.append(
                            instruction.name,
                            instruction.targets_copy(),
                            arg=per,
                            tag=instruction.tag,
                        )
                if gate.is_reset:
                    if not gate.produces_measurements:
                        noisy.append(instruction)
                    if NOISELESS in instruction_tags or per is None:
                        continue
                    match gate.name:
                        case "RX" | "MRX":
                            noisy.append("Z_ERROR", instruction.targets_copy(), per)
                        case "RY" | "MRY":
                            noisy.append("Z_ERROR", instruction.targets_copy(), per)
                        case "R" | "MR" | "RZ" | "MRZ":
                            noisy.append("X_ERROR", instruction.targets_copy(), per)
            elif instruction.name == "TICK":
                noisy.append(instruction)
                idling = list(sorted(active_qubits - used_in_tick))
                used_in_tick.clear()
                if (
                    NOISELESS not in instruction_tags
                    and per is not None
                    and len(idling) > 0
                ):
                    noisy.append("DEPOLARIZE1", idling, per)
            elif gate.is_noisy_gate:
                noisy.append(instruction)
            else:
                raise NotImplementedError(f"Unrecognized instruction : {instruction}")

        offsets.append(len(noisy))

        return noisy, offsets

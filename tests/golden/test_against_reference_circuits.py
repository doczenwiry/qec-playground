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

import json
from functools import cache

import pytest
import stim

from generate_reference_circuits import (
    DISTANCES,
    STAGES,
    build_counting_warnings,
    check_invariants,
    reference_path,
    sidecar_path,
    summarize,
)

CASES = [(stage, distance) for stage in STAGES for distance in DISTANCES]


@cache
def built(stage: str, distance: int):
    return build_counting_warnings(stage, distance)


@pytest.mark.parametrize("stage,distance", CASES)
def test_circuit_matches_reference(stage, distance):
    circuitry, _ = built(stage, distance)
    reference = stim.Circuit.from_file(reference_path(stage, distance))
    assert str(circuitry.circuit) == str(reference)


@pytest.mark.parametrize("stage,distance", CASES)
def test_sidecar_matches_build(stage, distance):
    circuitry, unrecorded = built(stage, distance)
    stored = json.loads(sidecar_path(stage, distance).read_text())
    assert summarize(circuitry, unrecorded) == stored


@pytest.mark.parametrize("stage,distance", CASES)
def test_sidecar_matches_reference_file(stage, distance):
    reference = stim.Circuit.from_file(reference_path(stage, distance))
    stored = json.loads(sidecar_path(stage, distance).read_text())
    assert reference.num_detectors == stored["detectors"]
    assert reference.num_observables == stored["observables"]
    assert reference.num_measurements == stored["measurements"]


@pytest.mark.parametrize("stage,distance", CASES)
def test_invariants(stage, distance):
    circuitry, _ = built(stage, distance)
    assert check_invariants(circuitry) == []

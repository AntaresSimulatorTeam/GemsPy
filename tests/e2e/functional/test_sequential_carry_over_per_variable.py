# Copyright (c) 2026, RTE (https://www.rte-france.com)
#
# See AUTHORS.txt
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
#
# SPDX-License-Identifier: MPL-2.0
#
# This file is part of the Antares project.

"""
E2E test: per-variable carry-over lengths that differ between components
(``models[].carry-over``), in sequential mode.

Study: the two-cluster thermal study of the heuristic tests, solved as a MILP
(no heuristic), over 0..167 with blocks of 48 timesteps overlapping by 12:

    blocks [0..47], [36..83], [72..119], [108..155], [144..167]

G1 has 8-hour and G2 1-hour minimum up/down durations. The four commitment
variables of the thermal model are carried over for
``max(min_up_duration, min_down_duration)`` timesteps, i.e. 8 for G1 and 1 for
G2; every other variable keeps ``carry-over-length`` (2).

As in ``test_sequential_carry_over_length.py``, what is checked is which
(component, timestep) values are *fixed*, on the carry-over constraints
themselves, plus the solved values they fix.
"""

from typing import Any, Dict, List, Tuple

import pytest

from gems_craft.optim_config.parsing import OptimConfig
from gems_craft.study.study import Study
from gems_runner.session.session import SimulationSession
from gems_runner.simulation.optimization import OptimizationProblem
from gems_runner.simulation.simulation_table import SimulationTable
from tests.e2e.functional.thermal_heuristic_helpers import (
    BASE_MODEL,
    build_thermal_study,
    optim_config_all_models,
)

_COMMITMENT_VARIABLES = [
    "num_units_on",
    "num_units_starting",
    "num_units_stopping",
    "num_units_failing",
]
_BLOCK_LENGTH = 48
_BLOCK_OVERLAP = 12
_CARRY_OVER_LENGTH = 2


def _config(length: str = "max(min_up_duration, min_down_duration)") -> OptimConfig:
    """The settings of the example of #341."""
    return OptimConfig.model_validate(
        {
            "time-scope": {"first-time-step": 0, "last-time-step": 167},
            "resolution": {
                "mode": "sequential-subproblems",
                "block-length": _BLOCK_LENGTH,
                "block-overlap": _BLOCK_OVERLAP,
                "carry-over-length": _CARRY_OVER_LENGTH,
            },
            "models": [
                {
                    "id": BASE_MODEL,
                    "carry-over": {
                        "variables": [
                            {"id": variable, "length": length}
                            for variable in _COMMITMENT_VARIABLES
                        ]
                    },
                    "out-of-bounds-processing": {
                        "constraints": [
                            {"id": "on_units_dynamics", "mode": "drop"},
                            {"id": "min_up_duration_cst", "mode": "drop"},
                            {"id": "min_down_duration_cst", "mode": "drop"},
                        ]
                    },
                }
            ],
        }
    )


def _study() -> Study:
    return build_thermal_study("two_clusters_low_load", "milp")


def _record_blocks(session: SimulationSession) -> List[OptimizationProblem]:
    """The list the solved problem of each block of *session* is appended to,
    in solve order, once *session* runs."""
    problems: List[OptimizationProblem] = []
    run_block = session._run_block

    def spy(*args: Any, **kwargs: Any) -> Any:
        problem, table = run_block(*args, **kwargs)
        problems.append(problem)
        return problem, table

    session._run_block = spy  # type: ignore[assignment]
    return problems


def _solve(
    config: OptimConfig,
) -> Tuple[SimulationTable, List[OptimizationProblem]]:
    """The result table and the solved problem of each block, in solve order."""
    session = SimulationSession(_study(), config)
    problems = _record_blocks(session)
    return session.run(), problems


def _fixed_timesteps(problem: OptimizationProblem) -> Dict[Tuple[str, str], int]:
    """For each (variable, component) carried over into *problem*, the number
    of leading timesteps that are fixed."""
    fixed: Dict[Tuple[str, str], int] = {}
    prefix = "carry_over__"
    for name, constraint in problem.linopy_model.constraints.items():
        if not name.startswith(prefix):
            continue
        variable = name.split("__")[-1]
        active = (constraint.labels >= 0).squeeze("scenario")
        for component in active.coords["component"].values:
            per_time = active.sel(component=component).values.tolist()
            # Only a leading run of timesteps is ever fixed.
            count = sum(per_time)
            assert per_time == [True] * count + [False] * (len(per_time) - count)
            fixed[(variable, str(component))] = count
    return fixed


def _values(
    st: SimulationTable, block: int, component: str, output: str
) -> Dict[int, float]:
    df = st.data
    rows = df[
        (df["block"] == block)
        & (df["component"] == component)
        & (df["output"] == output)
    ]
    return dict(zip(rows["absolute_time_index"].astype(int), rows["value"]))


@pytest.fixture(scope="module")
def solved() -> Tuple[SimulationTable, List[OptimizationProblem]]:
    return _solve(_config())


def test_commitment_variables_are_fixed_per_component(
    solved: Tuple[SimulationTable, List[OptimizationProblem]],
) -> None:
    _, problems = solved
    assert len(problems) == 5
    # The first block fixes nothing.
    assert _fixed_timesteps(problems[0]) == {}
    for problem in problems[1:]:
        fixed = _fixed_timesteps(problem)
        for variable in _COMMITMENT_VARIABLES:
            assert fixed[(variable, "G1")] == 8
            assert fixed[(variable, "G2")] == 1


def test_other_variables_keep_carry_over_length(
    solved: Tuple[SimulationTable, List[OptimizationProblem]],
) -> None:
    _, problems = solved
    for problem in problems[1:]:
        others = {
            key: count
            for key, count in _fixed_timesteps(problem).items()
            if key[0] not in _COMMITMENT_VARIABLES
        }
        assert others  # generation_power, spilled_energy, ...
        assert set(others.values()) == {_CARRY_OVER_LENGTH}


def test_fixed_values_are_those_of_the_previous_block(
    solved: Tuple[SimulationTable, List[OptimizationProblem]],
) -> None:
    st, _ = solved
    shift = _BLOCK_LENGTH - _BLOCK_OVERLAP
    for block in range(1, 5):
        start = block * shift
        for component, length in (("G1", 8), ("G2", 1)):
            previous = _values(st, block - 1, component, "num_units_on")
            current = _values(st, block, component, "num_units_on")
            for timestep in range(start, start + length):
                assert current[timestep] == pytest.approx(previous[timestep])


def test_length_above_the_overlap_fails_before_the_first_block() -> None:
    session = SimulationSession(_study(), _config(length="2 * min_up_duration"))
    problems = _record_blocks(session)
    with pytest.raises(ValueError) as error:
        session.run()
    assert problems == []
    message = str(error.value)
    # The four variables share the length: one error for G1.
    assert (
        f"model '{BASE_MODEL}', variables 'num_units_on', 'num_units_starting', "
        "'num_units_stopping', 'num_units_failing', component 'G1': 'length' "
        "'2 * min_up_duration' evaluates to 16, which is more than "
        "'block-overlap' (12)" in message
    )
    assert message.count("evaluates to") == 1
    # G2: 2 * 1 = 2 fits.
    assert "component 'G2'" not in message


def test_components_split_across_integer_strategies() -> None:
    """In the four-cluster study, the thermal model has G1 relaxed, G3 exact
    and G4 with the accurate heuristic: its integer variables are built per
    group and merged. Each component is still fixed over its own length, to
    its own previous values, after the heuristic's second solve. (Alignment of
    lengths by component label, whatever the order, is tested in
    test_carry_over_lengths.py.)"""
    study = build_thermal_study(
        "four_clusters_mixed_strategies",
        "milp",
        parameter_overrides={"G1": {"min_up_duration": 1, "min_down_duration": 1}},
    )
    shared = optim_config_all_models().model_dump(by_alias=True, exclude_unset=True)
    shared["resolution"] = {
        "mode": "sequential-subproblems",
        "block-length": 12,
        "block-overlap": 6,
        "carry-over-length": 2,
    }
    for model_config in shared["models"]:
        if model_config["id"] == BASE_MODEL:
            model_config["carry-over"] = {
                "variables": [
                    {
                        "id": "num_units_on",
                        "length": "max(min_up_duration, min_down_duration)",
                    }
                ]
            }
    session = SimulationSession(study, OptimConfig.model_validate(shared))
    assert session._apply_heuristics
    problems = _record_blocks(session)
    session.run()

    assert len(problems) == 3  # [0..11], [6..17], [12..23]
    expected = {"G1": 1, "G3": 4, "G4": 2}
    for previous, problem in zip(problems, problems[1:]):
        fixed = _fixed_timesteps(problem)
        assert {c: fixed[("num_units_on", c)] for c in expected} == expected
        before = previous.get_variable_solution(BASE_MODEL, "num_units_on")
        after = problem.get_variable_solution(BASE_MODEL, "num_units_on")
        assert before is not None and after is not None
        for component, length in expected.items():
            assert after.sel(component=component).isel(
                time=slice(0, length)
            ).values == pytest.approx(
                before.sel(component=component).isel(time=slice(6, 6 + length)).values
            )

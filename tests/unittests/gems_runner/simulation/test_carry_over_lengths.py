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

"""Per-component carry-over lengths (``models[].carry-over``): their evaluation
before the first block is solved, and the fixing of each component over its
own length."""

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from gems_craft.expression.expression import literal, param, var
from gems_craft.expression.indexing_structure import IndexingStructure
from gems_craft.model import float_parameter, float_variable, model
from gems_craft.optim_config.carry_over import BINARY_NODES, N_ARY_NODES, UNARY_NODES
from gems_craft.optim_config.parsing import OptimConfig
from gems_craft.study import (
    ConstantData,
    DataBase,
    ScenarioBuilder,
    ScenarioSeriesData,
    Study,
    System,
    TimeSeriesData,
    create_component,
)
from gems_runner.session.session import SimulationSession
from gems_runner.simulation import OptimizationProblem, TimeBlock, build_problem
from gems_runner.simulation.carry_over import (
    _BINARY_FUNCTIONS,
    _N_ARY_FUNCTIONS,
    _UNARY_FUNCTIONS,
    evaluate_carry_over_lengths,
)

_CONSTANT = IndexingStructure(False, False)
_PER_SCENARIO = IndexingStructure(False, True)


def _study(
    durations: Dict[str, Any],
    delay: Any = 1,
    scenario_builder: Optional[ScenarioBuilder] = None,
    delay_group: Optional[str] = None,
    duration_group: Optional[str] = None,
) -> Study:
    """Components named after the keys of *durations*, each with a
    scenario-dependent `duration` (constant, or a list of one value per data
    column; in scenario group *duration_group*, if any) and a
    scenario-independent `delay` (a number, or any data; in scenario group
    *delay_group*, if any)."""
    plant = model(
        id="PLANT",
        parameters=[
            float_parameter("duration", _PER_SCENARIO),
            float_parameter("delay", _CONSTANT),
        ],
        variables=[
            float_variable("gen", lower_bound=literal(0), upper_bound=literal(10)),
            float_variable("on", lower_bound=literal(0), upper_bound=literal(10)),
        ],
        objective_contributions={
            "cost": (var("gen") + var("on")).time_sum().expec(),
        },
    )
    database = DataBase(scenario_builder)
    system = System("carry_over_lengths")
    for component_id, duration in durations.items():
        system.add_component(create_component(model=plant, id=component_id))
        database.add_data(
            component_id,
            "duration",
            (
                ScenarioSeriesData(np.asarray(duration, dtype=float))
                if isinstance(duration, list)
                else ConstantData(duration)
            ),
            scenario_group=duration_group,
        )
        database.add_data(
            component_id,
            "delay",
            delay if not isinstance(delay, (int, float)) else ConstantData(delay),
            scenario_group=delay_group,
        )
    if scenario_builder is None:
        return Study(system, database)
    return Study(system, database, scenario_builder)


def _config(
    variables: List[Dict[str, Any]],
    overlap: int = 6,
    carry_over_length: Optional[int] = None,
    last_time_step: int = 0,
    scenarios: Optional[List[int]] = None,
) -> OptimConfig:
    resolution: Dict[str, Any] = {
        "mode": "sequential-subproblems",
        "block-length": 12,
        "block-overlap": overlap,
    }
    if carry_over_length is not None:
        resolution["carry-over-length"] = carry_over_length
    return OptimConfig.model_validate(
        {
            "time-scope": {"first-time-step": 0, "last-time-step": last_time_step},
            "scenario-scope": {"include": scenarios or [0]},
            "resolution": resolution,
            "models": [{"id": "PLANT", "carry-over": {"variables": variables}}],
        }
    )


def _as_dict(lengths: xr.DataArray) -> Dict[str, int]:
    return {
        str(component): int(lengths.sel(component=component))
        for component in lengths.coords["component"].values
    }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def test_lengths_are_evaluated_per_component() -> None:
    table = evaluate_carry_over_lengths(
        _study({"A": 4, "B": 1}),
        _config(
            [
                {"id": "on", "length": "max(duration, delay)"},
                {"id": "gen", "length": 3},
            ]
        ),
        [0, 1],
    )
    for scenario in (0, 1):
        lengths = table.for_scenario(scenario)
        assert _as_dict(lengths[("PLANT", "on")]) == {"A": 4, "B": 1}
        assert _as_dict(lengths[("PLANT", "gen")]) == {"A": 3, "B": 3}


def test_unlisted_variables_and_models_have_no_entry() -> None:
    table = evaluate_carry_over_lengths(
        _study({"A": 4}), _config([{"id": "on", "length": 2}]), [0]
    )
    assert set(table.lengths) == {("PLANT", "on")}
    assert set(table.for_scenario(0)) == {("PLANT", "on")}


def test_scenario_dependent_parameters_give_lengths_per_scenario() -> None:
    table = evaluate_carry_over_lengths(
        _study({"A": [2, 5, 3], "B": 1}),
        _config([{"id": "on", "length": "duration"}]),
        [0, 2],
    )
    assert table.lengths[("PLANT", "on")].dims == ("component", "scenario")
    assert _as_dict(table.for_scenario(0)[("PLANT", "on")]) == {"A": 2, "B": 1}
    assert _as_dict(table.for_scenario(2)[("PLANT", "on")]) == {"A": 3, "B": 1}


def test_scenario_independent_lengths_have_no_scenario_dimension() -> None:
    table = evaluate_carry_over_lengths(
        _study({"A": [2, 5, 3]}),
        _config([{"id": "on", "length": "delay + 1"}]),
        [0, 1, 2],
    )
    assert table.lengths[("PLANT", "on")].dims == ("component",)
    for scenario in (0, 1, 2):
        assert _as_dict(table.for_scenario(scenario)[("PLANT", "on")]) == {"A": 2}


def test_models_without_carry_over_or_components_are_skipped() -> None:
    config = OptimConfig.model_validate(
        {
            "resolution": {
                "mode": "sequential-subproblems",
                "block-length": 12,
                "block-overlap": 6,
            },
            "models": [
                {"id": "OTHER"},
                {
                    "id": "PLANT",
                    "carry-over": {"variables": [{"id": "on", "length": 2}]},
                },
                {
                    "id": "GHOST",
                    "carry-over": {"variables": [{"id": "x", "length": 1}]},
                },
            ],
        }
    )
    table = evaluate_carry_over_lengths(_study({"A": 4}), config, [0])
    assert set(table.lengths) == {("PLANT", "on")}


def test_scenario_builder_maps_scenarios_to_data_columns() -> None:
    # MC scenario 3 reads column 1, MC scenario 5 column 2.
    builder = ScenarioBuilder(_group_arrays={"durations": np.array([0, 0, 0, 1, 0, 2])})
    study = _study(
        {"A": [7, 4, 2], "B": [0, 1, 5]},
        scenario_builder=builder,
        duration_group="durations",
    )
    table = evaluate_carry_over_lengths(
        study, _config([{"id": "on", "length": "duration"}]), [3, 5]
    )
    assert _as_dict(table.for_scenario(3)[("PLANT", "on")]) == {"A": 4, "B": 1}
    assert _as_dict(table.for_scenario(5)[("PLANT", "on")]) == {"A": 2, "B": 5}


def test_scenario_independent_parameters_are_read_without_a_scenario() -> None:
    """As in build_problem: the scenario group of a scenario-independent
    parameter is not resolved, so a group the scenario builder does not know
    does not fail the run."""
    study = _study(
        {"A": 3}, delay=2, scenario_builder=ScenarioBuilder(), delay_group="unknown"
    )
    table = evaluate_carry_over_lengths(
        study, _config([{"id": "on", "length": "delay"}]), [0]
    )
    assert _as_dict(table.for_scenario(0)[("PLANT", "on")]) == {"A": 2}


def test_each_parameter_is_read_once_per_component(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Not once per scenario, nor once per length that reads it."""
    study = _study({f"C{i}": [1, 2, 3] * 4 for i in range(5)})
    reads: List[Tuple[str, str]] = []
    get_values = study.database.get_values

    def counting(component_id: str, name: str, *args: Any) -> Any:
        reads.append((component_id, name))
        return get_values(component_id, name, *args)

    monkeypatch.setattr(study.database, "get_values", counting)
    evaluate_carry_over_lengths(
        study,
        _config(
            [
                {"id": "on", "length": "max(duration, delay)"},
                {"id": "gen", "length": "duration + delay"},
            ]
        ),
        list(range(12)),
    )
    assert sorted(reads) == sorted(
        (f"C{i}", name) for i in range(5) for name in ("duration", "delay")
    )


@pytest.mark.parametrize(
    "length, problem",
    [
        ("delay / 2", "evaluates to 0.5, which is not an integer"),
        ("delay - 2", "evaluates to -1, which is negative"),
        ("7 * delay", "evaluates to 7, which is more than 'block-overlap' (6)"),
        ("delay + 0.0000001", "evaluates to 1.0000001, which is not an integer"),
        # Neither an integer nor non-negative: reported as not an integer.
        ("-delay - 0.5", "evaluates to -1.5, which is not an integer"),
        # A value that is not finite anywhere is reported, not hidden by min,
        # max or a division.
        ("delay / (delay - 1)", "does not evaluate to a finite number"),
        ("(delay - 1) / (delay - 1)", "does not evaluate to a finite number"),
        ("min(3, delay / (delay - 1))", "does not evaluate to a finite number"),
        ("delay / (delay / (delay - 1))", "does not evaluate to a finite number"),
        ("max(-(delay / (delay - 1)), 1)", "does not evaluate to a finite number"),
        # A literal too large for a float.
        ("min(3, " + "1" * 400 + ")", "does not evaluate to a finite number"),
    ],
)
def test_invalid_lengths_name_model_variable_and_component(
    length: str, problem: str
) -> None:
    # `delay` is scenario-independent: the error names no scenario.
    expected = f"model 'PLANT', variable 'on', component 'A': 'length' '{length}' "
    with pytest.raises(ValueError) as error:
        evaluate_carry_over_lengths(
            _study({"A": 3}), _config([{"id": "on", "length": length}]), [0]
        )
    message = str(error.value)
    assert expected + problem in message
    assert message.count("\n  - ") == 1 and "... and" not in message


@pytest.mark.parametrize(
    "delay, length",
    [(np.inf, "min(delay, 3)"), (1e308, "min(3, delay + delay)")],
)
def test_values_that_are_not_finite_are_reported(delay: float, length: str) -> None:
    with pytest.raises(ValueError, match="does not evaluate to a finite number"):
        evaluate_carry_over_lengths(
            _study({"A": 3}, delay=delay),
            _config([{"id": "on", "length": length}]),
            [0],
        )


def test_a_scenario_independent_error_is_reported_once() -> None:
    with pytest.raises(ValueError) as error:
        evaluate_carry_over_lengths(
            _study({"A": [1, 2, 3]}),
            _config([{"id": "on", "length": "delay - 2"}]),
            [0, 1, 2],
        )
    assert str(error.value).count("evaluates to") == 1


@pytest.mark.parametrize(
    "length, expected",
    [
        # Just above and just below an integer, in floating point.
        ("(0.1 + 0.2) * 10", 3),  # 3.0000000000000004
        ("0.7 / 0.1 - 2", 5),  # 4.999999999999999
        # Within the 1e-9 tolerance, far above rounding errors.
        ("delay + 0.000000000001", 1),
        # round rounds half to even, as the problem builder does: 2 + 1 + 1.
        ("round(2.5) + floor(1.9) + ceil(0.1)", 4),
        ("min(duration, 2) + abs(delay - 3)", 4),
        # Equal to the overlap.
        ("6 * delay", 6),
    ],
)
def test_lengths_are_evaluated_to_integers(length: str, expected: int) -> None:
    table = evaluate_carry_over_lengths(
        _study({"A": 4}), _config([{"id": "on", "length": length}]), [0]
    )
    assert _as_dict(table.for_scenario(0)[("PLANT", "on")]) == {"A": expected}


def test_the_evaluator_knows_every_operator_a_length_may_use() -> None:
    assert set(_UNARY_FUNCTIONS) == set(UNARY_NODES)
    assert set(_BINARY_FUNCTIONS) == set(BINARY_NODES)
    assert set(_N_ARY_FUNCTIONS) == set(N_ARY_NODES)


def test_data_is_checked_before_the_lengths_are_read() -> None:
    """`delay` is declared time-independent but given a time series: the
    builder's message, not a KeyError from the read."""
    with pytest.raises(ValueError, match="Data inconsistency for component: A"):
        evaluate_carry_over_lengths(
            _study({"A": 3}, delay=TimeSeriesData(pd.Series([1.0, 2.0]))),
            _config([{"id": "on", "length": "delay"}]),
            [0],
        )


def test_variables_sharing_a_length_share_its_errors() -> None:
    with pytest.raises(ValueError) as error:
        evaluate_carry_over_lengths(
            _study({"A": 9}),
            _config(
                [
                    {"id": "on", "length": "duration"},
                    {"id": "gen", "length": "duration"},
                ]
            ),
            [0],
        )
    message = str(error.value)
    assert (
        "model 'PLANT', variables 'on', 'gen', component 'A', scenario 0: "
        "'length' 'duration' evaluates to 9" in message
    )
    assert message.count("evaluates to") == 1


def test_invalid_length_in_one_scenario_names_the_scenario() -> None:
    with pytest.raises(ValueError) as error:
        evaluate_carry_over_lengths(
            _study({"A": [2, 9, 3]}),
            _config([{"id": "on", "length": "duration"}]),
            [0, 1, 2],
        )
    message = str(error.value)
    assert "component 'A', scenario 1: 'length' 'duration' evaluates to 9" in message
    assert "scenario 0" not in message and "scenario 2" not in message


def test_many_invalid_lengths_are_counted_after_the_first_ones() -> None:
    with pytest.raises(ValueError) as error:
        evaluate_carry_over_lengths(
            _study({f"C{i}": 7 for i in range(25)}),
            _config(
                [
                    {"id": "on", "length": "duration"},
                    {"id": "gen", "length": "duration + 1"},
                ]
            ),
            [0],
        )
    message = str(error.value)
    assert message.count("evaluates to") == 20
    assert message.endswith("... and 30 more")


# ---------------------------------------------------------------------------
# Fixing in the problem builder
# ---------------------------------------------------------------------------


def _time_window(values: Dict[str, List[float]]) -> xr.DataArray:
    """Carry-over values in the shape `_extract_carry_over` produces."""
    components = list(values)
    length = len(next(iter(values.values())))
    return xr.DataArray(
        np.array([values[c] for c in components])[:, :, np.newaxis],
        dims=["component", "time", "scenario"],
        coords={
            "component": components,
            "time": list(range(length)),
            "scenario": [0],
        },
    )


def test_each_component_is_fixed_over_its_own_length() -> None:
    study = _study({"A": 3, "B": 1})
    problem = build_problem(
        study,
        TimeBlock(1, list(range(6))),
        [0],
        initial_values={
            ("PLANT", "on"): _time_window({"A": [5, 6, 7], "B": [8, 9, 9]}),
            ("PLANT", "gen"): _time_window({"A": [1, 2], "B": [3, 4]}),
        },
        carry_over_lengths={
            ("PLANT", "on"): xr.DataArray(
                [3, 1], dims=["component"], coords={"component": ["A", "B"]}
            )
        },
    )
    labels = problem.linopy_model.constraints["carry_over__PLANT__on"].labels
    active = (labels >= 0).squeeze("scenario")
    assert active.sel(component="A").values.tolist() == [True, True, True]
    assert active.sel(component="B").values.tolist() == [True, False, False]
    # Variables without per-component lengths fix their whole window.
    gen_labels = problem.linopy_model.constraints["carry_over__PLANT__gen"].labels
    assert bool((gen_labels >= 0).all())

    problem.solve(solver_name="highs")
    on = problem.get_variable_solution("PLANT", "on").squeeze("scenario")
    assert on.sel(component="A").values[:3].tolist() == [5, 6, 7]
    # B is fixed at its first timestep only: then free to go to its optimum, 0.
    assert on.sel(component="B").values.tolist() == [8, 0, 0, 0, 0, 0]


@pytest.mark.parametrize(
    "lengths, message",
    [
        (
            xr.DataArray([3], dims=["component"], coords={"component": ["A"]}),
            "has no length for components \\['B'\\]",
        ),
        (
            xr.DataArray([4, 1], dims=["component"], coords={"component": ["A", "B"]}),
            "reaches 4 timesteps, but initial_values\\[\\('PLANT', 'on'\\)\\] has 3",
        ),
        (
            xr.DataArray([[3, 1]], dims=["scenario", "component"]),
            "must have the single dimension 'component'",
        ),
        (
            xr.DataArray(
                [2.5, 1.0], dims=["component"], coords={"component": ["A", "B"]}
            ),
            "must hold integers; got dtype float64",
        ),
        (
            xr.DataArray([3, -1], dims=["component"], coords={"component": ["A", "B"]}),
            "must be >= 0; got -1",
        ),
        (
            xr.DataArray([3, 1], dims=["component"]),
            "must be labelled by component",
        ),
        (
            xr.DataArray(
                [3, 1, 1], dims=["component"], coords={"component": ["A", "B", "B"]}
            ),
            "lists a component more than once",
        ),
    ],
)
def test_lengths_must_match_the_initial_values(
    lengths: xr.DataArray, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        build_problem(
            _study({"A": 3, "B": 1}),
            TimeBlock(1, list(range(6))),
            [0],
            initial_values={
                ("PLANT", "on"): _time_window({"A": [5, 6, 7], "B": [8, 9, 9]})
            },
            carry_over_lengths={("PLANT", "on"): lengths},
        )


# ---------------------------------------------------------------------------
# Through SimulationSession
# ---------------------------------------------------------------------------


def _record_blocks(
    session: SimulationSession,
) -> List[Tuple[int, OptimizationProblem]]:
    """The list the (scenario, solved problem) of every block of *session* is
    appended to, in solve order, once *session* runs."""
    solved: List[Tuple[int, OptimizationProblem]] = []
    run_block = session._run_block

    def spy(*args: Any, **kwargs: Any) -> Any:
        problem, rows = run_block(*args, **kwargs)
        solved.append((kwargs["scenario_ids"][0], problem))
        return problem, rows

    session._run_block = spy  # type: ignore[assignment]
    return solved


def _solve(
    study: Study, config: OptimConfig, output_dir: Optional[Path] = None
) -> List[Tuple[int, OptimizationProblem]]:
    """The (scenario, solved problem) of every block, in solve order."""
    session = SimulationSession(study, config, output_dir=output_dir)
    solved = _record_blocks(session)
    session.run()
    return solved


def _fixed(problem: OptimizationProblem, variable: str) -> Dict[str, int]:
    """Per component, the number of leading timesteps of *variable* fixed in
    *problem*; empty when nothing of it is carried over."""
    name = f"carry_over__PLANT__{variable}"
    if name not in problem.linopy_model.constraints:
        return {}
    active = problem.linopy_model.constraints[name].labels >= 0
    other_dims = [d for d in active.dims if d not in ("component", "time")]
    per_time = active.any(other_dims) if other_dims else active
    return {
        str(component): int(per_time.sel(component=component).sum())
        for component in per_time.coords["component"].values
    }


@pytest.mark.parametrize("stored", [False, True])
def test_each_scenario_fixes_its_own_lengths(stored: bool, tmp_path: Path) -> None:
    """In memory, and with results stored as they are solved (as run_study
    and the command line do)."""
    # Blocks [0..11], [6..17], [12..23]: two blocks receive a carry-over.
    solved = _solve(
        _study({"A": [2, 5], "B": [4, 1]}),
        _config(
            [{"id": "on", "length": "duration"}],
            carry_over_length=3,
            last_time_step=23,
            scenarios=[0, 1],
        ),
        output_dir=tmp_path if stored else None,
    )
    assert [scenario for scenario, _ in solved] == [0, 0, 0, 1, 1, 1]
    expected = {0: {"A": 2, "B": 4}, 1: {"A": 5, "B": 1}}
    for position, (scenario, problem) in enumerate(solved):
        if position % 3 == 0:  # the first block of a scenario fixes nothing
            assert _fixed(problem, "on") == {}
            continue
        assert _fixed(problem, "on") == expected[scenario]
        assert _fixed(problem, "gen") == {"A": 3, "B": 3}


def test_an_invalid_length_in_a_later_scenario_fails_before_any_block() -> None:
    session = SimulationSession(
        _study({"A": [2, 9]}),
        _config(
            [{"id": "on", "length": "duration"}], last_time_step=23, scenarios=[0, 1]
        ),
    )
    solved = _record_blocks(session)
    with pytest.raises(ValueError, match="component 'A', scenario 1: "):
        session.run()
    assert solved == []


def test_the_config_is_validated_before_lengths_are_evaluated() -> None:
    session = SimulationSession(
        _study({"A": 2}), _config([{"id": "missing", "length": "nope"}])
    )
    with pytest.raises(
        ValueError, match="Carry-over variable 'missing' in model 'PLANT': not found"
    ):
        session.run()


def test_listed_variables_are_fixed_with_carry_over_length_zero() -> None:
    solved = _solve(
        _study({"A": 2, "B": 4}),
        _config(
            [{"id": "on", "length": "duration"}],
            carry_over_length=0,
            last_time_step=23,
        ),
    )
    for _, problem in solved[1:]:
        assert _fixed(problem, "on") == {"A": 2, "B": 4}
        assert _fixed(problem, "gen") == {}


def test_length_zero_leaves_a_variable_free() -> None:
    solved = _solve(
        _study({"A": 2, "B": 4}),
        _config(
            [{"id": "on", "length": 0}, {"id": "gen", "length": "duration - 2"}],
            carry_over_length=3,
            last_time_step=23,
        ),
    )
    for _, problem in solved[1:]:
        assert _fixed(problem, "on") == {}
        # A: 0, B: 2. A's rows exist but are all masked.
        assert _fixed(problem, "gen") == {"A": 0, "B": 2}


def test_components_without_initial_values_stay_free() -> None:
    problem = build_problem(
        _study({"A": 3, "B": 1}),
        TimeBlock(1, list(range(6))),
        [0],
        initial_values={("PLANT", "on"): _time_window({"A": [5, 6, 7]})},
        carry_over_lengths={
            ("PLANT", "on"): xr.DataArray(
                [2], dims=["component"], coords={"component": ["A"]}
            )
        },
    )
    assert _fixed(problem, "on") == {"A": 2, "B": 0}


def test_lengths_are_aligned_by_component_label() -> None:
    problem = build_problem(
        _study({"A": 3, "B": 1}),
        TimeBlock(1, list(range(6))),
        [0],
        initial_values={
            ("PLANT", "on"): _time_window({"A": [5, 6, 7], "B": [8, 9, 9]})
        },
        carry_over_lengths={
            ("PLANT", "on"): xr.DataArray(
                [1, 3], dims=["component"], coords={"component": ["B", "A"]}
            )
        },
    )
    assert _fixed(problem, "on") == {"A": 3, "B": 1}

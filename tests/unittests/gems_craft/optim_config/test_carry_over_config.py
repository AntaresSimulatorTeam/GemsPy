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

"""Parsing and validation of ``models[].carry-over`` (sequential mode)."""

from pathlib import Path
from typing import Any, Dict, List, Union

import numpy as np
import pytest
from pydantic import ValidationError

from gems_craft.expression.expression import LiteralNode
from gems_craft.expression.indexing_structure import IndexingStructure
from gems_craft.model.model import Model, model
from gems_craft.model.parameter import float_parameter
from gems_craft.model.variable import float_variable
from gems_craft.optim_config.carry_over import parse_carry_over_length
from gems_craft.optim_config.parsing import OptimConfig, load_optim_config
from gems_craft.optim_config.validation import validate_optim_config
from gems_craft.study.system import System, create_component

_SEQUENTIAL = {
    "mode": "sequential-subproblems",
    "block-length": 48,
    "block-overlap": 12,
    "carry-over-length": 2,
}


def _config(
    variables: List[Dict[str, Any]],
    resolution: Union[Dict[str, Any], None] = None,
    model_id: str = "thermal",
) -> OptimConfig:
    return OptimConfig.model_validate(
        {
            "resolution": _SEQUENTIAL if resolution is None else resolution,
            "models": [{"id": model_id, "carry-over": {"variables": variables}}],
        }
    )


def _thermal_model() -> Model:
    return model(
        id="thermal",
        parameters=[
            float_parameter("min_up_duration", IndexingStructure(False, False)),
            float_parameter("min_down_duration", IndexingStructure(False, True)),
            float_parameter("p_max", IndexingStructure(True, False)),
        ],
        variables=[
            float_variable("num_units_on", structure=IndexingStructure(True, True)),
            float_variable("capacity", structure=IndexingStructure(False, False)),
            float_variable("generation", structure=IndexingStructure(True, False)),
            float_variable("reserve", structure=IndexingStructure(False, True)),
        ],
    )


def _system() -> System:
    system = System("carry_over")
    system.add_component(create_component(model=_thermal_model(), id="G1"))
    return system


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def test_integer_and_expression_lengths_are_parsed() -> None:
    config = _config(
        [
            {"id": "num_units_on", "length": 8},
            {"id": "num_units_starting", "length": "max(a, b)"},
        ]
    )
    carry_over = config.models[0].carry_over
    assert carry_over is not None
    assert [(v.id, v.length) for v in carry_over.variables] == [
        ("num_units_on", 8),
        ("num_units_starting", "max(a, b)"),
    ]


def test_carry_over_is_optional() -> None:
    config = OptimConfig.model_validate(
        {"resolution": _SEQUENTIAL, "models": [{"id": "thermal"}]}
    )
    assert config.models[0].carry_over is None


@pytest.mark.parametrize("length", [True, 2.5, 8.0, None, [8]])
def test_length_must_be_an_integer_or_a_string(length: object) -> None:
    with pytest.raises(ValidationError, match="must be an integer or an expression"):
        _config([{"id": "num_units_on", "length": length}])


def test_numpy_integer_length_accepted() -> None:
    config = _config([{"id": "num_units_on", "length": np.int64(3)}])
    carry_over = config.models[0].carry_over
    assert carry_over is not None
    length = carry_over.variables[0].length
    assert length == 3 and type(length) is int


def test_negative_integer_length_rejected() -> None:
    with pytest.raises(ValidationError, match="'length' must be >= 0, got -1"):
        _config([{"id": "num_units_on", "length": -1}])


def test_empty_expression_rejected() -> None:
    with pytest.raises(ValidationError, match="'length' must not be empty"):
        _config([{"id": "num_units_on", "length": "  "}])


def test_variable_listed_twice_rejected() -> None:
    with pytest.raises(
        ValidationError,
        match="model 'thermal': 'carry-over' lists 'num_units_on' more than once",
    ):
        _config(
            [
                {"id": "num_units_on", "length": 1},
                {"id": "num_units_on", "length": 2},
            ]
        )


def test_variable_listed_three_times_reported_once() -> None:
    with pytest.raises(ValidationError) as error:
        _config([{"id": "num_units_on", "length": 1}] * 3)
    assert str(error.value).count("more than once") == 1


def test_duplicate_and_too_long_lengths_reported_together() -> None:
    with pytest.raises(ValidationError) as error:
        _config(
            [
                {"id": "num_units_on", "length": 1},
                {"id": "num_units_on", "length": 1},
                {"id": "num_units_starting", "length": 99},
            ]
        )
    message = str(error.value)
    assert "lists 'num_units_on' more than once" in message
    assert "variable 'num_units_starting': 'length' (99) must be <=" in message


def test_unknown_key_rejected() -> None:
    with pytest.raises(ValidationError, match="lenght"):
        _config([{"id": "num_units_on", "length": 1, "lenght": 2}])


def test_variable_listed_in_two_entries_of_the_same_model_rejected() -> None:
    with pytest.raises(
        ValidationError, match="model 'thermal': 'carry-over' lists 'on' more than once"
    ):
        OptimConfig.model_validate(
            {
                "resolution": _SEQUENTIAL,
                "models": [
                    {
                        "id": "thermal",
                        "carry-over": {"variables": [{"id": "on", "length": 8}]},
                    },
                    {
                        "id": "thermal",
                        "carry-over": {"variables": [{"id": "on", "length": 3}]},
                    },
                ],
            }
        )


def test_carry_over_is_loaded_from_yaml(tmp_path: Path) -> None:
    (tmp_path / "optim-config.yml").write_text("""
resolution:
  mode: sequential-subproblems
  block-length: 48
  block-overlap: 12
models:
  - id: thermal
    carry-over:
      variables:
        - id: num_units_on
          length: max(min_up_duration, min_down_duration)
        - id: num_units_starting
          length: 8
        - id: num_units_stopping
          length: "8"
""")
    config = load_optim_config(tmp_path / "optim-config.yml")
    assert config is not None
    carry_over = config.models[0].carry_over
    assert carry_over is not None
    assert [v.length for v in carry_over.variables] == [
        "max(min_up_duration, min_down_duration)",
        8,
        "8",
    ]


def test_integer_length_bounded_by_smallest_overlap() -> None:
    _config([{"id": "num_units_on", "length": 12}])  # == block-overlap
    with pytest.raises(
        ValidationError,
        match="model 'thermal', variable 'num_units_on': 'length' \\(13\\) must "
        "be <= 'block-overlap' \\(12\\)",
    ):
        _config([{"id": "num_units_on", "length": 13}])


def test_expression_length_not_bounded_at_load_time() -> None:
    # Evaluated per component before the first block is solved.
    _config([{"id": "num_units_on", "length": "100 * min_up_duration"}])


@pytest.mark.parametrize(
    "resolution",
    [
        {"mode": "frontal"},
        {"mode": "parallel-subproblems", "block-length": 24},
        {"mode": "benders-decomposition"},
    ],
)
def test_carry_over_rejected_outside_sequential(resolution: Dict[str, Any]) -> None:
    with pytest.raises(
        ValidationError,
        match="'carry-over' \\(models 'thermal'\\) only applies to mode "
        "'sequential-subproblems'",
    ):
        _config([{"id": "num_units_on", "length": 0}], resolution=resolution)


def test_empty_carry_over_rejected_outside_sequential() -> None:
    with pytest.raises(ValidationError, match="'carry-over'"):
        OptimConfig.model_validate(
            {"models": [{"id": "thermal", "carry-over": {"variables": []}}]}
        )


# ---------------------------------------------------------------------------
# Expressions
# ---------------------------------------------------------------------------


def test_integer_length_is_a_literal() -> None:
    parsed = parse_carry_over_length(8, _thermal_model())
    assert isinstance(parsed.expression, LiteralNode)
    assert parsed.expression.value == 8
    assert parsed.parameters == frozenset()
    assert not parsed.scenario_dependent


@pytest.mark.parametrize(
    "length, parameters, scenario_dependent",
    [
        ("min_up_duration + 1", {"min_up_duration"}, False),
        (
            "max(min_up_duration, min_down_duration)",
            {"min_up_duration", "min_down_duration"},
            True,
        ),
        ("3", set(), False),
    ],
)
def test_parameters_and_scenario_dependence(
    length: str, parameters: set, scenario_dependent: bool
) -> None:
    parsed = parse_carry_over_length(length, _thermal_model())
    assert parsed.parameters == parameters
    assert parsed.scenario_dependent == scenario_dependent


@pytest.mark.parametrize(
    "length",
    [
        "min_up_duration",
        "max(min_up_duration, min_down_duration)",
        "min(min_up_duration, 3) + 1",
        "ceil(min_up_duration / 2) * 2 - 1",
        "floor(abs(-min_up_duration)) + round(0.4)",
        "-min_up_duration + 10",
        "4",
    ],
)
def test_allowed_expressions(length: str) -> None:
    parse_carry_over_length(length, _thermal_model())


@pytest.mark.parametrize(
    "length, message",
    [
        ("num_units_on", "variable 'num_units_on' is not allowed"),
        ("p_max", "parameter 'p_max' must be declared 'time-dependent: false'"),
        ("min_up_duration ^ 2", "'\\^' is not allowed"),
        ("sum(min_up_duration)", "a time sum is not allowed"),
        ("min_up_duration[t-1]", "a time shift is not allowed"),
        ("expec(min_down_duration)", "a scenario operator is not allowed"),
        ("unknown_parameter", "does not parse"),
        ("max(min_up_duration,", "does not parse"),
        ("max()", "max\\(\\) needs at least one argument"),
        ("min()", "min\\(\\) needs at least one argument"),
        ("lower_bound(num_units_on)", "a variable bound is not allowed"),
        ("upper_bound(num_units_on)", "a variable bound is not allowed"),
        ("min_up_duration[2]", "a time index is not allowed"),
        ("min_up_duration >= 1", "a comparison is not allowed"),
        ("sum_connections(port.field)", "a port field sum is not allowed"),
        ("reduced_cost(num_units_on)", "a solver output is not allowed"),
    ],
)
def test_rejected_expressions(length: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_carry_over_length(length, _thermal_model())


# ---------------------------------------------------------------------------
# validate_optim_config
# ---------------------------------------------------------------------------


def test_valid_carry_over_passes_validation() -> None:
    validate_optim_config(
        _config(
            [
                {"id": "num_units_on", "length": "max(min_up_duration, 1)"},
            ]
        ),
        _system(),
    )


def test_validation_reports_every_carry_over_error() -> None:
    config = _config(
        [
            {"id": "missing_variable", "length": 1},
            {"id": "capacity", "length": 1},
            {"id": "num_units_on", "length": "p_max"},
        ]
    )
    with pytest.raises(ValueError) as error:
        validate_optim_config(config, _system())
    message = str(error.value)
    assert "Carry-over variable 'missing_variable' in model 'thermal': not found" in (
        message
    )
    assert (
        "Carry-over variable 'capacity' in model 'thermal': the variable is "
        "time-independent" in message
    )
    assert (
        "Carry-over variable 'num_units_on' in model 'thermal': 'length' "
        "'p_max': parameter 'p_max' must be declared 'time-dependent: false'" in message
    )


def test_time_dependent_scenario_independent_variable_accepted() -> None:
    validate_optim_config(_config([{"id": "generation", "length": 1}]), _system())


def test_time_independent_scenario_dependent_variable_rejected() -> None:
    with pytest.raises(ValueError, match="'reserve' .*: the variable is time-indep"):
        validate_optim_config(_config([{"id": "reserve", "length": 1}]), _system())


def test_length_of_unknown_variable_still_checked() -> None:
    with pytest.raises(ValueError) as error:
        validate_optim_config(_config([{"id": "nope", "length": "unknown"}]), _system())
    message = str(error.value)
    assert "'nope' in model 'thermal': not found" in message
    assert "'nope' in model 'thermal': 'length' 'unknown' does not parse" in message


def test_carry_over_of_unknown_model_reported() -> None:
    config = _config([{"id": "num_units_on", "length": 1}], model_id="other")
    with pytest.raises(ValueError, match="Model 'other' not found in system"):
        validate_optim_config(config, _system())

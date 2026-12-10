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

from typing import Any, Dict, List, Optional

import pytest
from pydantic import ValidationError

from gems_craft.expression import literal, var
from gems_craft.expression.indexing_structure import IndexingStructure
from gems_craft.model.constraint import Constraint
from gems_craft.model.model import Model, model
from gems_craft.model.variable import float_variable
from gems_craft.optim_config.parsing import (
    OptimConfig,
    ResolutionConfig,
    ResolutionMode,
)
from gems_craft.optim_config.validation import validate_optim_config
from gems_craft.study.system import System, create_component

_BENDERS = ResolutionMode.BENDERS_DECOMPOSITION

# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def test_split_by_parsed_from_yaml_keys() -> None:
    cfg = ResolutionConfig.model_validate(
        {
            "mode": "benders-decomposition",
            "block-length": 168,
            "split-by": [{"set": "year"}, {"property": "region"}],
        }
    )
    assert [(a.set_id, a.property_id) for a in cfg.split_by] == [
        ("year", None),
        (None, "region"),
    ]


@pytest.mark.parametrize("entry", [{}, {"set": "year", "property": "region"}])
def test_split_by_entry_needs_exactly_one_axis(entry: Dict[str, str]) -> None:
    with pytest.raises(ValidationError, match="exactly one of 'set' or 'property'"):
        ResolutionConfig.model_validate(
            {"mode": "benders-decomposition", "split-by": [entry]}
        )


def test_split_by_axis_listed_twice_rejected() -> None:
    with pytest.raises(
        ValidationError, match="split-by: property 'region' listed twice"
    ):
        ResolutionConfig.model_validate(
            {
                "mode": "benders-decomposition",
                "split-by": [{"property": "region"}, {"property": "region"}],
            }
        )


@pytest.mark.parametrize("mode", [m for m in ResolutionMode if m != _BENDERS])
def test_split_by_rejected_outside_benders(mode: ResolutionMode) -> None:
    with pytest.raises(ValidationError, match="'split-by' only applies to mode"):
        ResolutionConfig.model_validate(
            {
                "mode": mode.value,
                "block-length": 10,
                "split-by": [{"property": "region"}],
            }
        )


# ---------------------------------------------------------------------------
# Validation against the system
# ---------------------------------------------------------------------------


_CONSTANT = IndexingStructure(False, False)


def _model(
    structure: IndexingStructure = IndexingStructure(True, True),
    with_constraint_and_objective: bool = False,
) -> Model:
    """Model 'm' with a variable 'x', optionally a constraint 'c' and an
    objective contribution 'o' on it."""
    extra: Dict[str, Any] = {}
    if with_constraint_and_objective:
        extra = {
            "constraints": [Constraint(name="c", expression=var("x") >= literal(0))],
            "objective_contributions": {"o": var("x")},
        }
    return model(id="m", variables=[float_variable("x", structure=structure)], **extra)


def _decomposition(**locations: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    """Decomposition of model 'm', e.g. ``variables=[{"id": "x", "location": "master"}]``."""
    sections = {key.replace("_", "-"): value for key, value in locations.items()}
    return [{"id": "m", "model-decomposition": sections}]


def _loc(element_id: str, location: str) -> List[Dict[str, str]]:
    return [{"id": element_id, "location": location}]


def _validate(
    resolution: Dict[str, Any],
    models: List[Model],
    properties: Optional[Dict[str, str]] = None,
    global_sets: Optional[Dict[str, Any]] = None,
    decomposition: Optional[List[Dict[str, Any]]] = None,
) -> None:
    config = OptimConfig.model_validate(
        {
            "resolution": {"mode": "benders-decomposition", **resolution},
            "models": decomposition or [],
        }
    )
    system = System(id="test", global_sets=global_sets or {})
    for i, m in enumerate(models):
        system.add_component(
            create_component(model=m, id=f"c{i}", properties=properties)
        )
    validate_optim_config(config, system)


def test_valid_split_by_passes() -> None:
    _validate(
        {"block-length": 2, "split-by": [{"set": "year"}, {"property": "region"}]},
        [_model(IndexingStructure(True, True, frozenset({"year"})))],
        properties={"region": "fr"},
        global_sets={"year": ("2030", "2040")},
    )


def test_split_by_set_must_be_global() -> None:
    with pytest.raises(ValueError, match="split-by: 'year' is not a global set"):
        _validate({"split-by": [{"set": "year"}]}, [_model()])


def test_split_by_property_must_be_set_on_subproblem_components() -> None:
    with pytest.raises(ValueError, match="component 'c0' has no property 'region'"):
        _validate({"split-by": [{"property": "region"}]}, [_model()])


def test_split_by_property_not_required_on_master_only_components() -> None:
    _validate(
        {"split-by": [{"property": "region"}]},
        [_model(_CONSTANT, with_constraint_and_objective=True)],
        decomposition=_decomposition(
            variables=_loc("x", "master"),
            constraints=_loc("c", "master"),
            objective_contributions=_loc("o", "master"),
        ),
    )


@pytest.mark.parametrize(
    "decomposition",
    [
        pytest.param(
            _decomposition(
                variables=_loc("x", "master-and-subproblems"),
                constraints=_loc("c", "master"),
                objective_contributions=_loc("o", "master"),
            ),
            id="variable-in-master-and-subproblems",
        ),
        pytest.param(
            _decomposition(
                variables=_loc("x", "master"),
                objective_contributions=_loc("o", "master"),
            ),
            id="constraint-in-subproblems-by-default",
        ),
        pytest.param(
            _decomposition(
                variables=_loc("x", "master"),
                constraints=_loc("c", "master"),
            ),
            id="objective-in-subproblems-by-default",
        ),
    ],
)
def test_split_by_property_required_when_any_element_in_subproblems(
    decomposition: List[Dict[str, Any]],
) -> None:
    with pytest.raises(ValueError, match="component 'c0' has no property 'region'"):
        _validate(
            {"split-by": [{"property": "region"}]},
            [_model(_CONSTANT, with_constraint_and_objective=True)],
            decomposition=decomposition,
        )


@pytest.mark.parametrize("location", ["master", "master-and-subproblems"])
@pytest.mark.parametrize(
    "structure", [IndexingStructure(True, True), _CONSTANT], ids=["time", "constant"]
)
def test_master_variable_need_not_depend_on_split_axes(
    location: str, structure: IndexingStructure
) -> None:
    _validate(
        {"block-length": 2, "split-by": [{"set": "year"}]},
        [_model(structure)],
        global_sets={"year": ("2030",)},
        decomposition=_decomposition(variables=_loc("x", location)),
    )


@pytest.mark.parametrize(
    "resolution, structure, axis",
    [
        ({}, IndexingStructure(True, False), "scenario"),
        ({"block-length": 2}, IndexingStructure(False, True), "time"),
        (
            {"split-by": [{"set": "year"}]},
            IndexingStructure(True, True),
            "set 'year'",
        ),
    ],
)
def test_subproblem_variable_must_depend_on_each_split_axis(
    resolution: Dict[str, Any], structure: IndexingStructure, axis: str
) -> None:
    with pytest.raises(
        ValueError,
        match=f"Variable 'x' of model 'm' does not depend on {axis}: "
        "place it in master or master-and-subproblems",
    ):
        _validate(resolution, [_model(structure)], global_sets={"year": ("2030",)})


def test_one_error_per_missing_axis() -> None:
    with pytest.raises(ValueError) as excinfo:
        _validate({"block-length": 2}, [_model(_CONSTANT)])
    message = str(excinfo.value)
    assert "Variable 'x' of model 'm' does not depend on scenario" in message
    assert "Variable 'x' of model 'm' does not depend on time" in message


def test_time_not_split_without_block_length() -> None:
    _validate({}, [_model(IndexingStructure(False, True))])

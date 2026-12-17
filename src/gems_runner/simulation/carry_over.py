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

"""Evaluation of the lengths of ``models[].carry-over`` (sequential mode).

The lengths are evaluated for every component and scenario before the first
block is solved, so that a length that does not fit fails the run before any
solve rather than after hours of it.

Evaluation is vectorized: each parameter a length reads is fetched once per
component, for all scenarios at once, and each distinct length of a model is
evaluated once with numpy over ``(component, scenario)``. Lengths are stored as
``int32``: they never exceed the overlap.
"""

from dataclasses import dataclass
from functools import reduce
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import xarray as xr

from gems_craft.expression.expression import (
    AbsNode,
    AdditionNode,
    BinaryOperatorNode,
    CeilNode,
    DivisionNode,
    ExpressionNode,
    FloorNode,
    LiteralNode,
    MaxNode,
    MinNode,
    MultiplicationNode,
    NegationNode,
    ParameterNode,
    RoundNode,
    UnaryOperatorNode,
)
from gems_craft.model.model import Model
from gems_craft.optim_config.carry_over import CarryOverLength, parse_carry_over_length
from gems_craft.optim_config.parsing import OptimConfig
from gems_craft.study.study import Study
from gems_craft.study.validation import check_data_requirements

CarryOverLengths = Dict[Tuple[str, str], xr.DataArray]
"""The lengths of one scenario: per ``(model_id, variable)``, the number of
leading timesteps fixed for each component, as an integer ``xr.DataArray``
over the ``component`` dimension."""

# Errors listed in full before the rest is only counted.
_MAX_LISTED_ERRORS = 20
# Distance to the nearest integer up to which a length counts as that integer:
# `(0.1 + 0.2) * 10` (3.0000000000000004) is 3.
_TOLERANCE = 1e-9
_LENGTH_DTYPE = np.int32


@dataclass(frozen=True)
class CarryOverLengthTable:
    """The lengths of ``models[].carry-over`` for all the scenarios of a run.

    Per ``(model_id, variable)``, an integer ``xr.DataArray`` over
    ``component``, plus ``scenario`` (MC scenario ids) for a length that
    reads a scenario-dependent parameter. Unlisted variables have no entry:
    they keep ``resolution.carry-over-length``."""

    lengths: Dict[Tuple[str, str], xr.DataArray]

    def for_scenario(self, scenario: int) -> CarryOverLengths:
        """The lengths of MC scenario *scenario*."""
        return {
            key: (
                array.sel(scenario=scenario, drop=True)
                if "scenario" in array.dims
                else array
            )
            for key, array in self.lengths.items()
        }


def evaluate_carry_over_lengths(
    study: Study, optim_config: OptimConfig, scenario_ids: List[int]
) -> CarryOverLengthTable:
    """The lengths of ``models[].carry-over`` for every component and every
    scenario of *scenario_ids*.

    Each length must be an integer in ``[0, smallest overlap]``. Raises
    ``ValueError`` naming the model, variables, component and, for a length
    that depends on the scenario, scenario of every length that is not.
    """
    lengths: Dict[Tuple[str, str], xr.DataArray] = {}
    if not any(model.carry_over is not None for model in optim_config.models):
        return CarryOverLengthTable(lengths)
    # Lengths are read before the first block is built: check the data as the
    # builder would, so that a mismatch gets the builder's message.
    check_data_requirements(study)
    errors = _Errors(
        optim_config.resolution.smallest_overlap,
        optim_config.resolution.smallest_overlap_label,
    )
    for model_config in optim_config.models:
        if model_config.carry_over is None:
            continue
        components = study.model_components.get(model_config.id, [])
        if not components:
            continue
        model = study.models[model_config.id]
        component_ids = [component.id for component in components]
        reader = _ParameterReader(study, model, component_ids, scenario_ids)
        # Variables sharing a length (e.g. the four commitment variables of a
        # thermal model) share its evaluation and its errors.
        variables_by_length: Dict[Union[int, str], List[str]] = {}
        for variable_config in model_config.carry_over.variables:
            variables_by_length.setdefault(variable_config.length, []).append(
                variable_config.id
            )
        for length, variable_ids in variables_by_length.items():
            parsed = parse_carry_over_length(length, model)
            values = _evaluate_length(parsed, reader)
            rounded = _check_lengths(
                values,
                errors,
                _Location(
                    model_config.id,
                    variable_ids,
                    component_ids,
                    scenario_ids if parsed.scenario_dependent else None,
                    length,
                ),
            )
            if parsed.scenario_dependent:
                array = xr.DataArray(
                    rounded,
                    dims=["component", "scenario"],
                    coords={"component": component_ids, "scenario": scenario_ids},
                )
            else:
                array = xr.DataArray(
                    rounded[:, 0],
                    dims=["component"],
                    coords={"component": component_ids},
                )
            for variable_id in variable_ids:
                lengths[(model_config.id, variable_id)] = array
    errors.raise_if_any()
    return CarryOverLengthTable(lengths)


class _ParameterReader:
    """The values of the time-independent parameters of the components of one
    model, each read once, for all components and scenarios: an array of shape
    ``(component, 1)``, or ``(component, scenario)`` for a scenario-dependent
    parameter.

    Parameters are read as ``build_problem`` reads them: a scenario-independent
    parameter without a scenario, so that its scenario group is not resolved.
    Values that are not finite are read as ``nan``, so that they cannot vanish
    in ``min`` or ``max``."""

    def __init__(
        self,
        study: Study,
        model: Model,
        component_ids: List[str],
        scenario_ids: List[int],
    ) -> None:
        self._database = study.database
        self._model = model
        self.component_ids = component_ids
        self.scenario_ids = scenario_ids
        self._values: Dict[str, np.ndarray] = {}

    def values(self, name: str) -> np.ndarray:
        if name not in self._values:
            per_scenario = self._model.parameters[name].structure.scenario
            scenarios = self.scenario_ids if per_scenario else None
            width = len(self.scenario_ids) if per_scenario else 1
            array = np.empty((len(self.component_ids), width), dtype=float)
            for row, component_id in enumerate(self.component_ids):
                # One read per component, for all scenarios; a single value
                # fills the row.
                array[row] = self._database.get_values(
                    component_id, name, None, scenarios
                )
            self._values[name] = _nan_if_not_finite(array)
        return self._values[name]


def _evaluate_length(parsed: CarryOverLength, reader: _ParameterReader) -> np.ndarray:
    """*parsed* for every component (rows) and scenario (columns; a single
    column when it reads no scenario-dependent parameter), as floats.

    A value that is not finite anywhere in the expression (a division by zero,
    an overflow, a parameter that is not finite) becomes ``nan``, which every
    operator keeps and the checks report: ``min(3, 1 / 0)`` is not 3."""
    columns = len(reader.scenario_ids) if parsed.scenario_dependent else 1
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = _evaluate(parsed.expression, reader)
    return np.broadcast_to(result, (len(reader.component_ids), columns))


def _evaluate(node: ExpressionNode, reader: _ParameterReader) -> np.ndarray:
    """Numpy evaluation of the nodes a length may use (checked by
    ``parse_carry_over_length``). ``round`` rounds half to even, as the
    problem builder does."""
    node_type = type(node)
    if isinstance(node, LiteralNode):
        return np.asarray(node.value, dtype=float)
    if isinstance(node, ParameterNode):
        return reader.values(node.name)
    if node_type in _UNARY_FUNCTIONS and isinstance(node, UnaryOperatorNode):
        return _UNARY_FUNCTIONS[node_type](_evaluate(node.operand, reader))
    if node_type in _BINARY_FUNCTIONS and isinstance(node, BinaryOperatorNode):
        return _nan_if_not_finite(
            _BINARY_FUNCTIONS[node_type](
                _evaluate(node.left, reader), _evaluate(node.right, reader)
            )
        )
    if node_type in _N_ARY_FUNCTIONS and isinstance(
        node, (AdditionNode, MaxNode, MinNode)
    ):
        operands = [_evaluate(operand, reader) for operand in node.operands]
        return _nan_if_not_finite(reduce(_N_ARY_FUNCTIONS[node_type], operands))
    raise TypeError(f"{node_type.__name__} cannot be in a carry-over length")


def _nan_if_not_finite(values: np.ndarray) -> np.ndarray:
    """*values*, with ``nan`` for ``inf`` and ``-inf``. ``nan`` survives every
    operator, ``min`` and ``max`` included; ``inf`` does not (``1 / inf`` is
    0)."""
    values = np.asarray(values, dtype=float)
    infinite = np.isinf(values)
    if not infinite.any():
        return values
    values = values.copy()
    values[infinite] = np.nan
    return values


# The operators of gems_craft's UNARY_NODES, BINARY_NODES and N_ARY_NODES:
# a test checks that they match.
_UNARY_FUNCTIONS: Dict[type, Callable[[np.ndarray], np.ndarray]] = {
    NegationNode: np.negative,
    FloorNode: np.floor,
    CeilNode: np.ceil,
    AbsNode: np.abs,
    RoundNode: np.round,
}
_BINARY_FUNCTIONS: Dict[type, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    MultiplicationNode: np.multiply,
    DivisionNode: np.divide,
}
# Addition can overflow; `max` and `min` keep `nan` (np.maximum, not np.fmax).
_N_ARY_FUNCTIONS: Dict[type, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    AdditionNode: np.add,
    MaxNode: np.maximum,
    MinNode: np.minimum,
}


@dataclass(frozen=True)
class _Location:
    """Where a length comes from, to name it in errors."""

    model_id: str
    variable_ids: List[str]
    component_ids: List[str]
    # None for a length that does not depend on the scenario.
    scenario_ids: Optional[List[int]]
    length: Union[int, str]

    def describe(self, row: int, column: int) -> str:
        variables = ", ".join(f"'{variable_id}'" for variable_id in self.variable_ids)
        noun = "variable" if len(self.variable_ids) == 1 else "variables"
        where = (
            f"model '{self.model_id}', {noun} {variables}, "
            f"component '{self.component_ids[row]}'"
        )
        if self.scenario_ids is not None:
            where += f", scenario {self.scenario_ids[column]}"
        return f"{where}: 'length' {self.length!r}"


def _check_lengths(
    values: np.ndarray, errors: "_Errors", location: _Location
) -> np.ndarray:
    """*values* rounded to ``int32``, after adding to *errors* those that are
    not finite, not integers, negative or above the bound of *errors*.

    Few full-size temporaries: at 10k components and 1000 scenarios each one
    is 80 MB."""
    finite = np.isfinite(values)
    # `work` is a copy: *values* may be a parameter's cached values.
    work = np.where(finite, values, 0.0)
    rounded = np.round(work)
    # The distance to the nearest integer, computed in place.
    np.subtract(work, rounded, out=work)
    np.abs(work, out=work)
    valid = np.less_equal(work, _TOLERANCE)
    del work
    valid &= finite
    valid &= rounded >= 0
    valid &= rounded <= errors.bound
    if not valid.all():
        invalid_positions = np.argwhere(~valid)
        listed = invalid_positions[: errors.room]
        for row, column in listed:
            value = float(values[row, column])
            nearest = float(rounded[row, column])
            if not finite[row, column]:
                problem = "which is not a finite number"
            elif abs(value - nearest) > _TOLERANCE:
                problem = "which is not an integer"
            elif nearest < 0:
                problem = "which is negative"
            else:
                problem = f"which is more than {errors.bound_label}"
            errors.add(
                f"{location.describe(int(row), int(column))} evaluates to "
                f"{_format(value)}, {problem}"
            )
        errors.count_unlisted(len(invalid_positions) - len(listed))
    # Clipped so that the cast never overflows; any value clipped is an error.
    np.clip(rounded, 0, errors.bound, out=rounded)
    return rounded.astype(_LENGTH_DTYPE)


def _format(value: float) -> str:
    """*value* in full, so that `4.0000001` does not read as 4."""
    if np.isfinite(value) and value == round(value):
        return str(int(round(value)))
    return repr(value)


class _Errors:
    """The errors of lengths above *bound*, or otherwise invalid: the first in
    full, the others only counted."""

    def __init__(self, bound: int, bound_label: str) -> None:
        self.bound = bound
        self.bound_label = bound_label
        self._listed: List[str] = []
        self._unlisted = 0

    @property
    def room(self) -> int:
        """How many more errors are listed in full."""
        return max(_MAX_LISTED_ERRORS - len(self._listed), 0)

    def add(self, message: str) -> None:
        self._listed.append(message)

    def count_unlisted(self, number: int) -> None:
        self._unlisted += number

    def raise_if_any(self) -> None:
        if not self._listed:
            return
        listed = list(self._listed)
        if self._unlisted:
            listed.append(f"... and {self._unlisted} more")
        raise ValueError(
            "Invalid carry-over lengths:\n"
            + "\n".join(f"  - {error}" for error in listed)
        )

# Copyright (c) 2024, RTE (https://www.rte-france.com)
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
Extra output storage and vectorized evaluation.

Provides :class:`ExtraOutput` for storing post-solve expression values and
:class:`VectorizedExtraOutputBuilder`, a concrete subclass of
:class:`~gems_runner.simulation.vectorized_builder.VectorizedBuilderBase` that
resolves ``VariableNode`` to an ``xr.DataArray`` of solved values, enabling
nonlinear operations (products of variables, floor, ceil, min, max) that
are not permitted during pre-solve constraint building.

Port arrays for ``sum_connections`` support are built by calling
:func:`~gems_runner.simulation.optimization.build_port_arrays` with a
:class:`VectorizedExtraOutputBuilder` factory.
"""

import functools
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterator, Mapping, Optional, Tuple, cast

import numpy as np
import xarray as xr

from gems_craft.expression.expression import (
    Comparator,
    ComparisonNode,
    DualNode,
    LowerBoundNode,
    ReducedCostNode,
    UpperBoundNode,
    VariableNode,
)
from gems_craft.expression.visitor import visit
from gems_runner.simulation.vectorized_builder import VectorizedBuilderBase


@dataclass
class ExtraOutput:
    """
    Stores a post-solve extra output expression as a vectorized xr.DataArray
    with dims ⊆ {component, time, scenario}.
    """

    _name: str
    _data: Optional[xr.DataArray] = field(init=False, default=None)
    ignore: bool = field(default=False, init=False)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ExtraOutput):
            return NotImplemented
        return self.is_close(other, rel_tol=0.0, abs_tol=0.0)

    def is_close(
        self,
        other: "ExtraOutput",
        *,
        rel_tol: float = 1.0e-9,
        abs_tol: float = 0.0,
    ) -> bool:
        if not isinstance(other, ExtraOutput):
            return NotImplemented  # type: ignore[return-value]
        if self.ignore or other.ignore:
            return True
        if (self._data is None) != (other._data is None):
            return False
        if self._data is None:
            return True
        assert other._data is not None  # narrowing: both non-None by checks above
        try:
            lhs, rhs = xr.align(self._data, other._data, join="exact")
        except ValueError:
            return False
        return bool(np.allclose(lhs.values, rhs.values, rtol=rel_tol, atol=abs_tol))

    def __str__(self) -> str:
        return f"{self._name} : {self._data!r} {'(ignored)' if self.ignore else ''}"


class LazyArrays(Mapping[Tuple[str, str], xr.DataArray]):
    """Arrays computed by *load* on first access only: duals, reduced costs and
    bounds are costly to collect, and most extra outputs use none of them."""

    def __init__(
        self, load: Callable[[], Mapping[Tuple[str, str], xr.DataArray]]
    ) -> None:
        self._load = load

    @functools.cached_property
    def _arrays(self) -> Mapping[Tuple[str, str], xr.DataArray]:
        return self._load()

    def __getitem__(self, key: Tuple[str, str]) -> xr.DataArray:
        return self._arrays[key]

    def __iter__(self) -> Iterator[Tuple[str, str]]:
        return iter(self._arrays)

    def __len__(self) -> int:
        return len(self._arrays)


@dataclass(kw_only=True)
class VectorizedExtraOutputBuilder(VectorizedBuilderBase[xr.DataArray]):
    """
    Evaluates a model-level extra output expression as a vectorized xr.DataArray.

    A concrete subclass of :class:`VectorizedBuilderBase` that resolves
    decision variables to their post-solve optimal values (``xr.DataArray``),
    enabling nonlinear operations such as products of variables, floor, ceil,
    min, and max that are forbidden during pre-solve constraint building.

    Parameters
    ----------
    model_id:
        The model.id string of the Model object whose AST is being visited.
    param_arrays:
        Mapping from (model_id, param_name) to a DataArray of parameter values,
        with dims in {component, time, scenario} (or a subset).
    var_solution_arrays:
        Mapping from (model_id, var_name) to a DataArray of solution values,
        with dims in {component, time, scenario} (or a subset).
    constraint_dual_arrays:
        Mapping from (model_id, constraint_id) to a DataArray of dual values,
        with dims in {component, time, scenario} (or a subset).
    var_reduced_cost_arrays:
        Mapping from (model_id, var_name) to a DataArray of reduced cost values,
        with dims in {component, time, scenario} (or a subset).
    var_lower_bound_arrays:
        Mapping from (model_id, var_name) to a DataArray of the variable's
        current lower bound, with dims in {component, time, scenario} (or a
        subset).
    var_upper_bound_arrays:
        Mapping from (model_id, var_name) to a DataArray of the variable's
        current upper bound, with dims in {component, time, scenario} (or a
        subset).
    port_arrays:
        Pre-computed xr.DataArray for each PortFieldId of this model.
        Keyed by PortFieldId(port_name, field_name).
    block_length:
        Number of time steps in the current time block.
    """

    var_solution_arrays: Mapping[Tuple[str, str], xr.DataArray]
    constraint_dual_arrays: Mapping[Tuple[str, str], xr.DataArray] = field(
        default_factory=dict
    )
    var_reduced_cost_arrays: Mapping[Tuple[str, str], xr.DataArray] = field(
        default_factory=dict
    )
    var_lower_bound_arrays: Mapping[Tuple[str, str], xr.DataArray] = field(
        default_factory=dict
    )
    var_upper_bound_arrays: Mapping[Tuple[str, str], xr.DataArray] = field(
        default_factory=dict
    )

    def variable(self, node: VariableNode) -> xr.DataArray:
        key = (self.model_id, node.name)
        if key not in self.var_solution_arrays:
            raise KeyError(
                f"Variable {node.name!r} not found in solution for model "
                f"{self.model_id!r}."
            )
        return self.var_solution_arrays[key]

    def dual(self, node: DualNode) -> xr.DataArray:
        key = (self.model_id, node.constraint_id)
        if key not in self.constraint_dual_arrays:
            raise KeyError(
                f"Dual of constraint '{node.constraint_id}' not found for model "
                f"{self.model_id!r}."
            )
        return self.constraint_dual_arrays[key]

    def reduced_cost(self, node: ReducedCostNode) -> xr.DataArray:
        key = (self.model_id, node.variable_id)
        if key not in self.var_reduced_cost_arrays:
            raise KeyError(
                f"Reduced cost of variable '{node.variable_id}' not found for model "
                f"{self.model_id!r}."
            )
        return self.var_reduced_cost_arrays[key]

    def lower_bound(self, node: LowerBoundNode) -> xr.DataArray:
        key = (self.model_id, node.variable_id)
        if key not in self.var_lower_bound_arrays:
            raise KeyError(
                f"Lower bound of variable '{node.variable_id}' not found for model "
                f"{self.model_id!r}."
            )
        return self.var_lower_bound_arrays[key]

    def upper_bound(self, node: UpperBoundNode) -> xr.DataArray:
        key = (self.model_id, node.variable_id)
        if key not in self.var_upper_bound_arrays:
            raise KeyError(
                f"Upper bound of variable '{node.variable_id}' not found for model "
                f"{self.model_id!r}."
            )
        return self.var_upper_bound_arrays[key]

    def comparison(self, node: ComparisonNode) -> xr.DataArray:
        """Evaluate a comparison post-solve as a float indicator DataArray.

        Both operands resolve to concrete ``xr.DataArray`` values (solved
        variables, duals, parameters, ...), so the comparison is evaluated
        element-wise and returned as ``1.0`` where it holds and ``0.0``
        otherwise. This is only meaningful post-solve; the pre-solve builder
        keeps rejecting comparisons (they are constraints, not values).
        """
        left = cast(xr.DataArray, visit(node.left, self))
        right = cast(xr.DataArray, visit(node.right, self))
        if node.comparator == Comparator.LESS_THAN:  # "<="
            indicator = left <= right
        elif node.comparator == Comparator.GREATER_THAN:  # ">="
            indicator = left >= right
        else:  # Comparator.EQUAL -> "="
            indicator = left == right
        return cast(xr.DataArray, indicator).astype(float)

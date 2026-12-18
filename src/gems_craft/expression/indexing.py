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

import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional

from gems_craft.expression.indexing_structure import IndexingStructure

from .expression import (
    AbsNode,
    AdditionNode,
    AllTimeSumNode,
    CeilNode,
    ComparisonNode,
    DivisionNode,
    DualNode,
    ExpressionNode,
    FloorNode,
    LiteralNode,
    LowerBoundNode,
    MaxNode,
    MinNode,
    MultiplicationNode,
    NegationNode,
    ParameterNode,
    PortFieldAggregatorNode,
    PortFieldNode,
    PowerNode,
    ReducedCostNode,
    RelativeTimeNode,
    RoundNode,
    ScenarioOperatorNode,
    SetIndexNode,
    SumOverNode,
    TimeEvalNode,
    TimeShiftNode,
    TimeSumNode,
    UpperBoundNode,
    VariableNode,
)
from .print import print_expr
from .visitor import ExpressionVisitor, T, visit


class UnresolvedPortFieldError(ValueError):
    """Raised when an expression still contains port fields (not yet resolved)."""


class IndexingUsageError(ValueError):
    """Raised when a set index/shift targets a set the expression isn't indexed by."""


class IndexingStructureProvider(ABC):
    @abstractmethod
    def get_parameter_structure(self, name: str) -> IndexingStructure: ...

    @abstractmethod
    def get_variable_structure(self, name: str) -> IndexingStructure: ...

    @abstractmethod
    def get_constraint_structure(self, name: str) -> IndexingStructure: ...


@dataclass(frozen=True)
class IndexingVisitor(ExpressionVisitor[IndexingStructure]):
    """
    Computes the time, scenario and custom-set dimensions an expression varies over.
    Raises IndexingUsageError when a set index targets a set the operand is not
    indexed by.

    With `ignore_port_fields`, port fields count as constant and set usage is not
    checked: the result is then exact on local sets only, which never cross a port.
    """

    context: IndexingStructureProvider
    ignore_port_fields: bool = False

    def literal(self, node: LiteralNode) -> IndexingStructure:
        return IndexingStructure(False, False)

    def negation(self, node: NegationNode) -> IndexingStructure:
        return visit(node.operand, self)

    def _combine(self, operands: List[ExpressionNode]) -> IndexingStructure:
        res = IndexingStructure(False, False)
        unresolved: Optional[UnresolvedPortFieldError] = None
        for o in operands:
            try:
                res = res | visit(o, self)
            except UnresolvedPortFieldError as e:
                # Keep visiting the other operands so their index errors are
                # still reported; the unresolved port field is re-raised after.
                unresolved = unresolved or e
        if unresolved is not None:
            raise unresolved
        return res

    def addition(self, node: AdditionNode) -> IndexingStructure:
        return self._combine(node.operands)

    def multiplication(self, node: MultiplicationNode) -> IndexingStructure:
        return self._combine([node.left, node.right])

    def division(self, node: DivisionNode) -> IndexingStructure:
        return self._combine([node.left, node.right])

    def power(self, node: PowerNode) -> IndexingStructure:
        return self._combine([node.left, node.right])

    def comparison(self, node: ComparisonNode) -> IndexingStructure:
        return self._combine([node.left, node.right])

    def variable(self, node: VariableNode) -> IndexingStructure:
        return self.context.get_variable_structure(node.name)

    def parameter(self, node: ParameterNode) -> IndexingStructure:
        return self.context.get_parameter_structure(node.name)

    def time_shift(self, node: TimeShiftNode) -> IndexingStructure:
        operand = visit(node.operand, self)
        if not operand.time:  # the same value at every time step
            return operand
        # The operand is read at t + shift: the shift brings its scenario and set
        # dependencies.
        shift = visit(node.time_shift, self)
        return operand | IndexingStructure(False, shift.scenario, shift.sets)

    def time_eval(self, node: TimeEvalNode) -> IndexingStructure:
        operand = visit(node.operand, self)
        if not operand.time:  # the same value at every time step
            return operand
        # The index is time-independent (checked when the model is created): it
        # removes the time dimension and can only add scenario and set dependencies.
        index = visit(node.eval_time, self)
        return IndexingStructure(False, operand.scenario, operand.sets) | index

    def time_sum(self, node: TimeSumNode) -> IndexingStructure:
        # Bounds are time-independent (checked when the model is created), so
        # they can only add scenario and set dependencies.
        bounds = (node.from_time, node.to_time)
        relative = [isinstance(bound, RelativeTimeNode) for bound in bounds]
        operand = visit(node.operand, self)
        if all(relative):
            time = operand.time  # window moves with t
        else:
            time = any(relative)  # terms change with t, or fixed window
        result = IndexingStructure(time, operand.scenario, operand.sets)
        for bound in bounds:
            amount = visit(
                bound.offset if isinstance(bound, RelativeTimeNode) else bound, self
            )
            result = result | IndexingStructure(False, amount.scenario, amount.sets)
        return result

    def all_time_sum(self, node: AllTimeSumNode) -> IndexingStructure:
        inner = visit(node.operand, self)
        return IndexingStructure(False, inner.scenario, inner.sets)

    def set_index(self, node: SetIndexNode) -> IndexingStructure:
        inner = visit(node.operand, self)
        if node.set_id not in inner.sets and not self.ignore_port_fields:
            raise IndexingUsageError(
                f"'{node.set_id}' index applied to '{print_expr(node.operand)}', "
                f"which is not indexed by '{node.set_id}'."
            )
        result = inner
        if node.position is not None:
            # Explicit position resolves to a single element: collapses the
            # dimension, mirroring how time_eval collapses time.
            result = IndexingStructure(
                inner.time, inner.scenario, inner.sets - {node.set_id}
            )
        # Bare (`X[fuel]`) or relative-shift (`X[fuel+1]`) forms still vary
        # over the set, mirroring how time_shift keeps time.
        # The position or shift does not depend on the indexed set (checked when
        # the model is created): it brings its own time/scenario/set dependency.
        for index in (node.position, node.relative_shift):
            if index is not None:
                result = result | visit(index, self)
        return result

    def sum_over(self, node: SumOverNode) -> IndexingStructure:
        inner = visit(node.operand, self)
        if node.set_id not in inner.sets and not self.ignore_port_fields:
            warnings.warn(
                f"sum_over({node.set_id}, ...) applied to "
                f"'{print_expr(node.operand)}', which is not indexed by "
                f"'{node.set_id}': its value is multiplied by the set size."
            )
        return IndexingStructure(inner.time, inner.scenario, inner.sets - {node.set_id})

    def scenario_operator(self, node: ScenarioOperatorNode) -> IndexingStructure:
        inner = visit(node.operand, self)
        return IndexingStructure(inner.time, False, inner.sets)

    def port_field(self, node: PortFieldNode) -> IndexingStructure:
        if self.ignore_port_fields:
            return IndexingStructure(False, False)
        raise UnresolvedPortFieldError(
            "Port fields must be resolved before computing indexing structure."
        )

    def port_field_aggregator(self, node: PortFieldAggregatorNode) -> IndexingStructure:
        if self.ignore_port_fields:
            return IndexingStructure(False, False)
        raise UnresolvedPortFieldError(
            "Port fields aggregators must be resolved before computing indexing structure."
        )

    def floor(self, node: FloorNode) -> IndexingStructure:
        return visit(node.operand, self)

    def ceil(self, node: CeilNode) -> IndexingStructure:
        return visit(node.operand, self)

    def abs(self, node: AbsNode) -> IndexingStructure:
        return visit(node.operand, self)

    def round(self, node: RoundNode) -> IndexingStructure:
        return visit(node.operand, self)

    def maximum(self, node: MaxNode) -> IndexingStructure:
        return self._combine(node.operands)

    def minimum(self, node: MinNode) -> IndexingStructure:
        return self._combine(node.operands)

    def dual(self, node: DualNode) -> IndexingStructure:
        return self.context.get_constraint_structure(node.constraint_id)

    def reduced_cost(self, node: ReducedCostNode) -> IndexingStructure:
        return self.context.get_variable_structure(node.variable_id)

    def lower_bound(self, node: LowerBoundNode) -> IndexingStructure:
        return self.context.get_variable_structure(node.variable_id)

    def upper_bound(self, node: UpperBoundNode) -> IndexingStructure:
        return self.context.get_variable_structure(node.variable_id)


def compute_indexation(
    expression: ExpressionNode,
    provider: IndexingStructureProvider,
    ignore_port_fields: bool = False,
) -> IndexingStructure:
    return visit(expression, IndexingVisitor(provider, ignore_port_fields))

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

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List

from gems_craft.expression.indexing_structure import IndexingStructure

from .expression import (
    AbsNode,
    AdditionNode,
    AllTimeSumNode,
    BlockIndexNode,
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
from .visitor import ExpressionVisitor, T, visit


class IndexingStructureProvider(ABC):
    @abstractmethod
    def get_parameter_structure(self, name: str) -> IndexingStructure: ...

    @abstractmethod
    def get_variable_structure(self, name: str) -> IndexingStructure: ...

    @abstractmethod
    def get_constraint_structure(self, name: str) -> IndexingStructure: ...


@dataclass(frozen=True)
class TimeScenarioIndexingVisitor(ExpressionVisitor[IndexingStructure]):
    """
    Determines if the expression represents a single expression or an expression that should be instantiated for all time steps.
    """

    context: IndexingStructureProvider

    def literal(self, node: LiteralNode) -> IndexingStructure:
        return IndexingStructure(False, False)

    def negation(self, node: NegationNode) -> IndexingStructure:
        return visit(node.operand, self)

    def _combine(self, operands: List[ExpressionNode]) -> IndexingStructure:
        if not operands:
            return IndexingStructure(False, False)
        res = visit(operands[0], self)
        if res.is_time_scenario_varying():
            return res
        for o in operands[1:]:
            res = res | visit(o, self)
            if res.is_time_scenario_varying():
                return res
        return res

    def addition(self, node: AdditionNode) -> IndexingStructure:
        # performance note:
        # here we don't need to visit all nodes, we can stop as soon as
        # index is true/true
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
        time = self.context.get_variable_structure(node.name).time == True
        scenario = self.context.get_variable_structure(node.name).scenario == True
        return IndexingStructure(time, scenario)

    def parameter(self, node: ParameterNode) -> IndexingStructure:
        time = self.context.get_parameter_structure(node.name).time == True
        scenario = self.context.get_parameter_structure(node.name).scenario == True
        return IndexingStructure(time, scenario)

    def time_shift(self, node: TimeShiftNode) -> IndexingStructure:
        operand = visit(node.operand, self)
        if not operand.time:  # the same value at every time step
            return operand
        # The operand is read at t + shift: the shift brings its scenario dependency.
        return operand | IndexingStructure(False, visit(node.time_shift, self).scenario)

    def time_eval(self, node: TimeEvalNode) -> IndexingStructure:
        operand = visit(node.operand, self)
        if not operand.time:  # the same value at every time step
            return operand
        # The index is time-independent (checked when the model is created): it
        # removes the time dimension and can only add a scenario dependency.
        index = visit(node.eval_time, self)
        return IndexingStructure(False, operand.scenario or index.scenario)

    def time_sum(self, node: TimeSumNode) -> IndexingStructure:
        # Bounds are time-independent (checked when the model is created), so
        # they can only add a scenario dependency.
        bounds = (node.from_time, node.to_time)
        relative = [isinstance(bound, RelativeTimeNode) for bound in bounds]
        operand = visit(node.operand, self)
        scenario = operand.scenario or any(
            visit(
                bound.offset if isinstance(bound, RelativeTimeNode) else bound, self
            ).scenario
            for bound in bounds
        )
        if all(relative):
            return IndexingStructure(operand.time, scenario)  # window moves with t
        if any(relative):
            return IndexingStructure(True, scenario)  # number of terms changes with t
        return IndexingStructure(False, scenario)  # fixed window

    def all_time_sum(self, node: AllTimeSumNode) -> IndexingStructure:
        return IndexingStructure(False, visit(node.operand, self).scenario)

    def set_index(self, node: SetIndexNode) -> IndexingStructure:
        # TODO(custom sets): resolve the `node.set_id` dimension once
        # IndexingStructure tracks sets.
        result = visit(node.operand, self)
        # The position or shift brings its own time/scenario dependency.
        for index in (node.position, node.relative_shift):
            if index is not None:
                result = result | visit(index, self)
        return result

    def sum_over(self, node: SumOverNode) -> IndexingStructure:
        # TODO(custom sets): remove `node.set_id` once IndexingStructure tracks sets.
        return visit(node.operand, self)

    def scenario_operator(self, node: ScenarioOperatorNode) -> IndexingStructure:
        return IndexingStructure(visit(node.operand, self).time, False)

    def port_field(self, node: PortFieldNode) -> IndexingStructure:
        raise ValueError(
            "Port fields must be resolved before computing indexing structure."
        )

    def port_field_aggregator(self, node: PortFieldAggregatorNode) -> IndexingStructure:
        raise ValueError(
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

    def block_index(self, node: BlockIndexNode) -> IndexingStructure:
        return IndexingStructure(False, False)

    def dual(self, node: DualNode) -> IndexingStructure:
        return self.context.get_constraint_structure(node.constraint_id)

    def reduced_cost(self, node: ReducedCostNode) -> IndexingStructure:
        return self.context.get_variable_structure(node.variable_id)

    def lower_bound(self, node: LowerBoundNode) -> IndexingStructure:
        return self.context.get_variable_structure(node.variable_id)

    def upper_bound(self, node: UpperBoundNode) -> IndexingStructure:
        return self.context.get_variable_structure(node.variable_id)


def compute_indexation(
    expression: ExpressionNode, provider: IndexingStructureProvider
) -> IndexingStructure:
    return visit(expression, TimeScenarioIndexingVisitor(provider))

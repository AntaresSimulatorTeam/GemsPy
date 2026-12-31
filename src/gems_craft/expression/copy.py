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

from dataclasses import dataclass
from typing import List, cast

from .expression import (
    AbsNode,
    AdditionNode,
    AllTimeSumNode,
    BlockIndexNode,
    CeilNode,
    ComparisonNode,
    DualNode,
    ExpressionNode,
    FloorNode,
    LiteralNode,
    LowerBoundNode,
    MaxNode,
    MinNode,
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
from .visitor import ExpressionVisitorOperations, visit


@dataclass(frozen=True)
class CopyVisitor(ExpressionVisitorOperations[ExpressionNode]):
    """
    Simply copies the whole AST.
    """

    def addition(self, node: AdditionNode) -> ExpressionNode:
        return AdditionNode([visit(o, self) for o in node.operands])

    def literal(self, node: LiteralNode) -> ExpressionNode:
        return LiteralNode(node.value)

    def power(self, node: PowerNode) -> ExpressionNode:
        return PowerNode(visit(node.left, self), visit(node.right, self))

    def comparison(self, node: ComparisonNode) -> ExpressionNode:
        return ComparisonNode(
            visit(node.left, self), visit(node.right, self), node.comparator
        )

    def variable(self, node: VariableNode) -> ExpressionNode:
        return VariableNode(node.name)

    def parameter(self, node: ParameterNode) -> ExpressionNode:
        return ParameterNode(node.name)

    def time_shift(self, node: TimeShiftNode) -> ExpressionNode:
        return TimeShiftNode(visit(node.operand, self), visit(node.time_shift, self))

    def time_eval(self, node: TimeEvalNode) -> ExpressionNode:
        return TimeEvalNode(visit(node.operand, self), visit(node.eval_time, self))

    def time_sum(self, node: TimeSumNode) -> ExpressionNode:
        return TimeSumNode(
            visit(node.operand, self),
            visit(node.from_time, self),
            visit(node.to_time, self),
        )

    def relative_time(self, node: RelativeTimeNode) -> ExpressionNode:
        return RelativeTimeNode(visit(node.offset, self))

    def all_time_sum(self, node: AllTimeSumNode) -> ExpressionNode:
        return AllTimeSumNode(visit(node.operand, self))

    def set_index(self, node: SetIndexNode) -> ExpressionNode:
        return SetIndexNode(
            visit(node.operand, self),
            node.set_id,
            position=visit(node.position, self) if node.position is not None else None,
            relative_shift=(
                visit(node.relative_shift, self)
                if node.relative_shift is not None
                else None
            ),
        )

    def sum_over(self, node: SumOverNode) -> ExpressionNode:
        return SumOverNode(visit(node.operand, self), node.set_id)

    def scenario_operator(self, node: ScenarioOperatorNode) -> ExpressionNode:
        return ScenarioOperatorNode(visit(node.operand, self), node.name)

    def port_field(self, node: PortFieldNode) -> ExpressionNode:
        return PortFieldNode(node.port_name, node.field_name)

    def port_field_aggregator(self, node: PortFieldAggregatorNode) -> ExpressionNode:
        return PortFieldAggregatorNode(visit(node.operand, self), node.aggregator)

    def floor(self, node: FloorNode) -> ExpressionNode:
        return FloorNode(visit(node.operand, self))

    def ceil(self, node: CeilNode) -> ExpressionNode:
        return CeilNode(visit(node.operand, self))

    def abs(self, node: AbsNode) -> ExpressionNode:
        return AbsNode(visit(node.operand, self))

    def round(self, node: RoundNode) -> ExpressionNode:
        return RoundNode(visit(node.operand, self))

    def maximum(self, node: MaxNode) -> ExpressionNode:
        return MaxNode([visit(op, self) for op in node.operands])

    def minimum(self, node: MinNode) -> ExpressionNode:
        return MinNode([visit(op, self) for op in node.operands])

    def block_index(self, node: BlockIndexNode) -> ExpressionNode:
        return BlockIndexNode()

    def dual(self, node: DualNode) -> ExpressionNode:
        return DualNode(node.constraint_id)

    def reduced_cost(self, node: ReducedCostNode) -> ExpressionNode:
        return ReducedCostNode(node.variable_id)

    def lower_bound(self, node: LowerBoundNode) -> ExpressionNode:
        return LowerBoundNode(node.variable_id)

    def upper_bound(self, node: UpperBoundNode) -> ExpressionNode:
        return UpperBoundNode(node.variable_id)


def copy_expression(expression: ExpressionNode) -> ExpressionNode:
    return visit(expression, CopyVisitor())

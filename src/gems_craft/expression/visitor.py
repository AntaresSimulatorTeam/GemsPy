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
Defines abstract base class for visitors of expressions.
"""

import typing
from abc import ABC, abstractmethod
from typing import Generic, Protocol, TypeVar

from gems_craft.expression.expression import (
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

T = TypeVar("T")


class ExpressionVisitor(ABC, Generic[T]):
    """
    Abstract base class for visitors of expressions.

    Visitor can be implemented to carry out arbitrary kind
    of analysis over an expression, such as evaluation,
    manipulation ...
    """

    @abstractmethod
    def literal(self, node: LiteralNode) -> T: ...

    @abstractmethod
    def negation(self, node: NegationNode) -> T: ...

    @abstractmethod
    def addition(self, node: AdditionNode) -> T: ...

    @abstractmethod
    def multiplication(self, node: MultiplicationNode) -> T: ...

    @abstractmethod
    def division(self, node: DivisionNode) -> T: ...

    @abstractmethod
    def power(self, node: PowerNode) -> T: ...

    @abstractmethod
    def comparison(self, node: ComparisonNode) -> T: ...

    @abstractmethod
    def variable(self, node: VariableNode) -> T: ...

    @abstractmethod
    def parameter(self, node: ParameterNode) -> T: ...

    @abstractmethod
    def time_shift(self, node: TimeShiftNode) -> T: ...

    @abstractmethod
    def time_eval(self, node: TimeEvalNode) -> T: ...

    @abstractmethod
    def time_sum(self, node: TimeSumNode) -> T: ...

    def relative_time(self, node: RelativeTimeNode) -> T:
        """A ``RelativeTimeNode`` is only valid as a time sum bound, which the
        ``time_sum`` method handles; visitors that visit the bounds override
        this."""
        raise ValueError(
            "'t + offset' is only allowed as a bound of a time sum, "
            f"not in {type(self).__name__}."
        )

    @abstractmethod
    def all_time_sum(self, node: AllTimeSumNode) -> T: ...

    @abstractmethod
    def set_index(self, node: SetIndexNode) -> T: ...

    @abstractmethod
    def sum_over(self, node: SumOverNode) -> T: ...

    @abstractmethod
    def scenario_operator(self, node: ScenarioOperatorNode) -> T: ...

    @abstractmethod
    def port_field(self, node: PortFieldNode) -> T: ...

    @abstractmethod
    def port_field_aggregator(self, node: PortFieldAggregatorNode) -> T: ...

    @abstractmethod
    def floor(self, node: FloorNode) -> T: ...

    @abstractmethod
    def ceil(self, node: CeilNode) -> T: ...

    @abstractmethod
    def abs(self, node: AbsNode) -> T: ...

    @abstractmethod
    def round(self, node: RoundNode) -> T: ...

    @abstractmethod
    def maximum(self, node: MaxNode) -> T: ...

    @abstractmethod
    def minimum(self, node: MinNode) -> T: ...

    @abstractmethod
    def block_index(self, node: BlockIndexNode) -> T: ...

    @abstractmethod
    def dual(self, node: DualNode) -> T: ...

    @abstractmethod
    def reduced_cost(self, node: ReducedCostNode) -> T: ...

    @abstractmethod
    def lower_bound(self, node: LowerBoundNode) -> T: ...

    @abstractmethod
    def upper_bound(self, node: UpperBoundNode) -> T: ...


def visit(root: ExpressionNode, visitor: ExpressionVisitor[T]) -> T:
    """
    Utility method to dispatch calls to the right method of a visitor.
    """
    if isinstance(root, LiteralNode):
        return visitor.literal(root)
    elif isinstance(root, NegationNode):
        return visitor.negation(root)
    elif isinstance(root, VariableNode):
        return visitor.variable(root)
    elif isinstance(root, ParameterNode):
        return visitor.parameter(root)
    elif isinstance(root, AdditionNode):
        return visitor.addition(root)
    elif isinstance(root, MultiplicationNode):
        return visitor.multiplication(root)
    elif isinstance(root, DivisionNode):
        return visitor.division(root)
    elif isinstance(root, PowerNode):
        return visitor.power(root)
    elif isinstance(root, ComparisonNode):
        return visitor.comparison(root)
    elif isinstance(root, TimeShiftNode):
        return visitor.time_shift(root)
    elif isinstance(root, TimeEvalNode):
        return visitor.time_eval(root)
    elif isinstance(root, TimeSumNode):
        return visitor.time_sum(root)
    elif isinstance(root, RelativeTimeNode):
        return visitor.relative_time(root)
    elif isinstance(root, AllTimeSumNode):
        return visitor.all_time_sum(root)
    elif isinstance(root, SetIndexNode):
        return visitor.set_index(root)
    elif isinstance(root, SumOverNode):
        return visitor.sum_over(root)
    elif isinstance(root, ScenarioOperatorNode):
        return visitor.scenario_operator(root)
    elif isinstance(root, PortFieldNode):
        return visitor.port_field(root)
    elif isinstance(root, PortFieldAggregatorNode):
        return visitor.port_field_aggregator(root)
    elif isinstance(root, FloorNode):
        return visitor.floor(root)
    elif isinstance(root, CeilNode):
        return visitor.ceil(root)
    elif isinstance(root, AbsNode):
        return visitor.abs(root)
    elif isinstance(root, RoundNode):
        return visitor.round(root)
    elif isinstance(root, MaxNode):
        return visitor.maximum(root)
    elif isinstance(root, MinNode):
        return visitor.minimum(root)
    elif isinstance(root, BlockIndexNode):
        return visitor.block_index(root)
    elif isinstance(root, DualNode):
        return visitor.dual(root)
    elif isinstance(root, ReducedCostNode):
        return visitor.reduced_cost(root)
    elif isinstance(root, LowerBoundNode):
        return visitor.lower_bound(root)
    elif isinstance(root, UpperBoundNode):
        return visitor.upper_bound(root)
    raise ValueError(f"Unknown expression node type {root.__class__}")


class SupportsOperations(Protocol[T]):
    """
    Defines a type which implements math operations +, -, *, /
    """

    @abstractmethod
    def __add__(self, other: T) -> T:
        pass

    @abstractmethod
    def __neg__(self) -> T:
        pass

    @abstractmethod
    def __sub__(self, other: T) -> T:
        pass

    @abstractmethod
    def __mul__(self, other: T) -> T:
        pass

    @abstractmethod
    def __truediv__(self, other: T) -> T:
        pass


T_op = TypeVar("T_op", bound=SupportsOperations)


class ExpressionVisitorOperations(ExpressionVisitor[T_op], ABC):
    """
    Provides default implementations of math operations
    based on (+, -, /, *) operations of type T. ``power`` is left to
    subclasses: numeric ones use ``gems_runner``'s ``real_power``, not ``**``.
    """

    def negation(self, node: NegationNode) -> T_op:
        return -visit(node.operand, self)

    def addition(self, node: AdditionNode) -> T_op:
        operands = [visit(o, self) for o in node.operands]
        res = operands[0]
        for o in operands[1:]:
            res = res + o
        return res

    def multiplication(self, node: MultiplicationNode) -> T_op:
        left_value = visit(node.left, self)
        right_value = visit(node.right, self)
        return left_value * right_value

    def division(self, node: DivisionNode) -> T_op:
        left_value = visit(node.left, self)
        right_value = visit(node.right, self)
        return left_value / right_value

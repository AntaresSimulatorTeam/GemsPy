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

"""The lengths of ``models[].carry-over`` (sequential mode).

A length is an integer, or an expression of the model's time-independent
parameters: literals, parameters, ``+ - * /``, ``max``, ``min``, ``floor``,
``ceil``, ``round`` and ``abs``. This module parses it and checks what it
uses; ``gems_runner`` evaluates it for each component and scenario before the
first block is solved.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, FrozenSet, List, Set, Type, Union

from gems_craft.expression.expression import (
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
    TimeEvalNode,
    TimeShiftNode,
    TimeSumNode,
    UpperBoundNode,
    VariableNode,
    literal,
)
from gems_craft.expression.parsing.parse_expression import (
    ModelIdentifiers,
    ParsingException,
    parse_expression,
)

if TYPE_CHECKING:
    from gems_craft.model.model import Model

# The operator nodes a length may use, besides literals and parameters.
# gems_runner's evaluator has one function per node: a test checks they match.
UNARY_NODES = (NegationNode, FloorNode, CeilNode, AbsNode, RoundNode)
BINARY_NODES = (MultiplicationNode, DivisionNode)
N_ARY_NODES = (AdditionNode, MaxNode, MinNode)

# How the items a length may not use are named in errors. Unlisted node types
# are "this operator".
_FORBIDDEN_ITEM_NAMES: Dict[Type[ExpressionNode], str] = {
    PortFieldNode: "a port field",
    PortFieldAggregatorNode: "a port field sum",
    TimeShiftNode: "a time shift",
    TimeEvalNode: "a time index",
    RelativeTimeNode: "a time index",
    TimeSumNode: "a time sum",
    AllTimeSumNode: "a time sum",
    ScenarioOperatorNode: "a scenario operator",
    PowerNode: "'^'",
    ComparisonNode: "a comparison",
    LowerBoundNode: "a variable bound",
    UpperBoundNode: "a variable bound",
    DualNode: "a solver output",
    ReducedCostNode: "a solver output",
}


@dataclass(frozen=True)
class CarryOverLength:
    """A parsed carry-over length of a model.

    ``parameters`` are the model parameters it reads, all time-independent;
    ``scenario_dependent`` is true when one of them is scenario-dependent, so
    that the length may differ between scenarios."""

    expression: ExpressionNode
    parameters: FrozenSet[str]
    scenario_dependent: bool


def parse_carry_over_length(length: Union[int, str], model: "Model") -> CarryOverLength:
    """The parsed *length* of a variable of *model*: a literal for an integer.

    Raises ``ValueError`` if the expression does not parse, or uses anything
    but literals, time-independent parameters of *model*, ``+ - * /``,
    ``max``, ``min``, ``floor``, ``ceil``, ``round`` and ``abs``.
    """
    if isinstance(length, int):
        return CarryOverLength(literal(length), frozenset(), False)
    identifiers = ModelIdentifiers(
        variables=set(model.variables), parameters=set(model.parameters)
    )
    try:
        expression = parse_expression(length, identifiers)
    except ParsingException as error:
        raise ValueError(f"'length' {length!r} does not parse: {error}") from None
    parameters: Set[str] = set()
    problems: List[str] = []
    _check_allowed(expression, model, parameters, problems)
    if problems:
        raise ValueError(f"'length' {length!r}: " + "; ".join(problems))
    return CarryOverLength(
        expression,
        frozenset(parameters),
        any(model.parameters[name].structure.scenario for name in parameters),
    )


def _check_allowed(
    expression: ExpressionNode,
    model: "Model",
    parameters: Set[str],
    problems: List[str],
) -> None:
    """Add the parameters *expression* reads to *parameters*, and what it may
    not use to *problems*."""
    if isinstance(expression, LiteralNode):
        return
    if isinstance(expression, ParameterNode):
        parameters.add(expression.name)
        if model.parameters[expression.name].structure.time:
            problems.append(
                f"parameter '{expression.name}' must be declared "
                "'time-dependent: false'"
            )
        return
    if isinstance(expression, UNARY_NODES):
        _check_allowed(expression.operand, model, parameters, problems)
    elif isinstance(expression, BINARY_NODES):
        _check_allowed(expression.left, model, parameters, problems)
        _check_allowed(expression.right, model, parameters, problems)
    elif isinstance(expression, N_ARY_NODES):
        if not expression.operands:
            name = "max" if isinstance(expression, MaxNode) else "min"
            problems.append(f"{name}() needs at least one argument")
        for operand in expression.operands:
            _check_allowed(operand, model, parameters, problems)
    elif isinstance(expression, VariableNode):
        problems.append(f"variable '{expression.name}' is not allowed")
    else:
        item = _FORBIDDEN_ITEM_NAMES.get(type(expression), "this operator")
        problems.append(f"{item} is not allowed")

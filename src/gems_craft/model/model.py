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
The model module defines the data model for user-defined models.
A model allows to define the behaviour for components, by
defining parameters, variables, and equations.
"""

import dataclasses
import itertools
import warnings
from dataclasses import dataclass, field, replace
from typing import Any, Dict, FrozenSet, Iterable, Iterator, List, Optional, Set, Tuple

from gems_craft.expression import ExpressionNode
from gems_craft.expression.degree import is_constant, is_linear
from gems_craft.expression.expression import (
    AllTimeSumNode,
    ParameterNode,
    PortFieldAggregatorNode,
    PortFieldNode,
    RelativeTimeNode,
    SetIndexNode,
    SumOverNode,
    TimeEvalNode,
    TimeShiftNode,
    TimeSumNode,
)
from gems_craft.expression.indexing import (
    IndexingStructureProvider,
    IndexingUsageError,
    UnresolvedPortFieldError,
    compute_indexation,
)
from gems_craft.expression.indexing_structure import IndexingStructure
from gems_craft.expression.print import print_expr
from gems_craft.model.constraint import Constraint
from gems_craft.model.parameter import Parameter
from gems_craft.model.port import PortFieldDefinition, PortFieldId, PortType
from gems_craft.model.variable import Variable


def _safe_indexation(
    expr: ExpressionNode, provider: IndexingStructureProvider, context: str
) -> Optional[IndexingStructure]:
    """
    Computes the indexation of `expr`, which also validates time and set index
    usage (errors name `context`). Returns None if `expr` still contains an
    unresolved port field (sum_connections), or the dual() of a constraint that
    contains one: the check is then deferred until ports are resolved.
    """
    try:
        return compute_indexation(expr, provider)
    except IndexingUsageError as e:
        raise ValueError(f"{e} (in {context})") from e
    except UnresolvedPortFieldError:
        return None


# TODO: Introduce bool_variable ?
def _make_structure_provider(
    parameters: Dict[str, Parameter],
    variables: Dict[str, Variable],
    constraints: Optional[Dict[str, Constraint]] = None,
    ignore_port_fields: bool = False,
) -> IndexingStructureProvider:
    # Pre-compute constraint structures using a params/vars-only base provider.
    # Constraint expressions cannot contain dual()/reduced_cost(), so the base
    # provider's get_constraint_structure is never invoked during this step.
    # None: the constraint contains unresolved port fields (sum_connections).
    # With `ignore_port_fields`, structures are partial (see IndexingVisitor).
    constraint_structures: Dict[str, Optional[IndexingStructure]] = {}
    if constraints:

        class _BaseProvider(IndexingStructureProvider):
            def get_parameter_structure(self, name: str) -> IndexingStructure:
                return parameters[name].structure

            def get_variable_structure(self, name: str) -> IndexingStructure:
                return variables[name].structure

            def get_constraint_structure(self, name: str) -> IndexingStructure:
                raise NotImplementedError(
                    f"Constraint structure for '{name}' not available at this stage."
                )

        base = _BaseProvider()
        for cname, c in constraints.items():
            constraint_structures[cname] = (
                compute_indexation(c.expression, base, ignore_port_fields=True)
                if ignore_port_fields
                else _safe_indexation(c.expression, base, f"constraint '{cname}'")
            )

    class Provider(IndexingStructureProvider):
        def get_parameter_structure(self, name: str) -> IndexingStructure:
            return parameters[name].structure

        def get_variable_structure(self, name: str) -> IndexingStructure:
            return variables[name].structure

        def get_constraint_structure(self, name: str) -> IndexingStructure:
            structure = constraint_structures[name]
            if structure is None:
                # dual() of such a constraint is checked once ports are resolved.
                raise UnresolvedPortFieldError(
                    f"Constraint '{name}' contains unresolved port fields."
                )
            return structure

    return Provider()


@dataclass(frozen=True)
class _ModelProviders:
    """The structure providers of a model, built once for all its checks."""

    strict: IndexingStructureProvider
    lenient: IndexingStructureProvider  # ignores port fields
    local_sets: FrozenSet[str]

    def local_sets_of(self, expr: ExpressionNode) -> FrozenSet[str]:
        """Local sets indexing *expr*, known even next to a port field, since no
        port field carries a local set."""
        structure = compute_indexation(expr, self.lenient, ignore_port_fields=True)
        return structure.sets & self.local_sets


def _model_providers(model: "Model") -> _ModelProviders:
    constraints = {c.name: c for c in model.get_all_constraints()}
    return _ModelProviders(
        strict=_make_structure_provider(model.parameters, model.variables, constraints),
        lenient=_make_structure_provider(
            model.parameters, model.variables, constraints, ignore_port_fields=True
        ),
        local_sets=model.local_sets,
    )


def _normalize_objective_contributions(
    contributions: Dict[str, ExpressionNode],
    parameters: Dict[str, Parameter],
    variables: Dict[str, Variable],
) -> Dict[str, ExpressionNode]:
    """
    Tolerate absence of expec() in objective contributions that carry a residual
    scenario dimension (IndexingStructure(time=False, scenario=True)).

    Such contributions are automatically wrapped with expec(), applying
    expectation (average-over-scenarios) semantics, and a UserWarning is emitted
    so authors can add expec() explicitly at their convenience.

    Contributions that are already fully scalar, or already wrapped in expec(),
    are returned unchanged with no warning.

    This implements the iso-format behaviour of the GEMS format (Issue #76).

    TODO: This auto-wrapping is a temporary compatibility shim. Once the expec()
    operator is required in objective contributions, this function should be
    removed and authors should be required to write expec() explicitly.
    """

    provider = _make_structure_provider(parameters, variables)
    result: Dict[str, ExpressionNode] = {}
    for contrib_id, expr in contributions.items():
        structure = _safe_indexation(
            expr, provider, f"objective contribution '{contrib_id}'"
        )
        if structure is None:
            raise ValueError(
                f"Objective contribution '{contrib_id}' contains an unresolved port field."
            )
        if structure == IndexingStructure(time=False, scenario=True):
            warnings.warn(
                f"Objective contribution '{contrib_id}' has a scenario dimension "
                "but no explicit expec() operator. "
                "Expectation semantics (average over scenarios) are applied "
                "automatically. Add expec() explicitly to suppress this warning.",
                UserWarning,
                stacklevel=4,
            )
            expr = expr.expec()
        result[contrib_id] = expr
    return result


def _is_objective_contribution_valid(
    objective_contribution: ExpressionNode, provider: IndexingStructureProvider
) -> bool:
    if not is_linear(objective_contribution):
        raise ValueError("Objective contribution must be a linear expression.")

    objective_structure = compute_indexation(objective_contribution, provider)

    if objective_structure != IndexingStructure(time=False, scenario=False):
        raise ValueError("Objective contribution should be a real-valued expression.")
    # TODO: We should also check that the number of instances is equal to 1, but this would require a linearization here, do not want to do that for now...
    return True


def _check_bound_sets(
    bound_expr: ExpressionNode,
    owner_sets: Optional[FrozenSet[str]],
    owner_local_sets: FrozenSet[str],
    owner: str,
    kind: str,
    providers: _ModelProviders,
) -> None:
    """A bound may not be indexed by a set its owner is not indexed by.
    `owner_sets` is None when the owner contains a port field."""
    structure = _safe_indexation(
        bound_expr, providers.strict, f"{kind.lower()} of {owner}"
    )
    if structure is None or owner_sets is None:
        # A port field may bring global sets, never local ones: check those only.
        stray = providers.local_sets_of(bound_expr) - owner_local_sets
    else:
        stray = structure.sets - owner_sets
    if stray:
        raise ValueError(
            f"{kind} of {owner} is indexed by set(s) {sorted(stray)} "
            f"that {owner} is not indexed by."
        )


def _check_local_set_crosses_port(
    definition: PortFieldDefinition, providers: _ModelProviders
) -> None:
    port_field = f"{definition.port_field.port_name}.{definition.port_field.field_name}"
    _safe_indexation(
        definition.definition,
        providers.strict,
        f"port field definition '{port_field}'",
    )
    crossing = providers.local_sets_of(definition.definition)
    if crossing:
        raise ValueError(
            f"Port field definition for '{port_field}' is still indexed by local "
            f"set(s) {sorted(crossing)}; wrap it in sum_over(...) before it "
            "can cross a port."
        )


def _check_model_set_indexing(model: "Model", providers: _ModelProviders) -> None:
    for c in model.get_all_constraints():
        owner = f"constraint '{c.name}'"
        expr_structure = _safe_indexation(c.expression, providers.strict, owner)
        expr_sets = expr_structure.sets if expr_structure is not None else None
        expr_local_sets = providers.local_sets_of(c.expression)
        for kind, bound in (
            ("Lower bound", c.lower_bound),
            ("Upper bound", c.upper_bound),
        ):
            _check_bound_sets(bound, expr_sets, expr_local_sets, owner, kind, providers)

    for eo_id, eo_expr in (model.extra_outputs or {}).items():
        _safe_indexation(eo_expr, providers.strict, f"extra-output '{eo_id}'")

    for var in model.variables.values():
        owner = f"variable '{var.name}'"
        sets = var.structure.sets
        for kind, var_bound in (
            ("Lower bound", var.lower_bound),
            ("Upper bound", var.upper_bound),
        ):
            if var_bound is not None:
                _check_bound_sets(var_bound, sets, sets, owner, kind, providers)

    for definition in model.port_fields_definitions.values():
        _check_local_set_crosses_port(definition, providers)


def _iter_nodes(node: ExpressionNode) -> Iterator[ExpressionNode]:
    """*node* and every node below it."""
    yield node
    for f in dataclasses.fields(node):
        value = getattr(node, f.name)
        for child in value if isinstance(value, list) else [value]:
            if isinstance(child, ExpressionNode):
                yield from _iter_nodes(child)


def _model_expressions(model: "Model") -> Iterator[Tuple[str, ExpressionNode]]:
    """Every expression of *model*, with a description of where it is."""
    for c in model.get_all_constraints():
        for expr in (c.expression, c.lower_bound, c.upper_bound):
            yield f"constraint '{c.name}'", expr
    for v in model.variables.values():
        for bound in (v.lower_bound, v.upper_bound):
            if bound is not None:
                yield f"variable '{v.name}'", bound
    for name, expr in (model.objective_contributions or {}).items():
        yield f"objective contribution '{name}'", expr
    for name, expr in (model.extra_outputs or {}).items():
        yield f"extra output '{name}'", expr
    for port_field, definition in model.port_fields_definitions.items():
        yield (
            f"port field definition '{port_field.port_name}.{port_field.field_name}'",
            definition.definition,
        )


def sets_used_by_model(model: "Model") -> Set[str]:
    """Sets indexing some parameter or variable of *model*, or summed over by a
    sum_over (whose operand may not be indexed by it)."""
    used: Set[str] = set()
    for p in model.parameters.values():
        used |= p.structure.sets
    for v in model.variables.values():
        used |= v.structure.sets
    for _, expr in _model_expressions(model):
        used |= {n.set_id for n in _iter_nodes(expr) if isinstance(n, SumOverNode)}
    return used


_TIME_OPERATOR_KINDS = {
    TimeShiftNode: "time shift",
    TimeEvalNode: "time index",
    TimeSumNode: "time sum",
}


def _index_amounts(
    node: TimeShiftNode | TimeEvalNode | TimeSumNode,
) -> Iterator[Tuple[ExpressionNode, ExpressionNode]]:
    """The index amounts of a time operator: (expression shown, amount)."""
    if isinstance(node, TimeShiftNode):
        yield node.time_shift, node.time_shift
    elif isinstance(node, TimeEvalNode):
        yield node.eval_time, node.eval_time
    else:
        for bound in (node.from_time, node.to_time):
            value = bound.offset if isinstance(bound, RelativeTimeNode) else bound
            yield bound, value


def _check_index_amounts(model: "Model", provider: IndexingStructureProvider) -> None:
    """A time shift, time index, time sum bound (an absolute bound, or the
    offset of a bound relative to ``t``), set index (``x[fuel=a]``) or set shift
    (``x[fuel+a]``) must be time-independent and contain no variable, port field
    or time operator; a set index or shift must not depend on the indexed set.
    A time shift, time index or time sum with bounds must apply to an
    expression that depends on time (``sum(y)`` need not). This depends on the
    declared structure only, not on the data."""
    for where, expr in _model_expressions(model):
        for node in _iter_nodes(expr):
            if isinstance(node, SetIndexNode):
                for kind, value in (
                    ("index", node.position),
                    ("shift", node.relative_shift),
                ):
                    if value is None:
                        continue
                    amount = f"'{print_expr(value)}'"
                    prefix = f"Model '{model.id}', {where}: the set {kind} {amount}"
                    structure = _check_index_amount(prefix, value, provider, where)
                    if structure is not None and node.set_id in structure.sets:
                        raise ValueError(
                            f"Model '{model.id}', {where}: the '{node.set_id}' "
                            f"{kind} {amount} depends on '{node.set_id}', but must not."
                        )
                continue
            if not isinstance(node, (TimeShiftNode, TimeEvalNode, TimeSumNode)):
                continue
            kind = _TIME_OPERATOR_KINDS[type(node)]
            amount_kind = f"{kind} bound" if isinstance(node, TimeSumNode) else kind
            for shown, value in _index_amounts(node):
                prefix = f"Model '{model.id}', {where}: the {amount_kind} '{print_expr(shown)}'"
                _check_index_amount(prefix, value, provider, where)
            prefix = f"Model '{model.id}', {where}: the {kind} of '{print_expr(node.operand)}'"
            _check_time_operand(prefix, node.operand, provider, where)


def _check_time_operand(
    prefix: str,
    operand: ExpressionNode,
    provider: IndexingStructureProvider,
    where: str,
) -> None:
    structure = _safe_indexation(operand, provider, where)
    # None: the structure is known once ports are resolved.
    if structure is not None and not structure.time:
        raise ValueError(f"{prefix} reads an expression that does not depend on time.")


def _check_index_amount(
    prefix: str,
    value: ExpressionNode,
    provider: IndexingStructureProvider,
    where: str,
) -> Optional[IndexingStructure]:
    """Returns the structure of *value* (None next to a port field). The
    variable, port field and time operator checks are only reachable from the
    Python API: the grammar already rejects them in YAML libraries."""
    nodes = list(_iter_nodes(value))
    if any(isinstance(n, (PortFieldNode, PortFieldAggregatorNode)) for n in nodes):
        raise ValueError(f"{prefix} cannot contain a port field.")
    if not is_constant(value):
        raise ValueError(f"{prefix} cannot contain a variable.")
    time_operators = (TimeShiftNode, TimeEvalNode, TimeSumNode, AllTimeSumNode)
    if any(isinstance(n, time_operators) for n in nodes):
        raise ValueError(f"{prefix} cannot contain a time operator.")
    structure = _safe_indexation(value, provider, where)
    if structure is None or not structure.time:
        return structure
    names = sorted(
        {
            n.name
            for n in nodes
            if isinstance(n, ParameterNode)
            and provider.get_parameter_structure(n.name).time
        }
    )
    raise ValueError(
        f"{prefix} depends on time, but must be time-independent. Declare "
        + ", ".join(f"'{name}'" for name in names)
        + " with `time-dependent: false`."
    )


@dataclass(frozen=True)
class ModelPort:
    """
    Instance of a port as a model member.

    A model may carry multiple ports of the same type.
    For example, the 2 ports at line extremities.
    """

    port_type: PortType
    port_name: str

    def replicate(self, /, **changes: Any) -> "ModelPort":
        return replace(self, **changes)


@dataclass(frozen=True)
class Model:
    """
    Defines a model that can be referenced by actual components.
    A model defines the behaviour of those components.
    """

    id: str
    constraints: Dict[str, Constraint] = field(default_factory=dict)
    binding_constraints: Dict[str, Constraint] = field(default_factory=dict)
    inter_block_dyn: bool = False
    parameters: Dict[str, Parameter] = field(default_factory=dict)
    variables: Dict[str, Variable] = field(default_factory=dict)
    objective_contributions: Optional[Dict[str, ExpressionNode]] = None
    ports: Dict[str, ModelPort] = field(default_factory=dict)
    port_fields_definitions: Dict[PortFieldId, PortFieldDefinition] = field(
        default_factory=dict
    )
    extra_outputs: Optional[Dict[str, ExpressionNode]] = None
    properties: List[str] = field(default_factory=list)
    local_sets: FrozenSet[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        providers = _model_providers(self)
        _check_index_amounts(self, providers.strict)
        # Validate each contribution if present
        if self.objective_contributions:
            for expr in self.objective_contributions.values():
                _is_objective_contribution_valid(expr, providers.strict)

        _check_model_set_indexing(self, providers)

        for definition in self.port_fields_definitions.values():
            port_name = definition.port_field.port_name
            port_field = definition.port_field.field_name
            port = self.ports.get(port_name, None)
            if port is None:
                raise ValueError(f"Invalid port in port field definition: {port_name}")
            if port_field not in [f.name for f in port.port_type.fields]:
                raise ValueError(
                    f"Invalid port field in port field definition: {port_field}"
                )

    def get_all_constraints(self) -> Iterable[Constraint]:
        """
        Get binding constraints and inner constraints altogether.
        """
        return itertools.chain(
            self.binding_constraints.values(), self.constraints.values()
        )

    def replicate(self, /, **changes: Any) -> "Model":
        # Shallow copy
        return replace(self, **changes)


def model(
    id: str,
    constraints: Optional[Iterable[Constraint]] = None,
    binding_constraints: Optional[Iterable[Constraint]] = None,
    parameters: Optional[Iterable[Parameter]] = None,
    variables: Optional[Iterable[Variable]] = None,
    objective_contributions: Optional[Dict[str, ExpressionNode]] = None,
    inter_block_dyn: bool = False,
    ports: Optional[Iterable[ModelPort]] = None,
    port_fields_definitions: Optional[Iterable[PortFieldDefinition]] = None,
    extra_outputs: Optional[Dict[str, ExpressionNode]] = None,
    properties: Optional[Iterable[str]] = None,
    local_sets: Optional[Iterable[str]] = None,
) -> Model:
    """
    Utility method to create Models from relaxed arguments
    """
    # Build dicts upfront so we can inspect indexing structure before Model construction.
    params_dict = {p.name: p for p in parameters} if parameters else {}
    vars_dict = {v.name: v for v in variables} if variables else {}

    # Auto-wrap any objective contribution that has a residual scenario dimension
    # without an explicit expec() (Issue #76, iso-format behaviour).
    if objective_contributions:
        objective_contributions = _normalize_objective_contributions(
            objective_contributions, params_dict, vars_dict
        )

    existing_port_names = {}
    if ports:
        for port in ports:
            port_name = port.port_name
            if port_name not in existing_port_names:
                existing_port_names[port_name] = port
            else:
                raise ValueError(
                    f"2 ports have the same name inside the model, it's not authorized : {port_name}"
                )
    return Model(
        id=id,
        constraints={c.name: c for c in constraints} if constraints else {},
        binding_constraints=(
            {c.name: c for c in binding_constraints} if binding_constraints else {}
        ),
        parameters=params_dict,
        variables=vars_dict,
        objective_contributions=objective_contributions,
        inter_block_dyn=inter_block_dyn,
        ports=existing_port_names,
        port_fields_definitions=(
            {d.port_field: d for d in port_fields_definitions}
            if port_fields_definitions
            else {}
        ),
        extra_outputs=extra_outputs,
        properties=list(properties) if properties else [],
        local_sets=frozenset(local_sets) if local_sets else frozenset(),
    )

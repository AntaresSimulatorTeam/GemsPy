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


import pytest

from gems_craft.expression import literal, param, relative_time, var
from gems_craft.expression.expression import (
    DualNode,
    ExpressionNode,
    LowerBoundNode,
    ReducedCostNode,
    UpperBoundNode,
    port_field,
)
from gems_craft.expression.indexing import (
    IndexingStructureProvider,
    IndexingUsageError,
    UnresolvedPortFieldError,
    compute_indexation,
)
from gems_craft.expression.indexing_structure import IndexingStructure


class StructureProvider(IndexingStructureProvider):
    def get_component_variable_structure(
        self, component_id: str, name: str
    ) -> IndexingStructure:
        return IndexingStructure(True, True)

    def get_component_parameter_structure(
        self, component_id: str, name: str
    ) -> IndexingStructure:
        return IndexingStructure(True, True)

    def get_parameter_structure(self, name: str) -> IndexingStructure:
        return IndexingStructure(True, True)

    def get_variable_structure(self, name: str) -> IndexingStructure:
        return IndexingStructure(True, True)

    def get_constraint_structure(self, name: str) -> IndexingStructure:
        return IndexingStructure(True, True)


def test_shift() -> None:
    x = var("x")
    expr = x.shift(1)

    provider = StructureProvider()
    assert compute_indexation(expr, provider) == IndexingStructure(True, True)


def test_time_eval() -> None:
    x = var("x")
    expr = x.eval(1)

    provider = StructureProvider()
    assert compute_indexation(expr, provider) == IndexingStructure(False, True)


def test_time_sum() -> None:
    x = var("x")
    expr = x.time_sum(1, 4)
    provider = StructureProvider()

    assert compute_indexation(expr, provider) == IndexingStructure(True, True)


def test_sum_over_whole_block() -> None:
    x = var("x")
    expr = x.time_sum()
    provider = StructureProvider()

    assert compute_indexation(expr, provider) == IndexingStructure(False, True)


def test_expectation() -> None:
    x = var("x")
    expr = x.expec()
    provider = StructureProvider()

    assert compute_indexation(expr, provider) == IndexingStructure(True, False)


def test_indexing_structure_comparison() -> None:
    free = IndexingStructure(True, True)
    constant = IndexingStructure(False, False)
    assert free | constant == IndexingStructure(True, True)


def test_multiplication_of_differently_indexed_terms() -> None:
    x = var("x")
    p = param("p")
    expr = p * x

    class CustomStructureProvider(IndexingStructureProvider):
        def get_component_variable_structure(
            self, component_id: str, name: str
        ) -> IndexingStructure:
            raise NotImplementedError()

        def get_component_parameter_structure(
            self, component_id: str, name: str
        ) -> IndexingStructure:
            raise NotImplementedError()

        def get_parameter_structure(self, name: str) -> IndexingStructure:
            return IndexingStructure(False, False)

        def get_variable_structure(self, name: str) -> IndexingStructure:
            return IndexingStructure(True, True)

        def get_constraint_structure(self, name: str) -> IndexingStructure:
            raise NotImplementedError()

    provider = CustomStructureProvider()

    assert compute_indexation(expr, provider) == IndexingStructure(True, True)


def test_dual_reduced_cost_indexing() -> None:
    provider = StructureProvider()
    assert compute_indexation(DualNode("balance"), provider) == IndexingStructure(
        True, True
    )
    assert compute_indexation(ReducedCostNode("p"), provider) == IndexingStructure(
        True, True
    )


class _SetStructureProvider(IndexingStructureProvider):
    """Variable 'x' varies over time and the sets 'fuel' and 'segment';
    parameters vary over scenarios only."""

    def get_parameter_structure(self, name: str) -> IndexingStructure:
        return IndexingStructure(False, True)

    def get_variable_structure(self, name: str) -> IndexingStructure:
        return IndexingStructure(True, False, frozenset({"fuel", "segment"}))

    def get_constraint_structure(self, name: str) -> IndexingStructure:
        raise NotImplementedError()


_X_NO_SET = var("x").sum_over("fuel").sum_over("segment")


@pytest.mark.parametrize(
    "expr, scenario, sets",
    [
        # an explicit position or a sum_over removes the set dimension...
        (var("x").set_index("fuel", position=literal(2)), False, {"segment"}),
        (var("x").sum_over("fuel"), False, {"segment"}),
        # ...a bare or relative-shift index keeps it
        (var("x").set_index("fuel"), False, {"fuel", "segment"}),
        (
            var("x").set_index("fuel", relative_shift=literal(1)),
            False,
            {"fuel", "segment"},
        ),
        # the position or shift brings its own scenario dependency
        (var("x").set_index("fuel", position=param("p")), True, {"segment"}),
        (
            var("x").set_index("fuel", relative_shift=param("p")),
            True,
            {"fuel", "segment"},
        ),
        # operands after a time/scenario-varying one still contribute their sets
        (_X_NO_SET * param("p") + var("x"), True, {"fuel", "segment"}),
    ],
)
def test_set_index_and_sum_over_structure(
    expr: ExpressionNode, scenario: bool, sets: set
) -> None:
    assert compute_indexation(expr, _SetStructureProvider()) == IndexingStructure(
        True, scenario, frozenset(sets)
    )


def test_lower_upper_bound_indexing() -> None:
    provider = StructureProvider()
    assert compute_indexation(LowerBoundNode("x"), provider) == IndexingStructure(
        True, True
    )
    assert compute_indexation(UpperBoundNode("x"), provider) == IndexingStructure(
        True, True
    )


class ConstantParameterProvider(StructureProvider):
    def get_parameter_structure(self, name: str) -> IndexingStructure:
        return IndexingStructure(False, False)


_PORT = port_field("p", "f").sum_connections()
_BAD_INDEX = param("p").set_index("fuel")


@pytest.mark.parametrize(
    "expr, error",
    [
        (_PORT, UnresolvedPortFieldError),
        # an invalid set index is still reported next to an unresolved port field
        (_PORT + _BAD_INDEX, IndexingUsageError),
        (_BAD_INDEX + _PORT, IndexingUsageError),
    ],
)
def test_indexing_errors(expr: ExpressionNode, error: type) -> None:
    with pytest.raises(error):
        compute_indexation(expr, ConstantParameterProvider())


def test_sum_over_unindexed_operand_warns() -> None:
    x = var("x")
    provider = _SetStructureProvider()
    with pytest.warns(UserWarning, match="not indexed by .other."):
        compute_indexation(x.sum_over("other"), provider)


def test_time_sum_with_mixed_bounds_of_a_constant_depends_on_time() -> None:
    # sum(0 .. t, k) = (t + 1) * k: the number of terms changes with t.
    expr = param("k").time_sum_between(0, relative_time(0))

    assert compute_indexation(expr, ConstantParameterProvider()) == IndexingStructure(
        True, False
    )


class NamedParameterProvider(StructureProvider):
    """d varies in time only, p in scenario only, f over the set 'fuel' only."""

    def get_parameter_structure(self, name: str) -> IndexingStructure:
        return {
            "d": IndexingStructure(True, False),
            "p": IndexingStructure(False, True),
            "f": IndexingStructure(False, False, frozenset({"fuel"})),
        }[name]


@pytest.mark.parametrize(
    "start, end, expected",
    [
        pytest.param(0, param("p"), IndexingStructure(False, True), id="absolute"),
        pytest.param(
            0, relative_time(param("p")), IndexingStructure(True, True), id="mixed"
        ),
        pytest.param(
            relative_time(-param("p")),
            relative_time(0),
            IndexingStructure(True, True),
            id="relative",
        ),
    ],
)
def test_time_sum_with_scenario_dependent_bound_depends_on_scenario(
    start, end, expected
) -> None:
    expr = param("d").time_sum_between(start, end)

    assert compute_indexation(expr, NamedParameterProvider()) == expected


@pytest.mark.parametrize(
    "expr, expected",
    [
        # d read at t + p: a time step per scenario
        pytest.param(
            param("d").shift(param("p")), IndexingStructure(True, True), id="shift"
        ),
        # d read at a time step per scenario
        pytest.param(
            param("d").eval(param("p")), IndexingStructure(False, True), id="index"
        ),
        # one delay, or one window, per fuel
        pytest.param(
            param("d").shift(-param("f")),
            IndexingStructure(True, False, frozenset({"fuel"})),
            id="shift-per-set-element",
        ),
        pytest.param(
            param("d").time_sum_between(0, param("f")),
            IndexingStructure(False, False, frozenset({"fuel"})),
            id="sum-bound-per-set-element",
        ),
        pytest.param(
            param("d").time_sum_between(relative_time(-param("f")), relative_time(0)),
            IndexingStructure(True, False, frozenset({"fuel"})),
            id="relative-sum-bound-per-set-element",
        ),
    ],
)
def test_time_operator_given_by_a_parameter(expr, expected) -> None:
    assert compute_indexation(expr, NamedParameterProvider()) == expected


def test_power_of_differently_indexed_terms() -> None:
    class CustomStructureProvider(StructureProvider):
        def get_parameter_structure(self, name: str) -> IndexingStructure:
            return IndexingStructure(name == "p_time", name == "p_scenario")

    assert compute_indexation(
        param("p_time") ** param("p_scenario"), CustomStructureProvider()
    ) == IndexingStructure(True, True)

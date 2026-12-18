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

import io

import pytest

from gems_craft.model.library import Library
from gems_craft.model.parsing import parse_yaml_library
from gems_craft.model.resolve_library import resolve_library

_FLOW_PORT_TYPE = "port-types: [{id: flow, fields: [{id: flow}]}]"


def _lib(*lines: str) -> str:
    """A library `l` with the given (already indented by 2) top-level lines."""
    return "library:\n  id: l\n" + "".join(f"  {line}\n" for line in lines)


def _model_lib(model: str, *top: str) -> str:
    return _lib(*top, "models:", f"  - {{id: m, {model}}}")


def _port_lib(definition: str) -> str:
    return _lib(
        _FLOW_PORT_TYPE,
        "sets: [{id: fuel}]",
        "models:",
        "  - id: m",
        "    sets: [{id: segment}]",
        "    parameters: [{id: gen, indexed-by: [segment]}, {id: cap, indexed-by: [fuel]}]",
        "    ports: [{id: injection_port, type: flow}]",
        "    port-field-definitions:",
        f"      - {{port: injection_port, field: flow, definition: '{definition}'}}",
    )


def _connected_lib(constraint: str, *lines: str) -> str:
    """A model with a local set `segment` and the given constraint, which reads
    sum_connections(in_port.flow)."""
    return _lib(
        _FLOW_PORT_TYPE,
        "models:",
        "  - id: m",
        "    sets: [{id: segment}]",
        "    parameters: [{id: p, indexed-by: [segment]}]",
        "    variables: [{id: x}]",
        "    ports: [{id: in_port, type: flow}, {id: out_port, type: flow}]",
        f"    constraints: [{constraint}]",
        *(f"    {line}" for line in lines),
    )


_DUAL_CONSTRAINT = "{id: c, expression: 'x + sum_connections(in_port.flow) <= p'}"


def _dual_lib(extra_output: str) -> str:
    """An extra output reading the dual of a constraint with sum_connections."""
    return _connected_lib(
        _DUAL_CONSTRAINT, f"extra-outputs: [{{id: o, expression: '{extra_output}'}}]"
    )


def _delay_lib(upper_bound: str) -> str:
    """A variable bound using a delay `d` indexed by a set the variable lacks."""
    return _model_lib(
        "parameters: [{id: k}, {id: d, time-dependent: false, indexed-by: [fuel]}], "
        f"variables: [{{id: x, upper-bound: '{upper_bound}'}}]",
        _FUEL,
    )


_FUEL = "sets: [{id: fuel}]"
_P_FUEL = "parameters: [{id: cap, indexed-by: [fuel]}]"

# (library yaml, expected error regex or None when resolution must succeed)
_CASES = {
    "local set collides with global set": (
        _model_lib("sets: [{id: fuel}]", _FUEL),
        "collides with",
    ),
    "local set unrelated to global set": (
        _model_lib("sets: [{id: segment}]", _FUEL),
        None,
    ),
    "indexed-by undeclared set": (
        _model_lib("parameters: [{id: p, indexed-by: [fuel]}]"),
        "undeclared set",
    ),
    "set index on variable not indexed by it": (
        _model_lib(
            "parameters: [{id: p}], variables: [{id: x}], "
            "constraints: [{id: c, expression: 'x[fuel] <= p'}]",
            _FUEL,
        ),
        "not indexed by 'fuel'",
    ),
    "set position depending on the indexed set": (
        _model_lib(
            "parameters: [{id: a, time-dependent: false, indexed-by: [fuel]}], "
            "variables: [{id: x, indexed-by: [fuel]}], "
            "constraints: [{id: c, expression: 'x[fuel=a] <= 0'}]",
            _FUEL,
        ),
        "the 'fuel' index 'a' depends on 'fuel', but must not.",
    ),
    "set shift depending on the indexed set": (
        _model_lib(
            "parameters: [{id: a, time-dependent: false, indexed-by: [fuel]}], "
            "variables: [{id: x, indexed-by: [fuel]}], "
            "constraints: [{id: c, expression: 'x[fuel+a] <= 0'}]",
            _FUEL,
        ),
        "the 'fuel' shift 'a' depends on 'fuel', but must not.",
    ),
    "variable bound with a set position depending on the indexed set": (
        _model_lib(
            "parameters: [{id: a, time-dependent: false, indexed-by: [fuel]}, {id: cap, indexed-by: [fuel]}], "
            "variables: [{id: x, indexed-by: [fuel], upper-bound: 'cap[fuel=a]'}]",
            _FUEL,
        ),
        "variable 'x': the 'fuel' index 'a' depends on 'fuel', but must not.",
    ),
    "set position depending on another set": (
        _model_lib(
            "sets: [{id: segment}], parameters: [{id: a, time-dependent: false, indexed-by: [segment]}], "
            "variables: [{id: x, indexed-by: [fuel]}], "
            "constraints: [{id: c, expression: 'x[fuel=a] <= 0'}]",
            _FUEL,
        ),
        None,
    ),
    "constraint bound with an invalid set index": (
        _model_lib(
            "parameters: [{id: p}], variables: [{id: x}], "
            "constraints: [{id: c, expression: x, lower-bound: 'p[fuel]'}]",
            _FUEL,
        ),
        "not indexed by 'fuel'",
    ),
    "constraint bound indexed by a set the expression lacks": (
        _model_lib(
            f"{_P_FUEL}, variables: [{{id: x}}], "
            "constraints: [{id: c, expression: x, upper-bound: 'cap[fuel]'}]",
            _FUEL,
        ),
        "that constraint 'c' is not indexed by",
    ),
    "constraint bound indexed by a set the expression has": (
        _model_lib(
            f"{_P_FUEL}, variables: [{{id: x, indexed-by: [fuel]}}], "
            "constraints: [{id: c, expression: 'x[fuel]', upper-bound: 'cap[fuel]'}]",
            _FUEL,
        ),
        None,
    ),
    "bound indexed by a set the variable lacks": (
        _model_lib(
            f"{_P_FUEL}, variables: [{{id: x, upper-bound: 'cap[fuel]'}}]", _FUEL
        ),
        "that variable 'x' is not indexed by",
    ),
    "bound summed over a set the variable lacks": (
        _model_lib(
            f"{_P_FUEL}, variables: [{{id: x, upper-bound: 'sum_over(fuel, cap[fuel])'}}]",
            _FUEL,
        ),
        None,
    ),
    "bound indexed by a set the variable has": (
        _model_lib(
            f"{_P_FUEL}, variables: "
            "[{id: x, indexed-by: [fuel], upper-bound: 'cap[fuel]'}]",
            _FUEL,
        ),
        None,
    ),
    "port field indexed by local set": (
        _port_lib("gen[segment]"),
        "wrap it in sum_over",
    ),
    "port field summed over local set": (
        _port_lib("sum_over(segment, gen[segment])"),
        None,
    ),
    # global sets, unlike local ones, may cross a port
    "port field indexed by global set": (_port_lib("cap[fuel]"), None),
    "set index on dual of constraint with sum_connections": (
        _dual_lib("(dual(c))[segment=0]"),
        None,
    ),
    "time shift of dual of constraint with sum_connections": (
        _dual_lib("(dual(c))[t-1]"),
        None,
    ),
    # a port field brings global sets only: local ones are still checked
    "constraint bound with a local set, next to a port field": (
        _connected_lib(
            "{id: c, expression: 'x + sum_connections(in_port.flow)', upper-bound: p}"
        ),
        "that constraint 'c' is not indexed by",
    ),
    "port field with a local set, next to a dual of a connected constraint": (
        _connected_lib(
            _DUAL_CONSTRAINT,
            "port-field-definitions: "
            "[{port: out_port, field: flow, definition: 'p[segment] + dual(c)'}]",
        ),
        "wrap it in sum_over",
    ),
    "time shift depending on a set the variable lacks": (
        _delay_lib("k[t-d]"),
        "that variable 'x' is not indexed by",
    ),
    "time sum bound depending on a set the variable lacks": (
        _delay_lib("sum(t-d .. t, k)"),
        "that variable 'x' is not indexed by",
    ),
    "invalid set index inside a time shift": (
        _model_lib(
            "parameters: [{id: p}], extra-outputs: [{id: o, expression: '(p[fuel])[t-1]'}]",
            _FUEL,
        ),
        r"not indexed by 'fuel'.*\(in extra output 'o'\)",
    ),
    "global set declared twice": (
        _lib("sets: [{id: fuel}, {id: fuel}]", "models: [{id: m}]"),
        "defined twice",
    ),
    "local set declared twice": (
        _model_lib("sets: [{id: segment}, {id: segment}]"),
        "defined twice",
    ),
}


@pytest.mark.parametrize("yaml, error", _CASES.values(), ids=_CASES.keys())
def test_set_resolution(yaml: str, error: "str | None") -> None:
    lib = parse_yaml_library(io.StringIO(yaml))
    if error is None:
        resolve_library([lib])
    else:
        with pytest.raises(ValueError, match=error):
            resolve_library([lib])


def _set_lib(id: str, dependencies: str = "[]", sets: str = "[{id: fuel}]") -> str:
    return (
        f"library: {{id: {id}, dependencies: {dependencies}, sets: {sets}, "
        "models: [{id: m}]}"
    )


def _resolve(*libs: str, preloaded: "list[Library] | None" = None) -> dict:
    return resolve_library(
        [parse_yaml_library(io.StringIO(lib)) for lib in libs], preloaded
    )


@pytest.mark.parametrize(
    "libs, error",
    [
        pytest.param(
            [_set_lib("a"), _set_lib("b", "[a]")], "defined twice", id="dependency"
        ),
        pytest.param([_set_lib("a"), _set_lib("b")], "defined twice", id="independent"),
        # an unrelated global set of the same name could reach it through a port
        pytest.param(
            [_set_lib("a"), _model_lib("sets: [{id: fuel}]")],
            "collides with",
            id="local set of another library",
        ),
    ],
)
def test_set_declared_by_two_libraries_raises(libs: "list[str]", error: str) -> None:
    with pytest.raises(ValueError, match=error):
        _resolve(*libs)


def test_global_set_inherited_through_several_dependencies() -> None:
    resolved = _resolve(
        _set_lib("a"), _set_lib("b", "[a]", "[]"), _set_lib("c", "[a, b]", "[]")
    )
    assert resolved["c"].sets == {"fuel"}


@pytest.mark.parametrize("dependencies", ["[]", "[a]"])
def test_global_set_of_preloaded_library(dependencies: str) -> None:
    preloaded = _resolve(_set_lib("a"))["a"]
    lib = _lib(
        f"dependencies: {dependencies}",
        "models: [{id: m, parameters: [{id: p, indexed-by: [fuel]}]}]",
    )
    assert _resolve(lib, preloaded=[preloaded])["l"].sets == {"fuel"}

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

"""Benders decomposition by scenario, time block and split-by axes.

Equivalence check, without a Benders solver: fixing every coupling instance at
its value in the frontal optimum, the master and subproblem objectives must add
up to the frontal optimum.
"""

from pathlib import Path
from typing import Any, Dict, List

import highspy
import numpy as np
import pandas as pd
import pytest

from gems_craft.expression.expression import literal, param, var
from gems_craft.expression.indexing_structure import IndexingStructure
from gems_craft.model import (
    Constraint,
    ModelPort,
    float_parameter,
    float_variable,
    model,
)
from gems_craft.model.port import PortFieldDefinition, PortFieldId
from gems_craft.optim_config.parsing import OptimConfig
from gems_craft.optim_config.validation import validate_optim_config
from gems_craft.study import (
    ConstantData,
    DataBase,
    PortRef,
    Study,
    System,
    TimeScenarioSeriesData,
    create_component,
)
from gems_runner.session import SimulationSession
from gems_runner.simulation import TimeBlock, build_problem, write_benders_files
from gems_runner.simulation.decomposition import (
    BendersProblems,
    DecomposedProblem,
    _instance_name,
    build_benders_problems,
)
from gems_runner.simulation.optimization import OptimizationProblem
from tests.e2e.functional.libs.standard import (
    BALANCE_PORT_TYPE,
    CONSTANT,
    DEMAND_MODEL,
    GENERATOR_MODEL,
    LINK_MODEL,
    NODE_WITH_SPILL_AND_ENS,
)

CANDIDATE = model(
    id="CANDIDATE",
    parameters=[
        float_parameter("op_cost", CONSTANT),
        float_parameter("invest_cost", CONSTANT),
    ],
    variables=[
        float_variable("generation", lower_bound=literal(0)),
        float_variable(
            "p_max",
            lower_bound=literal(0),
            upper_bound=literal(1000),
            structure=CONSTANT,
        ),
    ],
    ports=[ModelPort(port_type=BALANCE_PORT_TYPE, port_name="balance_port")],
    port_fields_definitions=[
        PortFieldDefinition(
            port_field=PortFieldId("balance_port", "flow"),
            definition=var("generation"),
        )
    ],
    constraints=[
        Constraint(name="max_generation", expression=var("generation") <= var("p_max"))
    ],
    objective_contributions={
        "operational": (param("op_cost") * var("generation")).time_sum().expec(),
        "investment": param("invest_cost") * var("p_max"),
    },
)

YEAR = frozenset({"year"})
YEARLY_CANDIDATE = model(
    id="YEARLY",
    parameters=[
        float_parameter("demand", IndexingStructure(True, True, YEAR)),
        float_parameter("invest_cost", IndexingStructure(False, False, YEAR)),
    ],
    variables=[
        float_variable(
            "ens", lower_bound=literal(0), structure=IndexingStructure(True, True, YEAR)
        ),
        float_variable(
            "capacity",
            lower_bound=literal(0),
            structure=IndexingStructure(False, False, YEAR),
        ),
    ],
    constraints=[
        Constraint(
            name="adequacy",
            expression=var("capacity") + var("ens") >= param("demand"),
        )
    ],
    objective_contributions={
        "ens_cost": (literal(1000) * var("ens")).sum_over("year").time_sum().expec(),
        "invest": (param("invest_cost") * var("capacity")).sum_over("year"),
    },
)


def _config(
    resolution: Dict[str, Any], models: List[Dict[str, Any]], horizon: int
) -> OptimConfig:
    return OptimConfig.model_validate(
        {
            "time-scope": {"first-time-step": 0, "last-time-step": horizon - 1},
            "scenario-scope": {"include": ["0-1"]},
            "resolution": {"mode": "benders-decomposition", **resolution},
            "models": models,
        }
    )


def _series(values: List[List[float]]) -> TimeScenarioSeriesData:
    return TimeScenarioSeriesData(pd.DataFrame(values))


def _frontal(study: Study, horizon: int) -> OptimizationProblem:
    problem = build_problem(study, TimeBlock(0, list(range(horizon))), [0, 1])
    problem.solve(solver_name="highs")
    assert problem.termination_condition == "optimal"
    return problem


def _frontal_coupling_values(
    frontal: OptimizationProblem, couplings: List[tuple]
) -> Dict[str, float]:
    values: Dict[str, float] = {}
    for model_id, var_name in couplings:
        labels = frontal.get_variable_labels(model_id, var_name)
        solution = frontal.get_variable_solution(model_id, var_name)
        assert labels is not None and solution is not None
        for idx, label in np.ndenumerate(labels.values):
            if label >= 0:
                name = _instance_name(frontal, var_name, labels, idx)
                values[name] = float(solution.values[idx])
    return values


def _solve_fixed(part: DecomposedProblem, fixed: Dict[str, float]) -> float:
    """Objective of *part*, its coupling instances fixed at *fixed*."""
    h = part.to_highspy()
    for col, name in part.couplings.items():
        h.changeColBounds(col, fixed[name], fixed[name])
    h.run()
    assert h.getModelStatus().name == "kOptimal"
    return float(h.getInfo().objective_function_value)


def _assert_equivalent(
    benders: BendersProblems, frontal: OptimizationProblem, couplings: List[tuple]
) -> None:
    fixed = _frontal_coupling_values(frontal, couplings)
    total = _solve_fixed(benders.master, fixed) + sum(
        _solve_fixed(sub, fixed) for sub in benders.subproblems
    )
    assert total == pytest.approx(frontal.objective_value)


# ---------------------------------------------------------------------------
# Investment: scenario x time block
# ---------------------------------------------------------------------------


def _investment_study() -> Study:
    database = DataBase()
    database.add_data(
        "D", "demand", _series([[300, 250], [320, 200], [280, 310], [260, 330]])
    )
    database.add_data("N", "spillage_cost", ConstantData(1))
    database.add_data("N", "ens_cost", ConstantData(1000))
    database.add_data("G", "p_max", ConstantData(200))
    database.add_data("G", "cost", ConstantData(40))
    database.add_data("CAND", "op_cost", ConstantData(10))
    database.add_data("CAND", "invest_cost", ConstantData(490))

    node = create_component(model=NODE_WITH_SPILL_AND_ENS, id="N")
    demand = create_component(model=DEMAND_MODEL, id="D")
    gen = create_component(model=GENERATOR_MODEL, id="G")
    cand = create_component(model=CANDIDATE, id="CAND")
    system = System("investment")
    for c in (node, demand, gen, cand):
        system.add_component(c)
    for c in (demand, gen, cand):
        system.connect(PortRef(c, "balance_port"), PortRef(node, "balance_port"))
    return Study(system, database)


_INVESTMENT_MODELS = [
    {
        "id": "CANDIDATE",
        "model-decomposition": {
            "variables": [{"id": "p_max", "location": "master-and-subproblems"}],
            "objective-contributions": [{"id": "investment", "location": "master"}],
        },
    }
]


def test_one_subproblem_per_scenario_and_block() -> None:
    study = _investment_study()
    config = _config({"block-length": 2}, _INVESTMENT_MODELS, horizon=4)
    validate_optim_config(config, study.system)

    benders = build_benders_problems(study, config, [0, 1])

    assert [s.name for s in benders.subproblems] == [
        "subproblem-s0-b0",
        "subproblem-s0-b1",
        "subproblem-s1-b0",
        "subproblem-s1-b1",
    ]
    for sub in benders.subproblems:
        assert list(sub.couplings.values()) == ["CAND.p_max"]
    assert list(benders.master.couplings.values()) == ["CAND.p_max"]
    _assert_equivalent(benders, _frontal(study, 4), [("CANDIDATE", "p_max")])


def test_session_writes_one_mps_per_problem_and_the_structure(tmp_path: Path) -> None:
    study = _investment_study()
    config = _config({"block-length": 2}, _INVESTMENT_MODELS, horizon=4)

    SimulationSession(study, config, output_dir=tmp_path).run()

    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "master.mps",
        "structure.txt",
        "subproblem-s0-b0.mps",
        "subproblem-s0-b1.mps",
        "subproblem-s1-b0.mps",
        "subproblem-s1-b1.mps",
    ]
    rows = [
        line.split() for line in (tmp_path / "structure.txt").read_text().splitlines()
    ]
    assert [(problem, name) for problem, name, _ in rows] == [
        ("master", "CAND.p_max"),
        ("subproblem-s0-b0", "CAND.p_max"),
        ("subproblem-s0-b1", "CAND.p_max"),
        ("subproblem-s1-b0", "CAND.p_max"),
        ("subproblem-s1-b1", "CAND.p_max"),
    ]


def test_subproblem_objective_on_a_coupling_variable_is_reported() -> None:
    study = _investment_study()
    models = [
        {
            "id": "CANDIDATE",
            "model-decomposition": {
                "variables": [{"id": "p_max", "location": "master-and-subproblems"}],
                "objective-contributions": [
                    {"id": "investment", "location": "subproblems"}
                ],
            },
        }
    ]
    config = _config({"block-length": 2}, models, horizon=4)

    with pytest.raises(
        ValueError,
        match="reads 'p_max' of 'CAND', which is master-and-subproblems: "
        "place it in master",
    ):
        build_benders_problems(study, config, [0, 1])


def test_subproblem_constraint_missing_a_split_axis_is_reported() -> None:
    study = _investment_study()
    capped = model(
        id="CANDIDATE",
        parameters=list(CANDIDATE.parameters.values()),
        variables=list(CANDIDATE.variables.values()),
        ports=list(CANDIDATE.ports.values()),
        port_fields_definitions=list(CANDIDATE.port_fields_definitions.values()),
        constraints=[
            *CANDIDATE.constraints.values(),
            Constraint(name="cap", expression=var("p_max") <= literal(800)),
        ],
        objective_contributions=CANDIDATE.objective_contributions,
    )
    system = System("capped")
    for c in study.system.all_components:
        system.add_component(c if c.id != "CAND" else c.replicate(model=capped))
    for connection in study.system.connections:
        system.connect(
            *(
                PortRef(system.get_component(p.component.id), p.port_id)
                for p in (connection.port1, connection.port2)
            )
        )
    config = _config({"block-length": 2}, _INVESTMENT_MODELS, horizon=4)

    with pytest.raises(ValueError) as error:
        build_benders_problems(Study(system, study.database), config, [0, 1])
    message = str(error.value)
    for axis in ("scenario", "time"):
        assert (
            f"Constraint 'cap' of model 'CANDIDATE' does not depend on {axis}: "
            "place it in master" in message
        )


# ---------------------------------------------------------------------------
# Storage: time shift, cyclic in each block
# ---------------------------------------------------------------------------

STORAGE_CANDIDATE = model(
    id="STORAGE",
    parameters=[float_parameter("invest_cost", CONSTANT)],
    variables=[
        float_variable("level", lower_bound=literal(0)),
        float_variable("injection", lower_bound=literal(0)),
        float_variable("withdrawal", lower_bound=literal(0)),
        float_variable("capacity", lower_bound=literal(0), structure=CONSTANT),
    ],
    ports=[ModelPort(port_type=BALANCE_PORT_TYPE, port_name="balance_port")],
    port_fields_definitions=[
        PortFieldDefinition(
            port_field=PortFieldId("balance_port", "flow"),
            definition=var("withdrawal") - var("injection"),
        )
    ],
    constraints=[
        Constraint(
            name="dynamics",
            expression=var("level")
            == var("level").shift(-1) + var("injection") - var("withdrawal"),
        ),
        Constraint(name="max_level", expression=var("level") <= var("capacity")),
    ],
    objective_contributions={"invest": param("invest_cost") * var("capacity")},
)


def _storage_study() -> Study:
    database = DataBase()
    database.add_data(
        "D", "demand", _series([[300, 100], [100, 300], [300, 100], [100, 300]])
    )
    database.add_data("N", "spillage_cost", ConstantData(1))
    database.add_data("N", "ens_cost", ConstantData(1000))
    database.add_data("G", "p_max", ConstantData(200))
    database.add_data("G", "cost", ConstantData(40))
    database.add_data("S", "invest_cost", ConstantData(5))

    node = create_component(model=NODE_WITH_SPILL_AND_ENS, id="N")
    demand = create_component(model=DEMAND_MODEL, id="D")
    gen = create_component(model=GENERATOR_MODEL, id="G")
    storage = create_component(model=STORAGE_CANDIDATE, id="S")
    system = System("storage")
    for c in (node, demand, gen, storage):
        system.add_component(c)
    for c in (demand, gen, storage):
        system.connect(PortRef(c, "balance_port"), PortRef(node, "balance_port"))
    return Study(system, database)


def test_time_split_keeps_time_shifts_cyclic_in_each_block() -> None:
    """With the capacity fixed, the subproblems add up to the blocks solved
    one by one: ``level[t-1]`` wraps around within each block."""
    study = _storage_study()
    models = [
        {
            "id": "STORAGE",
            "model-decomposition": {
                "variables": [{"id": "capacity", "location": "master-and-subproblems"}],
                "objective-contributions": [{"id": "invest", "location": "master"}],
            },
        }
    ]
    config = _config({"block-length": 2}, models, horizon=4)
    validate_optim_config(config, study.system)
    capacity, invest = 80.0, 5 * 80.0

    benders = build_benders_problems(study, config, [0, 1])
    fixed = {"S.capacity": capacity}
    total = _solve_fixed(benders.master, fixed) + sum(
        _solve_fixed(sub, fixed) for sub in benders.subproblems
    )

    reference = invest
    for block in (TimeBlock(0, [0, 1]), TimeBlock(1, [2, 3])):
        problem = build_problem(study, block, [0, 1], config)
        variable = problem.get_component_variable("STORAGE", "capacity", "S")
        assert variable is not None
        variable.lower = capacity
        variable.upper = capacity
        problem.solve(solver_name="highs")
        assert problem.termination_condition == "optimal"
        reference += problem.objective_value - invest
    assert total == pytest.approx(reference)


# ---------------------------------------------------------------------------
# Regions: split-by property
# ---------------------------------------------------------------------------


def _regions_study() -> Study:
    database = DataBase()
    for region, demand in (
        ("fr", [[300, 250], [100, 120]]),
        ("de", [[50, 80], [400, 350]]),
    ):
        database.add_data(f"D_{region}", "demand", _series(demand))
        database.add_data(f"N_{region}", "spillage_cost", ConstantData(1))
        database.add_data(f"N_{region}", "ens_cost", ConstantData(1000))
        database.add_data(f"G_{region}", "p_max", ConstantData(250))
    database.add_data("G_fr", "cost", ConstantData(20))
    database.add_data("G_de", "cost", ConstantData(60))
    database.add_data("L", "f_max", ConstantData(150))

    system = System("regions")
    nodes = {}
    for region in ("fr", "de"):
        props = {"region": region}
        nodes[region] = create_component(
            model=NODE_WITH_SPILL_AND_ENS, id=f"N_{region}", properties=props
        )
        demand = create_component(
            model=DEMAND_MODEL, id=f"D_{region}", properties=props
        )
        gen = create_component(
            model=GENERATOR_MODEL, id=f"G_{region}", properties=props
        )
        for c in (nodes[region], demand, gen):
            system.add_component(c)
        for c in (demand, gen):
            system.connect(
                PortRef(c, "balance_port"), PortRef(nodes[region], "balance_port")
            )
    link = create_component(model=LINK_MODEL, id="L", properties={"region": "fr"})
    system.add_component(link)
    system.connect(
        PortRef(link, "balance_port_from"), PortRef(nodes["fr"], "balance_port")
    )
    system.connect(
        PortRef(link, "balance_port_to"), PortRef(nodes["de"], "balance_port")
    )
    return Study(system, database)


def test_split_by_region_couples_through_the_link_flow() -> None:
    study = _regions_study()
    models = [
        {
            "id": "LINK",
            "model-decomposition": {
                "variables": [{"id": "flow", "location": "master-and-subproblems"}]
            },
        }
    ]
    config = _config({"split-by": [{"property": "region"}]}, models, horizon=2)
    validate_optim_config(config, study.system)

    benders = build_benders_problems(study, config, [0, 1])

    assert [s.name for s in benders.subproblems] == [
        "subproblem-s0-b0-regionde",
        "subproblem-s0-b0-regionfr",
        "subproblem-s1-b0-regionde",
        "subproblem-s1-b0-regionfr",
    ]
    assert sorted(benders.subproblems[0].couplings.values()) == [
        "L.flow[t=0,s=0]",
        "L.flow[t=1,s=0]",
    ]
    assert len(benders.master.couplings) == 4
    _assert_equivalent(benders, _frontal(study, 2), [("LINK", "flow")])


def test_read_of_another_region_subproblem_variable_is_reported() -> None:
    study = _regions_study()
    config = _config({"split-by": [{"property": "region"}]}, [], horizon=2)

    with pytest.raises(ValueError) as error:
        build_benders_problems(study, config, [0, 1])
    message = str(error.value)
    assert (
        "Constraint 'Balance' of 'N_de' reads 'flow' of 'L' outside its "
        "subproblem: place 'flow' in master-and-subproblems" in message
    )
    assert "requires at least one element in master" in message


def test_written_files_reproduce_the_frontal_optimum(tmp_path: Path) -> None:
    """Same equivalence check, from the MPS files and structure.txt only."""
    study = _regions_study()
    models = [
        {
            "id": "LINK",
            "model-decomposition": {
                "variables": [{"id": "flow", "location": "master-and-subproblems"}]
            },
        }
    ]
    config = _config({"split-by": [{"property": "region"}]}, models, horizon=2)
    write_benders_files(build_benders_problems(study, config, [0, 1]), tmp_path)

    columns: Dict[str, Dict[str, int]] = {}
    for line in (tmp_path / "structure.txt").read_text().splitlines():
        problem, name, column = line.split()
        columns.setdefault(problem, {})[name] = int(column)
    assert sorted(p.stem for p in tmp_path.glob("*.mps")) == sorted(columns)

    frontal = _frontal(study, 2)
    fixed = _frontal_coupling_values(frontal, [("LINK", "flow")])
    total = 0.0
    for problem, coupled in columns.items():
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.readModel(str(tmp_path / f"{problem}.mps"))
        for name, column in coupled.items():
            h.changeColBounds(column, fixed[name], fixed[name])
        h.run()
        total += h.getInfo().objective_function_value
    assert total == pytest.approx(frontal.objective_value)


# ---------------------------------------------------------------------------
# Years: split-by global set
# ---------------------------------------------------------------------------


def _yearly_study() -> Study:
    database = DataBase()
    database.add_data("Y", "demand", ConstantData(100))
    database.add_data("Y", "invest_cost", ConstantData(1500))
    system = System("years", global_sets={"year": ("2030", "2040")})
    system.add_component(create_component(model=YEARLY_CANDIDATE, id="Y"))
    return Study(system, database)


def test_split_by_set_one_subproblem_per_element() -> None:
    study = _yearly_study()
    models = [
        {
            "id": "YEARLY",
            "model-decomposition": {
                "variables": [{"id": "capacity", "location": "master-and-subproblems"}],
                "objective-contributions": [{"id": "invest", "location": "master"}],
            },
        }
    ]
    config = _config({"split-by": [{"set": "year"}]}, models, horizon=2)
    validate_optim_config(config, study.system)

    benders = build_benders_problems(study, config, [0, 1])

    assert [s.name for s in benders.subproblems] == [
        "subproblem-s0-b0-year2030",
        "subproblem-s0-b0-year2040",
        "subproblem-s1-b0-year2030",
        "subproblem-s1-b0-year2040",
    ]
    assert list(benders.subproblems[0].couplings.values()) == ["Y.capacity[year=2030]"]
    _assert_equivalent(benders, _frontal(study, 2), [("YEARLY", "capacity")])

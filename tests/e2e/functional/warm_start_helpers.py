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

"""Shared helpers for ``test_warm_start.py`` and ``perf_warm_start.py``.

Two ways to start a solve from the previous one, both through linopy:

- basis file: ``solve(basis_fn=p)`` writes the final basis, ``solve(warmstart_fn=p)``
  starts from it. Every solver below supports it.
- persistent solver: ``Solver.from_name(..., track_updates=True)`` keeps the solver
  model alive; ``solve(model=m)`` applies the changes of ``m`` in place. Only the
  solvers GemsPy passes through linopy's direct API support it.
"""

from typing import Any, List, Tuple

import linopy
import pytest
from linopy.solvers import Solver

from gems_craft.optim_config.parsing import OptimConfig, SolverOptionsConfig
from gems_runner.simulation import TimeBlock, build_problem
from gems_runner.simulation.optimization import OptimizationProblem
from tests.e2e.functional.thermal_heuristic_helpers import (
    build_thermal_study,
    optim_config_all_models,
    optim_config_for,
)

SOLVERS = ["highs", "gurobi", "xpress", "cbc", "glpk"]
# linopy persistent update + GemsPy's direct API (OptimizationProblem._DIRECT_API_SOLVERS).
# They are also the solvers whose simplex iteration count can be read.
PERSISTENT_SOLVERS = ["highs", "gurobi", "xpress"]

WEEK = list(range(168))
FIRST_HALF_WEEK = list(range(84))
SECOND_HALF_WEEK = list(range(84, 168))
DAY = list(range(24))


def solver_params(solvers: List[str]) -> List[Any]:
    """*solvers* as pytest params, each skipped when linopy cannot find it."""
    return [
        pytest.param(
            s,
            marks=pytest.mark.skipif(
                s not in linopy.available_solvers, reason=f"{s} not installed"
            ),
        )
        for s in solvers
    ]


def thermal_problem(
    case_id: str, mode: str, timesteps: List[int], solver: str
) -> Tuple[OptimizationProblem, OptimConfig]:
    """Build one block of a thermal-heuristic case, with *solver* in its optim-config
    (the ``accurate`` heuristic solves its own problems with it)."""
    config = (
        optim_config_all_models()
        if case_id == "four_clusters_mixed_strategies"
        else optim_config_for(mode)
    )
    config = config.model_copy(
        update={"solver_options": SolverOptionsConfig(name=solver)}
    )
    problem = build_problem(
        build_thermal_study(case_id, mode),
        TimeBlock(0, timesteps),
        [0],
        optim_config=config,
    )
    return problem, config


def quiet_options(solver: str) -> dict:
    return OptimizationProblem.log_output_options(solver, False)


def solve(problem: OptimizationProblem, solver: str, **kwargs: Any) -> None:
    problem.solve(solver_name=solver, **quiet_options(solver), **kwargs)


def persistent_solver(problem: OptimizationProblem, solver: str) -> Solver:
    """A persistent solver built on *problem*, after its first solve."""
    model = problem.linopy_model
    persistent = Solver.from_name(
        solver,
        model,
        io_api="direct",
        options=quiet_options(solver),
        track_updates=True,
    )
    persistent.solve(model=model, assign=True)
    return persistent


def simplex_iterations(solver: str, solver_model: Any) -> int:
    """Simplex iterations of the last solve, read from the solver itself: linopy's
    ``SolverReport.simplex_iterations`` is never filled."""
    if solver == "highs":
        return int(solver_model.getInfo().simplex_iteration_count)
    if solver == "gurobi":
        return int(solver_model.IterCount)
    if solver == "xpress":
        return int(solver_model.attributes.simplexiter)
    raise ValueError(f"No simplex iteration count for {solver}")

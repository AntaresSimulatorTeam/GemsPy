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

"""What warm starts do on GemsPy problems, per solver.

Pins the solver behaviour the warm-start options will rely on, without any change
to GemsPy itself:

- heuristic case: the 2nd solve of a block, after ``apply_thermal_heuristics``
  tightens bounds, started from the 1st (basis file or persistent solver);
- inter-block case: a block started from the basis of the previous block;
- what goes wrong: a basis from a block of another length, an unreadable file,
  a MIP.

``perf_warm_start.py`` prints the iteration counts behind these tests.
"""

from pathlib import Path
from typing import Tuple

import pytest

from gems_runner.simulation.heuristic_runner import apply_thermal_heuristics
from tests.e2e.functional.warm_start_helpers import (
    DAY,
    FIRST_HALF_WEEK,
    PERSISTENT_SOLVERS,
    SECOND_HALF_WEEK,
    SOLVERS,
    WEEK,
    persistent_solver,
    simplex_iterations,
    solve,
    solver_params,
    thermal_problem,
)

REL = 1e-9


def _cold_heuristic_solve(case_id: str, mode: str, solver: str) -> Tuple[float, int]:
    """Objective and iterations (0 when not countable) of a cold 2nd solve."""
    timesteps = DAY if case_id == "four_clusters_mixed_strategies" else WEEK
    problem, config = thermal_problem(case_id, mode, timesteps, solver)
    solve(problem, solver)
    apply_thermal_heuristics(problem, config, [0])
    solve(problem, solver)
    assert problem.status == "ok"
    iterations = (
        simplex_iterations(solver, problem.linopy_model.solver_model)
        if solver in PERSISTENT_SOLVERS
        else 0
    )
    return problem.objective_value, iterations


# ---------------------------------------------------------------------------
# Heuristic case
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("solver", solver_params(SOLVERS))
@pytest.mark.parametrize("mode", ["accurate", "fast"])
def test_heuristic_basis_file_keeps_objective(
    solver: str, mode: str, tmp_path: Path
) -> None:
    cold_objective, cold_iterations = _cold_heuristic_solve("one_cluster", mode, solver)
    basis = tmp_path / "basis.bas"

    problem, config = thermal_problem("one_cluster", mode, WEEK, solver)
    solve(problem, solver, basis_fn=str(basis))
    apply_thermal_heuristics(problem, config, [0])
    solve(problem, solver, warmstart_fn=str(basis))

    assert problem.status == "ok"
    assert problem.objective_value == pytest.approx(cold_objective, rel=REL)
    # fast fixes the bounds so tightly that presolve solves the cold 2nd problem
    # with no iteration at all; a warm start skips presolve and takes a few.
    if mode == "accurate" and solver in PERSISTENT_SOLVERS:
        warm_iterations = simplex_iterations(solver, problem.linopy_model.solver_model)
        assert warm_iterations < cold_iterations


@pytest.mark.parametrize("solver", solver_params(PERSISTENT_SOLVERS))
@pytest.mark.parametrize(
    "case_id, mode",
    [
        ("one_cluster", "accurate"),
        ("one_cluster", "fast"),
        ("four_clusters_mixed_strategies", "milp"),
    ],
)
def test_heuristic_persistent_solver_applies_bounds_in_place(
    solver: str, case_id: str, mode: str
) -> None:
    cold_objective, cold_iterations = _cold_heuristic_solve(case_id, mode, solver)
    timesteps = DAY if case_id == "four_clusters_mixed_strategies" else WEEK

    problem, config = thermal_problem(case_id, mode, timesteps, solver)
    persistent = persistent_solver(problem, solver)
    apply_thermal_heuristics(problem, config, [0])
    # Raises if the bounds written by the heuristic needed a rebuild.
    persistent.solve(model=problem.linopy_model, assign=True, disallow_rebuild=True)

    assert problem.status == "ok"
    assert problem.objective_value == pytest.approx(cold_objective, rel=REL)
    if mode == "accurate":
        assert simplex_iterations(solver, persistent.solver_model) < cold_iterations


# ---------------------------------------------------------------------------
# Inter-block case
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("solver", solver_params(SOLVERS))
def test_interblock_basis_file_keeps_objective(solver: str, tmp_path: Path) -> None:
    cold, _ = thermal_problem("one_cluster", "lp", SECOND_HALF_WEEK, solver)
    solve(cold, solver)
    basis = tmp_path / "basis.bas"

    first, _ = thermal_problem("one_cluster", "lp", FIRST_HALF_WEEK, solver)
    solve(first, solver, basis_fn=str(basis))
    second, _ = thermal_problem("one_cluster", "lp", SECOND_HALF_WEEK, solver)
    solve(second, solver, warmstart_fn=str(basis))

    assert second.status == "ok"
    assert second.objective_value == pytest.approx(cold.objective_value, rel=REL)
    if solver in PERSISTENT_SOLVERS:
        assert simplex_iterations(
            solver, second.linopy_model.solver_model
        ) < simplex_iterations(solver, cold.linopy_model.solver_model)


# ---------------------------------------------------------------------------
# What goes wrong
# ---------------------------------------------------------------------------

# "solved": same objective as a cold solve (basis used, partly used or ignored,
# with no warning); "error": the solve raises; "failed": the solve ends without
# a solution.
_LONGER_BLOCK_OUTCOME = {
    "highs": "solved",
    "gurobi": "error",
    "xpress": "solved",
    "cbc": "solved",
    "glpk": "failed",
}
_UNREADABLE_FILE_OUTCOME = {
    "highs": "solved",
    "gurobi": "solved",
    "xpress": "error",
    "cbc": "solved",
    "glpk": "failed",
}


def _warm_start_outcome(solver: str, basis: Path) -> str:
    cold, _ = thermal_problem("one_cluster", "lp", SECOND_HALF_WEEK, solver)
    solve(cold, solver)
    problem, _ = thermal_problem("one_cluster", "lp", SECOND_HALF_WEEK, solver)
    try:
        solve(problem, solver, warmstart_fn=str(basis))
    except Exception:
        return "error"
    if problem.status != "ok":
        return "failed"
    assert problem.objective_value == pytest.approx(cold.objective_value, rel=REL)
    return "solved"


@pytest.mark.parametrize("solver", solver_params(SOLVERS))
def test_basis_from_a_longer_block(solver: str, tmp_path: Path) -> None:
    basis = tmp_path / "basis.bas"
    week, _ = thermal_problem("one_cluster", "lp", WEEK, solver)
    solve(week, solver, basis_fn=str(basis))

    assert _warm_start_outcome(solver, basis) == _LONGER_BLOCK_OUTCOME[solver]


@pytest.mark.parametrize("solver", solver_params(SOLVERS))
def test_unreadable_basis_file(solver: str, tmp_path: Path) -> None:
    basis = tmp_path / "basis.bas"
    basis.write_text("not a basis file\n")

    assert _warm_start_outcome(solver, basis) == _UNREADABLE_FILE_OUTCOME[solver]


@pytest.mark.parametrize("solver", solver_params(SOLVERS))
def test_basis_file_after_a_mip_solve(solver: str, tmp_path: Path) -> None:
    cold, _ = thermal_problem("one_cluster", "milp", SECOND_HALF_WEEK, solver)
    solve(cold, solver)
    basis = tmp_path / "basis.bas"

    first, _ = thermal_problem("one_cluster", "milp", FIRST_HALF_WEEK, solver)
    solve(first, solver, basis_fn=str(basis))

    # Gurobi writes no basis after a MIP solve.
    assert basis.exists() == (solver != "gurobi")
    if basis.exists():
        second, _ = thermal_problem("one_cluster", "milp", SECOND_HALF_WEEK, solver)
        solve(second, solver, warmstart_fn=str(basis))
        assert second.status == "ok"
        assert second.objective_value == pytest.approx(cold.objective_value, rel=REL)

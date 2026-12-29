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

"""Simplex iterations with and without warm start, per solver, as Markdown tables.

Run by hand from the repository root (pytest does not collect it):

    python tests/e2e/functional/perf_warm_start.py

HiGHS, Gurobi and Xpress counts come from the solvers; CBC and GLPK counts are read
from their logs. CBC's MIP log leaves out the root relaxation, so its MIP counts
are not comparable. Gurobi and Xpress cells are "n/a" when the problem is too large
for a size-limited license.
"""

import re
import tempfile
from pathlib import Path
from typing import Callable, List, Optional

import linopy

from gems_runner.simulation.heuristic_runner import apply_thermal_heuristics
from gems_runner.simulation.optimization import OptimizationProblem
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
    thermal_problem,
)

HEURISTIC_CASES = [
    ("one_cluster", "accurate", WEEK),
    ("one_cluster", "fast", WEEK),
    ("two_clusters_low_load", "accurate", WEEK),
    ("four_clusters_mixed_strategies", "milp", DAY),
]
INTERBLOCK_MODES = ["lp", "milp"]


def _logged_solve(
    problem: OptimizationProblem, solver: str, log: Path, **kwargs: object
) -> str:
    """Solve and return the iteration count of that solve."""
    log.unlink(missing_ok=True)
    if solver in PERSISTENT_SOLVERS:
        solve(problem, solver, **kwargs)
        return str(simplex_iterations(solver, problem.linopy_model.solver_model))
    solve(problem, solver, log_fn=str(log), **kwargs)
    text = log.read_text() if log.exists() else ""
    if solver == "cbc":
        found = re.findall(r"(\d+) iterations", text)
    else:  # glpk prints one line per simplex report, none if presolve solves it
        found = re.findall(r"^[ *]\s*(\d+): obj", text, re.M) or ["0"]
    return found[-1] if found else "?"


def _cell(fn: Callable[[], str]) -> str:
    try:
        return fn()
    except Exception as error:
        if "size-limited" in str(error) or "too many" in str(error):
            return "n/a"
        return f"error ({type(error).__name__})"


def _heuristic_row(solver: str, case_id: str, mode: str, steps: List[int]) -> str:
    tmp = Path(tempfile.mkdtemp())
    log = tmp / "solve.log"
    basis = tmp / "basis.bas"
    first: List[str] = []

    def cold() -> str:
        problem, config = thermal_problem(case_id, mode, steps, solver)
        first.append(_logged_solve(problem, solver, log))
        apply_thermal_heuristics(problem, config, [0])
        return _logged_solve(problem, solver, log)

    def basis_file() -> str:
        problem, config = thermal_problem(case_id, mode, steps, solver)
        _logged_solve(problem, solver, log, basis_fn=str(basis))
        if not basis.exists():
            return "no basis written"
        apply_thermal_heuristics(problem, config, [0])
        return _logged_solve(problem, solver, log, warmstart_fn=str(basis))

    def persistent() -> str:
        if solver not in PERSISTENT_SOLVERS:
            return "–"
        problem, config = thermal_problem(case_id, mode, steps, solver)
        warm = persistent_solver(problem, solver)
        apply_thermal_heuristics(problem, config, [0])
        warm.solve(model=problem.linopy_model, assign=True)
        return str(simplex_iterations(solver, warm.solver_model))

    cold_cell = _cell(cold)
    first_cell = first[0] if first else cold_cell
    return (
        f"| {solver} | {case_id} {mode} | {first_cell} | {cold_cell} "
        f"| {_cell(basis_file)} | {_cell(persistent)} |"
    )


def _interblock_row(solver: str, mode: str) -> str:
    tmp = Path(tempfile.mkdtemp())
    log = tmp / "solve.log"
    basis = tmp / "basis.bas"

    def cold() -> str:
        problem, _ = thermal_problem("one_cluster", mode, SECOND_HALF_WEEK, solver)
        return _logged_solve(problem, solver, log)

    def warm() -> str:
        first, _ = thermal_problem("one_cluster", mode, FIRST_HALF_WEEK, solver)
        _logged_solve(first, solver, log, basis_fn=str(basis))
        if not basis.exists():
            return "no basis written"
        second, _ = thermal_problem("one_cluster", mode, SECOND_HALF_WEEK, solver)
        return _logged_solve(second, solver, log, warmstart_fn=str(basis))

    return f"| {solver} | one_cluster {mode} | {_cell(cold)} | {_cell(warm)} |"


def main(solvers: Optional[List[str]] = None) -> None:
    solvers = solvers or [s for s in SOLVERS if s in linopy.available_solvers]
    print("Heuristic case: 2nd solve of a block, after apply_thermal_heuristics\n")
    print("| Solver | Case | 1st solve | 2nd cold | 2nd basis file | 2nd persistent |")
    print("|---|---|---|---|---|---|")
    for solver in solvers:
        for case_id, mode, steps in HEURISTIC_CASES:
            print(_heuristic_row(solver, case_id, mode, steps))
    print("\nInter-block case: hours 84-167 started from the basis of hours 0-83\n")
    print("| Solver | Case | Cold | Basis file |")
    print("|---|---|---|---|")
    for solver in solvers:
        for mode in INTERBLOCK_MODES:
            print(_interblock_row(solver, mode))


if __name__ == "__main__":
    main()

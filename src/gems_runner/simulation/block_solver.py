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

"""Solve of a block: once, or twice around the heuristics.

With ``solver-options.warm-start-heuristic`` (see
docs/user-guide/optim-config.md), the 2nd solve starts from the 1st:

- HiGHS, Gurobi, Xpress: the solver is kept between the two solves, and linopy
  passes it only the bounds the heuristics changed.
- CBC, GLPK: the basis of the 1st solve is passed to the 2nd through a
  temporary file.
- Other solvers: two solves from scratch. They are not warm-started, even those
  linopy can pass a basis to, as long as they are not tested.

A warm start that fails is replaced by a solve from scratch, with a warning.
"""

import os
import tempfile
import warnings
from pathlib import Path
from types import TracebackType
from typing import Any, Callable, Dict, Optional, Type

from linopy.solvers import Solver

from gems_runner.simulation.optimization import OptimizationProblem

# linopy keeps these solvers between two solves: GemsPy passes them the problem
# in memory, and linopy can update it there.
_PERSISTENT_SOLVERS = frozenset(OptimizationProblem._DIRECT_API_SOLVERS)
# linopy passes these solvers a basis file to start from (warmstart_fn). Only
# the solvers tested in CI.
_BASIS_FILE_SOLVERS = frozenset({"cbc", "glpk"})


def supports_heuristic_warm_start(solver_name: str) -> bool:
    return solver_name in _PERSISTENT_SOLVERS or solver_name in _BASIS_FILE_SOLVERS


def _temporary_root() -> Optional[str]:
    """In memory when possible: the basis file is written and read once."""
    shm = "/dev/shm"
    return shm if os.path.isdir(shm) and os.access(shm, os.W_OK) else None


class BlockSolver:
    """Solves a block: once, or twice with the heuristics in between. With
    *warm_start*, the 2nd solve starts from the 1st.

    Use as a context manager around the solves: the basis file, if any, is
    removed on exit, also when the block fails.
    """

    def __init__(
        self,
        problem: OptimizationProblem,
        solver_name: str,
        solver_options: Dict[str, Any],
        warm_start: bool = True,
    ) -> None:
        self._problem = problem
        self._solver_name = solver_name
        self._options = solver_options
        self._warm_start = warm_start
        self._persistent: Optional[Solver] = None
        self._folder: Optional[tempfile.TemporaryDirectory[str]] = None

    def __enter__(self) -> "BlockSolver":
        if (
            self._warm_start
            and self._solver_name not in _PERSISTENT_SOLVERS
            and self._solver_name in _BASIS_FILE_SOLVERS
        ):
            self._folder = tempfile.TemporaryDirectory(
                prefix="gemspy-warm-start-", dir=_temporary_root()
            )
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc: Optional[BaseException],
        traceback: Optional[TracebackType],
    ) -> None:
        if self._folder is not None:
            self._folder.cleanup()
            self._folder = None

    @property
    def _basis(self) -> Optional[Path]:
        return None if self._folder is None else Path(self._folder.name) / "basis.bas"

    def first_solve(self) -> None:
        if self._warm_start and self._solver_name in _PERSISTENT_SOLVERS:
            try:
                self._persistent = self._solve_with_a_persistent_solver()
                return
            except Exception as error:
                self._persistent = None
                _warn(f"could not keep the {self._solver_name} solver ({error!r})")
        basis = self._basis
        if basis is not None:
            self._solve(basis_fn=str(basis))
        else:
            self._solve()

    def second_solve(self) -> None:
        warm_solve = self._warm_solve()
        if warm_solve is None:
            # No warm start: not asked for, or nothing to start from (e.g. no
            # basis written after a MIP solve).
            self._solve()
            return
        try:
            warm_solve()
        except Exception as error:
            _warn(f"failed ({type(error).__name__})")
        else:
            if self._problem.status == "ok":
                return
            _warn("ended without a solution")
        self._solve()

    def _warm_solve(self) -> Optional[Callable[[], None]]:
        """The warm-started 2nd solve, or None if the 1st left nothing to start from."""
        persistent, basis = self._persistent, self._basis
        if persistent is not None:

            def solve_in_place() -> None:
                # A rebuild would be a solve from scratch: it raises instead,
                # so that it is reported.
                persistent.solve(
                    model=self._problem.linopy_model,
                    assign=True,
                    disallow_rebuild=True,
                )

            return solve_in_place
        if basis is not None and basis.exists():

            def solve_from_basis() -> None:
                self._solve(warmstart_fn=str(basis))

            return solve_from_basis
        return None

    def _solve_with_a_persistent_solver(self) -> Solver:
        model = self._problem.linopy_model
        # As linopy's Model.solve does before building the solver.
        model.constraints.sanitize_zeros()
        model.constraints.sanitize_infinities()
        solver = Solver.from_name(
            self._solver_name,
            model,
            io_api="direct",
            options=self._options,
            track_updates=True,
        )
        solver.solve(model=model, assign=True)
        return solver

    def _solve(self, **kwargs: Any) -> None:
        self._problem.solve(self._solver_name, **self._options, **kwargs)


def _warn(reason: str) -> None:
    warnings.warn(
        f"Warm start after the heuristics {reason}: the solve is made again "
        "without warm start.",
        stacklevel=3,
    )

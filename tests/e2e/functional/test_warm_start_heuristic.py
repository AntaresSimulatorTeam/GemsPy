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

"""``solver-options.warm-start-heuristic``: the 2nd solve of a block, after the
heuristics, starts from the 1st. The results must not change."""

import warnings
from pathlib import Path
from typing import Any, List

import pytest

from gems_craft.optim_config.parsing import (
    OptimConfig,
    ResolutionConfig,
    ResolutionMode,
    SolverOptionsConfig,
)
from gems_runner.session import session as session_module
from gems_runner.session.session import SimulationSession
from gems_runner.simulation import warm_start as warm_start_module
from gems_runner.simulation.heuristic_runner import apply_thermal_heuristics
from gems_runner.simulation.optimization import OptimizationProblem
from gems_runner.simulation.warm_start import HeuristicWarmStart
from tests.e2e.functional.thermal_heuristic_helpers import (
    build_thermal_study,
    optim_config_all_models,
    optim_config_for,
)
from tests.e2e.functional.warm_start_helpers import (
    PERSISTENT_SOLVERS,
    SOLVERS,
    WEEK,
    quiet_options,
    simplex_iterations,
    solve,
    solver_params,
    thermal_problem,
)

_RESOLUTIONS = {
    "frontal": ResolutionConfig(mode=ResolutionMode.FRONTAL),
    "sequential": ResolutionConfig(
        mode=ResolutionMode.SEQUENTIAL_SUBPROBLEMS, block_length=84, block_overlap=12
    ),
    "parallel": ResolutionConfig(
        mode=ResolutionMode.PARALLEL_SUBPROBLEMS, block_length=84
    ),
}


def _config(
    base: OptimConfig, solver: str, warm_start: bool, resolution: str = "frontal"
) -> OptimConfig:
    return base.model_copy(
        update={
            "solver_options": SolverOptionsConfig(
                name=solver, warm_start_heuristic=warm_start
            ),
            "resolution": _RESOLUTIONS[resolution],
        }
    )


def _objectives(
    case_id: str, mode: str, solver: str, warm_start: bool, resolution: str
) -> List[float]:
    base = (
        optim_config_all_models()
        if case_id == "four_clusters_mixed_strategies"
        else optim_config_for(mode)
    )
    session = SimulationSession(
        build_thermal_study(case_id, mode),
        _config(base, solver, warm_start, resolution),
    )
    return session.run().objective_values()["value"].tolist()


def _warm_start_warnings(caught: List[warnings.WarningMessage]) -> List[str]:
    return [str(w.message) for w in caught if "Warm start" in str(w.message)]


def _record_warm_solves(monkeypatch: pytest.MonkeyPatch) -> List[bool]:
    """For each 2nd solve, whether it was warm-started."""
    warm_solves: List[bool] = []
    warm_solve = HeuristicWarmStart._warm_solve

    def recorded(self: HeuristicWarmStart) -> Any:
        solve_function = warm_solve(self)
        warm_solves.append(solve_function is not None)
        return solve_function

    monkeypatch.setattr(HeuristicWarmStart, "_warm_solve", recorded)
    return warm_solves


@pytest.mark.parametrize("solver", solver_params(SOLVERS))
@pytest.mark.parametrize("resolution", list(_RESOLUTIONS))
@pytest.mark.parametrize("mode", ["accurate", "fast"])
def test_warm_start_keeps_the_objective(
    solver: str, resolution: str, mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    cold = _objectives("one_cluster", mode, solver, False, resolution)
    warm_solves = _record_warm_solves(monkeypatch)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warm = _objectives("one_cluster", mode, solver, True, resolution)

    assert warm == pytest.approx(cold, rel=1e-9)
    # Every block was warm-started, and no warm start was replaced by a solve
    # from scratch.
    assert warm_solves and all(warm_solves)
    assert _warm_start_warnings(caught) == []


@pytest.mark.parametrize("solver", solver_params(SOLVERS))
def test_warm_start_with_mixed_integer_strategies(solver: str) -> None:
    case_id = "four_clusters_mixed_strategies"
    cold = _objectives(case_id, "milp", solver, False, "frontal")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warm = _objectives(case_id, "milp", solver, True, "frontal")

    assert warm == pytest.approx(cold, rel=1e-9)
    assert _warm_start_warnings(caught) == []


def _cold_second_solve_iterations(solver: str) -> int:
    problem, config = thermal_problem("one_cluster", "accurate", WEEK, solver)
    solve(problem, solver)
    apply_thermal_heuristics(problem, config, [0])
    solve(problem, solver)
    return simplex_iterations(solver, problem.linopy_model.solver_model)


@pytest.mark.parametrize("solver", solver_params(PERSISTENT_SOLVERS))
def test_warm_start_takes_fewer_simplex_iterations(solver: str) -> None:
    problem, config = thermal_problem("one_cluster", "accurate", WEEK, solver)
    with HeuristicWarmStart(problem, solver, quiet_options(solver)) as warm:
        warm.first_solve()
        apply_thermal_heuristics(problem, config, [0])
        warm.second_solve()

    warm_iterations = simplex_iterations(solver, problem.linopy_model.solver_model)
    assert warm_iterations < _cold_second_solve_iterations(solver)


# ---------------------------------------------------------------------------
# Basis file
# ---------------------------------------------------------------------------

_BASIS_FILE_SOLVERS = [s for s in SOLVERS if s not in PERSISTENT_SOLVERS]


@pytest.mark.parametrize("solver", solver_params(_BASIS_FILE_SOLVERS))
def test_no_basis_file_is_left(
    solver: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(warm_start_module, "_temporary_root", lambda: str(tmp_path))

    _objectives("one_cluster", "accurate", solver, True, "sequential")

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("solver", solver_params(_BASIS_FILE_SOLVERS))
def test_no_basis_file_is_left_when_the_block_fails(
    solver: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(warm_start_module, "_temporary_root", lambda: str(tmp_path))
    problem, _ = thermal_problem("one_cluster", "accurate", WEEK, solver)

    with pytest.raises(RuntimeError, match="heuristic failed"):
        with HeuristicWarmStart(problem, solver, {}) as warm:
            warm.first_solve()
            assert len(list(tmp_path.iterdir())) == 1
            raise RuntimeError("heuristic failed")

    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------------
# A warm start that fails is replaced by a solve from scratch
# ---------------------------------------------------------------------------


def _solve_both_with_warm_start_patched(solver: str, patch: Any) -> float:
    """Objective of the two solves, *patch(warm)* being called between them."""
    problem, config = thermal_problem("one_cluster", "accurate", WEEK, solver)
    with HeuristicWarmStart(problem, solver, quiet_options(solver)) as warm:
        warm.first_solve()
        apply_thermal_heuristics(problem, config, [0])
        patch(warm)
        warm.second_solve()
    assert problem.status == "ok"
    return problem.objective_value


def _cold_objective(solver: str) -> float:
    problem, config = thermal_problem("one_cluster", "accurate", WEEK, solver)
    solve(problem, solver)
    apply_thermal_heuristics(problem, config, [0])
    solve(problem, solver)
    return problem.objective_value


@pytest.mark.parametrize("solver", solver_params(PERSISTENT_SOLVERS))
def test_a_failed_persistent_solve_is_made_again_from_scratch(solver: str) -> None:
    def break_the_solver(warm: HeuristicWarmStart) -> None:
        def fail(**kwargs: Any) -> None:
            raise RuntimeError("solver lost")

        warm._persistent.solve = fail  # type: ignore[union-attr, method-assign]

    with pytest.warns(UserWarning, match="Warm start after the heuristics failed"):
        objective = _solve_both_with_warm_start_patched(solver, break_the_solver)

    assert objective == pytest.approx(_cold_objective(solver), rel=1e-9)


@pytest.mark.parametrize("solver", solver_params(_BASIS_FILE_SOLVERS))
def test_a_failed_basis_file_solve_is_made_again_from_scratch(
    solver: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    solve_method = OptimizationProblem.solve

    def fail_with_a_basis(self: OptimizationProblem, *args: Any, **kwargs: Any) -> None:
        if "warmstart_fn" in kwargs:
            raise RuntimeError("basis rejected")
        solve_method(self, *args, **kwargs)

    monkeypatch.setattr(OptimizationProblem, "solve", fail_with_a_basis)

    with pytest.warns(UserWarning, match="Warm start after the heuristics failed"):
        objective = _solve_both_with_warm_start_patched(solver, lambda warm: None)

    monkeypatch.undo()
    assert objective == pytest.approx(_cold_objective(solver), rel=1e-9)


@pytest.mark.parametrize("solver", solver_params(["glpk"]))
def test_a_warm_start_without_solution_is_made_again_from_scratch(solver: str) -> None:
    # GLPK ends without a solution on an unreadable basis.
    def corrupt_the_basis(warm: HeuristicWarmStart) -> None:
        assert warm._basis is not None
        warm._basis.write_text("not a basis file\n")

    with pytest.warns(UserWarning, match="ended without a solution"):
        objective = _solve_both_with_warm_start_patched(solver, corrupt_the_basis)

    assert objective == pytest.approx(_cold_objective(solver), rel=1e-9)


# ---------------------------------------------------------------------------
# Where the option has no effect
# ---------------------------------------------------------------------------


def test_warning_in_benders_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(SimulationSession, "_run_benders", lambda self: None)
    monkeypatch.setattr(session_module, "validate_optim_config", lambda *a: None)
    config = optim_config_for("accurate").model_copy(
        update={
            "solver_options": SolverOptionsConfig(warm_start_heuristic=True),
            "resolution": ResolutionConfig(mode=ResolutionMode.BENDERS_DECOMPOSITION),
        }
    )

    with pytest.warns(UserWarning, match="no effect in benders-decomposition mode"):
        SimulationSession(build_thermal_study("one_cluster", "accurate"), config).run()


def test_warning_with_a_solver_that_cannot_warm_start() -> None:
    config = _config(optim_config_for("accurate"), "knitro", True)
    session = SimulationSession(build_thermal_study("one_cluster", "accurate"), config)

    with pytest.warns(UserWarning, match="no effect with solver 'knitro'"):
        session._warn_if_warm_start_has_no_effect(ResolutionMode.FRONTAL)


@pytest.mark.parametrize("solver", ["highs", "cbc"])
def test_no_warning_when_the_option_applies_or_is_off(solver: str) -> None:
    for warm_start in (True, False):
        config = _config(optim_config_for("accurate"), solver, warm_start)
        session = SimulationSession(
            build_thermal_study("one_cluster", "accurate"), config
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            session._warn_if_warm_start_has_no_effect(ResolutionMode.FRONTAL)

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
from typing import Any, List, Tuple

import numpy as np
import pytest

from gems_craft.model.resolve_library import resolve_library
from gems_craft.optim_config.parsing import (
    OptimConfig,
    ResolutionConfig,
    ResolutionMode,
    ScenarioScopeConfig,
    SolverOptionsConfig,
    TimeScopeConfig,
)
from gems_craft.study.resolve_components import build_data_base, resolve_system
from gems_craft.study.study import Study
from gems_runner.session import session as session_module
from gems_runner.session.session import SimulationSession
from gems_runner.simulation import block_solver as block_solver_module
from gems_runner.simulation.block_solver import BlockSolver
from gems_runner.simulation.heuristic_runner import apply_thermal_heuristics
from gems_runner.simulation.optimization import OptimizationProblem
from tests.e2e.functional.thermal_heuristic_helpers import (
    CASES,
    STUDIES_DIR,
    _base_system,
    _shared_library,
    build_thermal_study,
    optim_config_all_models,
    optim_config_for,
    total_output_sum,
    with_integer_strategy,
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
    warm_solve = BlockSolver._warm_solve

    def recorded(self: BlockSolver) -> Any:
        solve_function = warm_solve(self)
        warm_solves.append(solve_function is not None)
        return solve_function

    monkeypatch.setattr(BlockSolver, "_warm_solve", recorded)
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
    with BlockSolver(problem, solver, quiet_options(solver)) as warm:
        warm.first_solve()
        apply_thermal_heuristics(problem, config, [0])
        warm.second_solve()

    warm_iterations = simplex_iterations(solver, problem.linopy_model.solver_model)
    assert warm_iterations < _cold_second_solve_iterations(solver)


# ---------------------------------------------------------------------------
# Solver parameters and scenarios on the kept solver
# ---------------------------------------------------------------------------

# A parameter each persistent solver reads, set to a value that changes no result.
_TOLERANCE_PARAMETER = {
    "highs": "primal_feasibility_tolerance",
    "gurobi": "FeasibilityTol",
    "xpress": "feastol",
}


def _parameter_value(solver: str, solver_model: Any, name: str) -> float:
    if solver == "highs":
        _, value = solver_model.getOptionValue(name)
        return float(value)
    if solver == "gurobi":
        return float(solver_model.getParamInfo(name)[2])
    return float(getattr(solver_model.controls, name))


@pytest.mark.parametrize("solver", solver_params(PERSISTENT_SOLVERS))
def test_solver_parameters_reach_the_kept_solver(
    solver: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = _TOLERANCE_PARAMETER[solver]
    # For each 2nd solve: whether the solver was kept, and the parameter's value.
    second_solves: List[Tuple[bool, float]] = []
    second_solve = BlockSolver.second_solve

    def recorded(self: BlockSolver) -> None:
        second_solve(self)
        solver_model = self._problem.linopy_model.solver_model
        second_solves.append(
            (
                self._persistent is not None,
                _parameter_value(solver, solver_model, name),
            )
        )

    monkeypatch.setattr(BlockSolver, "second_solve", recorded)
    config = optim_config_for("accurate").model_copy(
        update={
            "solver_options": SolverOptionsConfig(
                name=solver, parameters=f"{name} 2e-7", warm_start_heuristic=True
            )
        }
    )

    SimulationSession(build_thermal_study("one_cluster", "accurate"), config).run()

    assert second_solves == [(True, pytest.approx(2e-7))]


def _two_scenario_study(mode: str, folder: Path) -> Study:
    """``one_cluster`` with a 2nd scenario: 60 % of the demand, 30 hours later.
    The heuristics bind in both scenarios."""
    spec = CASES["one_cluster"]
    system = with_integer_strategy(
        _base_system(spec.base_dir), spec.thermal_components, mode
    )
    load = next(
        p
        for c in system.components
        if c.id == "D"
        for p in c.parameters
        if p.id == "load"
    )
    load.scenario_dependent = True
    demand = np.loadtxt(STUDIES_DIR / spec.base_dir / "input/data-series/demand-ts.txt")
    np.savetxt(
        folder / "demand-ts.txt", np.column_stack([demand, 0.6 * np.roll(demand, 30)])
    )
    return Study(
        system=resolve_system(system, resolve_library([_shared_library()])),
        database=build_data_base(system, folder),
    )


@pytest.mark.parametrize("solver", solver_params(PERSISTENT_SOLVERS))
@pytest.mark.parametrize("mode", ["accurate", "fast"])
def test_warm_start_with_two_scenarios_in_a_block(
    solver: str, mode: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Frontal mode: both scenarios are in the same block, and the heuristics
    # change bounds along its scenario dimension. 4 days: small enough for the
    # size-limited Gurobi and Xpress licences.
    study = _two_scenario_study(mode, tmp_path)
    variable = "generation_power" if mode == "fast" else "num_units_on"

    def run(warm_start: bool) -> Tuple[float, List[float]]:
        config = optim_config_for(mode).model_copy(
            update={
                "time_scope": TimeScopeConfig(first_time_step=0, last_time_step=95),
                "scenario_scope": ScenarioScopeConfig(include=[0, 1]),
                "solver_options": SolverOptionsConfig(
                    name=solver, warm_start_heuristic=warm_start
                ),
            }
        )
        table = SimulationSession(study, config).run()
        totals = [total_output_sum(table, ["G"], variable, s) for s in (0, 1)]
        return float(table.objective_values()["value"].sum()), totals

    cold_objective, cold_totals = run(False)
    warm_solves = _record_warm_solves(monkeypatch)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warm_objective, warm_totals = run(True)

    assert cold_totals[0] != pytest.approx(cold_totals[1])
    assert warm_objective == pytest.approx(cold_objective, rel=1e-9)
    assert warm_totals == pytest.approx(cold_totals, rel=1e-9)
    assert warm_solves == [True]
    assert _warm_start_warnings(caught) == []


# ---------------------------------------------------------------------------
# Basis file
# ---------------------------------------------------------------------------

_BASIS_FILE_SOLVERS = [s for s in SOLVERS if s not in PERSISTENT_SOLVERS]


@pytest.mark.parametrize("solver", solver_params(_BASIS_FILE_SOLVERS))
def test_no_basis_file_is_left(
    solver: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(block_solver_module, "_temporary_root", lambda: str(tmp_path))

    _objectives("one_cluster", "accurate", solver, True, "sequential")

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("solver", solver_params(_BASIS_FILE_SOLVERS))
def test_no_basis_file_is_left_when_the_block_fails(
    solver: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(block_solver_module, "_temporary_root", lambda: str(tmp_path))
    problem, _ = thermal_problem("one_cluster", "accurate", WEEK, solver)

    with pytest.raises(RuntimeError, match="heuristic failed"):
        with BlockSolver(problem, solver, {}) as warm:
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
    with BlockSolver(problem, solver, quiet_options(solver)) as warm:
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
    def break_the_solver(warm: BlockSolver) -> None:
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
    def corrupt_the_basis(warm: BlockSolver) -> None:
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


# knitro cannot start from a basis; linopy can pass one to cplex, which is not
# tested here.
@pytest.mark.parametrize("solver", ["knitro", "cplex"])
def test_warning_with_a_solver_that_is_not_warm_started(solver: str) -> None:
    config = _config(optim_config_for("accurate"), solver, True)
    session = SimulationSession(build_thermal_study("one_cluster", "accurate"), config)

    with pytest.warns(UserWarning, match=f"no effect with solver '{solver}'"):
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

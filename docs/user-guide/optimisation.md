# Optimisation: building and solving problems with GemsPy

GemsPy offers three levels of abstraction for running an optimisation:

| Level | Entry point | Best for |
|---|---|---|
| High-level (recommended) | `run_study()` | Directory-based studies, no custom logic |
| Mid-level | `SimulationSession` | Full control over config and resolution mode |
| Low-level | `build_problem()` | Fine-grained programmatic control |

---

## High-level: `run_study()`

The simplest way to run a study is a single function call.  It reads the study
directory, loads `input/optim-config.yml` (using defaults when absent), solves
the problem, and writes the simulation table to folder
`output/<run_id>/simulation_table/` as it is solved, in
Parquet by default (see [Retrieving outputs](outputs.md)). The run id is the
start time to the second plus a short random suffix (e.g.
`20261009T143502-3f9a1c`), so every run gets its own folder.

~~~ python
from pathlib import Path
from gems_runner.study.runner import run_study

run_study(Path("my_study"))
~~~

An alternative `optim-config.yml` path can be provided:

~~~ python
run_study(Path("my_study"), optim_config_path=Path("configs/my_config.yml"))
~~~

---

## Mid-level: `SimulationSession`

`SimulationSession` gives you explicit control over which configuration is used.
`run()` returns a `SimulationTable`, held in memory, or stored on disk when an
`output_dir` is given (see [Retrieving outputs](outputs.md)).

~~~ python
from pathlib import Path
from gems_craft.study.folder import load_study
from gems_runner.session import SimulationSession
from gems_craft.optim_config import load_optim_config

study = load_study(Path("my_study"))
optim_config = load_optim_config(Path("my_study/input/optim-config.yml"))

session = SimulationSession(study=study, optim_config=optim_config)
results = session.run()  # returns a SimulationTable
~~~

The resolution strategy (frontal, sequential, parallel, Benders) is selected
automatically from `optim_config.resolution.mode`.  See
[Optimisation configuration](optim-config.md) for details.

---

## Low-level: `build_problem()`

Use `build_problem()` when you need direct access to the `OptimizationProblem`
object — for example to export an LP file, inspect variable labels, or chain
multiple solve calls.

### Building the optimisation problem

~~~ python
from pathlib import Path
from gems_craft.study import Study
from gems_craft.study.folder import load_study
from gems_runner.simulation import build_problem, TimeBlock

study = load_study(Path("my_study"))

problem = build_problem(
    study,
    TimeBlock(1, list(range(timespan))),
    scenario_ids=list(range(nb_scenarios)),
)
~~~

`scenario_ids` is a list of Monte-Carlo scenario indices (0-based).  For
example, `scenario_ids=[0, 1, 2]` runs three scenarios.

### Solving the optimisation problem

~~~ python
problem.solve()                    # uses HiGHS by default
print(problem.objective_value)     # float
print(problem.status)              # 'ok' or 'warning'
~~~

A different solver or additional solver options can be passed via `solver_name`.
HiGHS, Xpress (≥ 9.8), and Gurobi (≥ 10.0) are supported:

~~~ python
problem.solve(solver_name="highs", threads=4)   # HiGHS
problem.solve(solver_name="xpress")             # Xpress
problem.solve(solver_name="gurobi")             # Gurobi
~~~

> **Note** — dual variables and reduced costs are available as model outputs
> when using any of these solvers.  Xpress and Gurobi require their respective
> Python packages (`xpress>=9.8`, `gurobipy>=10.0`) and a valid licence.
> All three receive the problem in memory through linopy's direct API, without
> writing an LP file; pass `io_api="lp"` (or `"mps"`) to use a file instead.

### Exporting the LP file

~~~ python
problem.export_lp(Path("debug.lp"))
~~~

---

## Exporting parametric problems

`export_parametric_problems()` writes one problem shared by all time blocks
and scenarios, and the entries that differ between them, without solving.

~~~ python
from pathlib import Path
from gems_craft.study.folder import load_study
from gems_craft.optim_config import load_optim_config
from gems_runner.parametric import export_parametric_problems

study = load_study(Path("my_study"))
optim_config = load_optim_config(Path("my_study/input/optim-config.yml"))

export_parametric_problems(study, optim_config, Path("my_study/export"))
~~~

Scenarios are those of `scenario-scope`, resolved by the
[scenario builder](scenario-builder.md). Parameters that depend on time or on
the scenario vary; they may appear anywhere (right-hand side, coefficient,
bound, objective).

Each block and scenario is a problem of its own: `expec()` applies to one
scenario, so the objective is not weighted by the scenario probability. With
several scenarios, every variable must therefore depend on the scenario; in
Benders mode, a variable of the subproblem may not depend on it only if it is
located in `master-and-subproblems`.

Blocks follow `resolution.mode`: one block for `frontal`, one per
`block-length` for `parallel-subproblems` (the time scope must be a multiple
of `block-length`), a `master` and a `subproblem` for `benders-decomposition`.
`sequential-subproblems` is rejected.

~~~
export/
  manifest.json                {"format_version": 1, "problems": ["problem"], "scenarios": [0, 1, 2], "blocks": [0, 1]}
  problem.mps                  problem of the first block and scenario
  problem_parameters.parquet   entries that differ between blocks or scenarios
~~~

In Benders mode, `problem` is replaced by `master` and `subproblem` (one MPS
and one Parquet file each, `"problems": ["master", "subproblem"]`), and
`structure.txt` lists the variables shared by both, as for a Benders run.

The Parquet file has one row per entry, block and scenario: `kind` (`rhs`,
`coef`, `lower`, `upper`, `obj`, `obj_const`), `row` and `col` (names in the
MPS file, null when not relevant), `block`, `scenario` and `value`.

- `rhs`: each row of the MPS file has one finite bound, or two equal ones
  (equality); the value replaces it, or both.
- `coef`, `obj`: the coefficient is always in the MPS file, so it is only
  replaced. When it is zero in the first block and scenario, it is 1 in the
  MPS file: apply the entries of every block and scenario, the first one
  included.
- `obj_const`: the objective constant, not in the MPS file; written for every
  block and scenario when it is not zero.

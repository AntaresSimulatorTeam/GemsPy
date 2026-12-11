# AGENTS.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**GemsPy** is a Python interpreter for the GEMS (Generic Energy Systems Modelling Schema) framework — a high-level modeling language for simulating energy systems under uncertainty. It allows users to define energy system models via YAML without writing solver code directly.

## Commands

**Install:**
```bash
uv sync --group dev
```

**Test:**
```bash
uv run pytest                                          # run all tests
uv run pytest -n auto                                  # run all tests in parallel
uv run pytest tests/path/to/test_file.py::test_name   # run a single test
uv run pytest -n auto --cov gems_craft --cov gems_craft_hybrid --cov gems_runner --cov-report xml  # with coverage
```

**Lint & Format:**
```bash
uv run black src tests
uv run isort --profile black src tests
uv run mypy
```

**Running:**
```bash
# CLI entry point
gemspy \
  --model-libs  path/to/lib1.yml path/to/lib2.yml \
  --components   path/to/components.yml \
  --timeseries   path/to/timeseries/ \
  --duration     8760 \
  --scenarios    1

# Python API — directory-based study
from gems_craft.study.folder import load_study
from gems_runner.study.runner import run_study

study = load_study(Path("path/to/study_dir"))   # reads input/, model-libraries/, data-series/
run_study(Path("path/to/study_dir"))            # loads study, solves, writes output/<run_id>/simulation_table/ (Parquet)

# Python API — programmatic study
from gems_craft.study import Study
from gems_runner.simulation import build_problem, TimeBlock

study = Study(system=system, database=database)
problem = build_problem(study, TimeBlock(1, list(range(8760))), scenarios=1)
problem.solve(solver_name="highs")
```

## Architecture

The pipeline flows: **YAML input → parsing → model resolution → system instantiation → optimization problem → HiGHS solver (via linopy) → results**

An optional `optim-config.yml` activates decomposition: variables and constraints are split across a master problem and subproblems, with either sequential resolution or full Benders decomposition.

### Three packages: `gems_craft`, `gems_craft_hybrid`, and `gems_runner`

The codebase is split into three packages along a solver-dependency boundary:

- **`gems_craft`** (`src/gems_craft/`) — the domain model and all YAML I/O. No solver dependency at the module level; importable on its own for building, editing, validating, and querying systems (e.g. an API layer) without touching solve-time code. Deps: `numpy`, `pandas`, `PyYAML`, `pydantic`, `anytree`, `antlr4-python3-runtime`.
- **`gems_craft_hybrid`** (`src/gems_craft_hybrid/`) — read/write support for *hybrid* GEMS studies, an extended format used to interoperate with Antares Simulator. No solver dependency, depends only on `gems_craft`. Hybrid studies cannot be simulated by GemsPy. The hybrid-only port-type fields (`area-connection`, `thermal-capacity-connection`) are declared directly on `gems_craft`'s own `PortTypeSchema` and are parsed (but otherwise ignored) for every library, hybrid or not. `write_yaml_library` omits empty keys and raises when a port type has `area-connection`, naming `write_yaml_hybrid_library` (`gems_craft_hybrid/model/parsing.py`), which keeps the mandatory empty `area-connection` keys. `gems_craft_hybrid` also adds the system-level extension (`HybridSystemSchema`, adding `area-connections`, `thermal-capacity-connections` on systems), reusing `gems_craft`'s schema-parameterized `load_input_system`/`parse_yaml_system`/`write_yaml_system`.
- **`gems_runner`** (`src/gems_runner/`) — solve-time execution. Depends on `gems_craft` plus `linopy`, `xarray`, `highspy`, all installed as part of the base `gemspy` package (`pip install gemspy` installs the full solver stack, not just `gems_craft`'s dependencies).

### Core Modules

**`gems_craft/model/`** — Immutable model templates.
- `Model`: defines component behavior (parameters, variables, constraints, ports)
- `Library`: a collection of models, loaded from YAML
- `Taxonomy` (`taxonomy.py`): categories naming the items a model must expose. Models opt in via `taxonomy-category`. `taxonomy.py` holds the data and `load_taxonomy` only; conformance lives in `validation.py` (`check_library_against_taxonomy`, and `validate_libraries_against_taxonomy` for libraries declaring a `taxonomy`), which `load_study` calls after parsing — `parse_yaml_library` stays a pure reader. `load_study` reads the `Taxonomy` from the optional `input/taxonomy.yml`.
- `PortTypeSchema` (`parsing.py`) also declares the hybrid-only `area-connection` (`AreaConnectionSchema`) and `thermal-capacity-connection` (`PortThermalCapacitySchema`) fields; `resolve_library.py`'s `_convert_port_type` parses and discards them for every library, hybrid or not.

**`gems_craft/expression/`** — Mathematical expression language and AST (structural/static analysis only — no numeric evaluation).
- `ExpressionNode`: base frozen dataclass for all expression tree nodes
- Grammar is defined in `grammar/Expr.g4` and parsed via ANTLR4 (generated files live in `expression/parsing/antlr/` — do not edit directly; regenerate with `uv run bash grammar/generate-parser.sh`, then `black`/`isort`)
- `ExpressionVisitor` is the dominant pattern for traversing and transforming expression trees (linearization support, printing, degree analysis, indexing)
- `TimeScenarioIndexingVisitor` (`indexing.py`) computes an expression's `IndexingStructure` (time, scenario, `sets: FrozenSet[str]`) and validates time shifts/indices and set indexing; time shifts, indices and sum bounds use the restricted `time_expr` grammar rule (numbers, parameters, `+ - * / ^`, scalar functions). `model.py` (`_check_time_amounts`) also rejects, when the model is created, time-dependent amounts and time operators on a time-independent operand.
- Custom sets (`SetIndexNode`, `SumOverNode` — `X[fuel]`, `X[fuel=2]`, `X[fuel+1]`, `X[segment=2, fuel=1]`, `sum_over(fuel, expr)`):
  - Schemas: `sets:` on libraries (global) and models (local), `indexed-by:` on parameters/variables; `system.yml` instantiates global sets at system level and local sets per component (`SetInstanceSchema`, list or `"a..b"` range). Set ids may not clash with variable/parameter ids nor be `t`, `time`, `scenario`, `component` (`ModelIdentifiers`, `parse_expression.py`).
  - Validation: resolution-time in `resolve_library.py`/`model.py` — set positions/shifts use the `time_expr` rule and may not depend on the indexed set (`x[fuel=a]` with `a` indexed by `fuel`, `_check_set_amounts`); instantiations in `study/validation.py` (`check_custom_sets`).
  - Data: `SetIndexedSeriesData` (`study/data.py`), from tidy files (`dataframe_to_set_indexed_series`) or inline nested dicts in `system.yml` (`nested_dict_to_set_indexed_series`).
  - Solve-time: `VectorizedBuilderBase` implements both nodes (one xarray/linopy dim per set, 0-based positions, cyclic `X[fuel+1]`; positions/shifts may vary per component, time or scenario). Local sets may be ragged across a model's components — dims are padded to the largest and masked, with per-component sizes in `set_sizes`.
  - Outputs: `set_id` (set ids sorted, `|`-joined) / `set_index` (element names) columns of `SIMULATION_TABLE_SCHEMA`, padded positions dropped (`SimulationTableBuilder._da_to_df`).
- Numeric evaluation (`EvaluationVisitor`) lives in `gems_runner.expression.evaluate`, not here — several of its node handlers (`dual()`, `reduced_cost()`, `variable()`) are solver-output-shaped and only make sense at solve time.

**`gems_craft/study/`** — Study definition and instantiation.
- `System` (`system.py`): resolved topology — graph of `Component`s, `PortRef`s, and `PortsConnection`s after library references are substituted
- `Study` (`study.py`): dataclass pairing a `System` with a `DataBase`; validates that the database supplies every parameter required by the system
- `DataBase` (`data.py`): manages time-series, scenario and set-indexed data
- `load_study` (`folder.py`): convenience function for directory-based studies (`input/system.yml`, `input/model-libraries/`, `input/data-series/`)
- `run_study` lives in `gems_runner.study.runner` (it drives an actual solve via `SimulationSession`)

**`gems_craft/optim_config/`** — Decomposition configuration schema (no solver dependency; consumed by `gems_runner` at solve time).
- `OptimConfig` (`parsing.py`): top-level config loaded from `optim-config.yml`
- `ResolutionMode` (`parsing.py`): `FRONTAL` (default), `SEQUENTIAL_SUBPROBLEMS`, `PARALLEL_SUBPROBLEMS`, or `BENDERS_DECOMPOSITION`
- `ModelDecompositionConfig` (`parsing.py`): per-model assignment of variables/constraints/objective contributions to master or subproblems
- `SplitAxisConfig` (`parsing.py`): one `resolution.split-by` axis of Benders mode, a global `set` or a component `property`; placement rules per split axis checked in `validation.py`
- `HeuristicConfig` (`parsing.py`): per-model binding of a built-in heuristic (`fast`/`accurate`) to the model's own parameters/variables

**`gems_craft/libs/`** — Resolves the path to bundled YAML model libraries shipped with the package.

**`gems_craft_hybrid/model/`** — `write_yaml_hybrid_library`: writes a hybrid library and keeps the mandatory empty `area-connection` keys. `write_yaml_library` remains the "full GEMS" writer: it omits empty keys and raises when a port type has `area-connection`.

**`gems_craft_hybrid/study/`** — `HybridSystemSchema(SystemSchema)`: adds `area-connections` (`AreaConnectionsSchema`) and `thermal-capacity-connections` (`ThermalCapacityConnectionSchema`, referencing a `ThermalComponentSchema`).

**`gems_runner/simulation/`** — Optimization problem construction and solving.
- `OptimizationProblem` (`optimization.py`): main interface; translates a `Study` into a linopy model solved by HiGHS
- `build_benders_problems` (`decomposition.py`): builds the Benders master once, and one problem per time block with all scenarios, split into `DecomposedProblem`s by `SubproblemKey` (scenario, block, `split-by` axes); returns `BendersProblems`
- `write_benders_files` (`couplings.py`): writes one MPS per Benders problem (via highspy) and `structure.txt` (coupling name and MPS column index per problem)
- `VectorizedLinearExprBuilder` (`linearize.py`): `ExpressionVisitor` subclass that converts an expression AST into a `VectorizedExpr`
- `VectorizedBuilderBase` (`vectorized_builder.py`): shared base for all vectorized visitors (used by both `linearize.py` and `extra_output.py`)
- `TimeBlock` (`time_block.py`): defines the temporal window for one solve
- `SimulationTableBuilder` (`simulation_table.py`): result extraction as a flat pandas `DataFrame`
- `SimulationTable` (`simulation_table.py`): the results of a run, in memory or stored on disk (`open` / `save`); reads its rows through an internal `_TableStore` (`table_store.py`: `_MemoryStore`; `table_folder.py`: `_FolderStore`) and exposes the results of a component and of its outputs (`component(...).output(...)` → `ComponentResults` / `OutputResults`) and `to_pandas` / `iter_scenario_frames` / `scan`
- `_TableWriter`, `_Manifest` (`table_folder.py`): write a simulation table folder (one file per scenario, `scenario-common`, `manifest.json` written last)
- `SimulationColumns`, `SIMULATION_TABLE_SCHEMA` (`table_schema.py`): columns and fixed schema of the simulation table
- `apply_thermal_heuristics` (`heuristic_runner.py`): injects heuristic-derived bounds into a solved problem
- `find_min_generation_fast` / `find_num_units_accurate` (`thermal_heuristic.py`): the `fast`/`accurate` heuristic functions

**`gems_runner/session/`** — `SimulationSession`, the stateful entry point wrapping a loaded study for interactive solving. With an `output_dir`, it writes the results to one file per scenario in `output_dir/simulation_table/` (`output_format`, Parquet by default, written in row groups of up to 64,000 rows) and returns the stored table: in sequential and parallel modes, the rows of each block as soon as the block is solved; in frontal mode, which solves once, one scenario at a time. Without an `output_dir`, results stay in memory. `run_study` and the `gemspy` CLI always store them, in `<study>/output/<run_id>/simulation_table/`. Benders mode requires an `output_dir`, writes there the MPS files and `structure.txt` instead of a table folder, runs Xpansion's `benders` and returns an empty table.

**`gems_runner/main/`** — the `gemspy` CLI entry point (`main_cli`).

### Key Design Patterns

- **Visitor pattern** for all expression tree operations (`ExpressionVisitor` subclasses). Use `ExpressionVisitorOperations` as a base when the return type supports `+, -, *, /` — it provides those four method implementations for free. `power` is not among them: numeric visitors implement it with `gems_runner.expression.power.real_power`.
- **Template-method via single abstract method**: `VectorizedBuilderBase` implements all 18+ visitor methods once with `xr.DataArray`-compatible semantics; concrete subclasses only override `variable()` (and optionally a few linopy-specific methods).
- **Indexing dimensions**: parameters and variables carry time and scenario indices explicitly via `IndexingStructure`; expressions track these automatically.

## Further Reading

- [Python Convention](docs/agents/python-convention.md) — Code style, conventions, and agent guardrails
- [Testing](docs/agents/testing.md) — Testing strategy and layer overview
- [docs/getting-started.md](docs/getting-started.md) — Installation and first study walkthrough
- [docs/user-guide.md](docs/user-guide.md) — Full user documentation
- [docs/developer-guide.md](docs/developer-guide.md) — Contributor guide
- [grammar/](grammar/) — ANTLR4 grammar source (`Expr.g4`)

> **Full ecosystem developer guide:** the authoritative branching, versioning, CI/CD, and release process for all repositories (including GemsPy) lives in the GEMS Developer Guidelines, published at <https://gems-energy.readthedocs.io/en/latest/support/dev-guidelines/>. Fetch this page (e.g. via WebFetch) before any branching, versioning, or release work.

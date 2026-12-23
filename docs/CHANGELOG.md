# Changelog

All notable changes to GemsPy are documented here.

## [Unreleased]

### Added
- **Custom-set indexing** - parameters, variables and outputs may be indexed by
  custom sets (fuels, segments, tiers...) in addition to time and scenarios.
  - Libraries declare global sets and models local sets (`sets:`); parameters
    and variables list theirs in `indexed-by:`. `system.yml` gives the elements
    of global sets in its own `sets:` and of local sets on each component, as a
    list or a range (`"0..9"`). Components of one model may give a local set
    different elements and sizes.
  - New expression forms: `X[fuel]`, `X[fuel=2]`, `X[fuel+1]`,
    `X[segment=2, fuel=1]` and `sum_over(fuel, expr)`. Positions are 0-based and
    `X[fuel+1]` wraps around the component's own elements. A position or shift
    follows the same grammar as a time shift and may be given by a parameter
    varying per component, time step or scenario,
    but not by the indexed set (`x[fuel=a]` with `a` indexed by `fuel` is
    rejected when the model is created). An index list may combine time and
    sets (`x[t-1, fuel=0]`), and `x[t=3]` is accepted as a time index, like
    `x[3]`.
  - Checked when the library is resolved (unknown sets, a bound indexed by a set
    its variable or constraint is not, a local set crossing a port) and when the
    system is loaded (missing or unknown instantiations, duplicate elements, an
    element containing `|`). A set id may not be a variable or parameter id, nor
    `t`, `time`, `scenario` or `component`. `sum_over` of an operand not indexed
    by the set raises a warning.
  - Set-indexed data is read from tidy files (one row per combination, columns
    `time`, `scenario`, one per set and `value`). Parameters indexed by sets only
    may also give their values inline in `system.yml`
    (e.g. `value: {gas: 45, coal: 30}`).
  - Simulation tables gain `set_id` (set ids, sorted and joined by `|`) and
    `set_index` (element names) columns. For a set-indexed output,
    `component(...).output(...).value()` returns data keyed by `set_index`.
- **Data series**
  - Series files may also use the `.tsv` extension.
  - A time- or scenario-dependent parameter may also read a tidy file (columns
    `time`, `scenario`, `value`), recognised by a `value` column in its first row.
- **Taxonomy display priority** - taxonomy parameters and properties accept an
  optional `display-priority`: `high` or `normal` (default), a UI-only hint on
  which inputs to show first. Exposed as `TaxonomyInputItem.display_priority`
  (`DisplayPriority` enum).

### Changed
- Xpress now receives the problem in memory through linopy's direct API, like
  HiGHS and Gurobi, instead of through an LP file.
- **Breaking** - time shifts, time indices and time sum bounds only accept
  numbers, parameters, `+ - * / ^`, parentheses and the functions `floor`,
  `ceil`, `round`, `abs`, `max`, `min`, `expec`, with the usual precedence and
  no extra parentheses: `x[t-2^2]` is `x[t-4]`, and `x[t - ceil(d / 2)]` no
  longer needs to be written `x[t - (ceil(d / 2))]`. Variables, port fields,
  sums and comparisons are rejected when the library is parsed. A unary minus
  must start the expression or a parenthesis: write `x[a * (-1)]`, not
  `x[a * -1]`, and `x[t - 4 * 2^(-1)]`, not `x[t - 4 * 2^-1]`. Their
  parameters must be declared `time-dependent: false`: `x[t - d]` or `x[d]`
  with `d` varying in time is rejected when the model is created.
- **Breaking** - a time shift, a time index or a time sum with bounds applies
  only to an expression that depends on time: `y[t]`, `y[t-1]`, `y[0]` or
  `sum(t-1 .. t, y)` with `y` time-independent is rejected when the model is
  created. `sum(y)` still accepts it.
- **Breaking** - a port field outside `sum_connections` (e.g. `p.f <= 0`) is a
  syntax error.
- **Breaking** - **`drop` out-of-bounds mode** skips a constraint where it
  reads a variable, a parameter or a port field outside the block, in its
  expression or its bounds, including through a time index or a time sum bound
  (e.g. `x[200]`, `x[d]`, `sum(-1 .. 1, x)`), instead of wrapping around the
  block. Aggregations (`sum(x[t-1])`, `expec(...)`) are skipped as soon as one
  read is out of the block. The definition of a port field is not inspected. A
  constraint skipped for every component, time step and scenario logs a
  warning.
- **Breaking** - the simulation table schema gains the `set_id` and `set_index`
  string columns and the manifest `schema_version` becomes 2, so tables saved
  by 0.3.0 and 0.4.0 can no longer be opened.
- **Breaking** - several series files with the same name and different
  extensions (e.g. `load.txt` and `load.csv`) are rejected.
- The deprecated `SimulationTable.to_dataset()` and `to_netcdf()` raise
  `NotImplementedError` on a table with set-indexed outputs.
- **Breaking** - `parse_yaml_system` now raises `ValueError` (wrapping
  pydantic's `ValidationError`) on invalid input, like `parse_yaml_library`.
  Code catching `ValidationError` from it must catch `ValueError` instead.

### Fixed
- `x[d]` with `d` varying per component or per scenario read `x` at the
  first value of `d` only.
- In `drop` mode, a time shift or index of a shifted expression (e.g.
  `(x[t-1])[0]`) skipped the constraint at the wrong time steps.
- In `drop` mode, a bound without a component dimension was masked differently
  from the other side of the constraint.
- A non-integer time sum bound given by a parameter was truncated. It now
  raises an error.
- **Sequential mode blocks** (#345) - the `sequential-subproblems` loop decided
  from each block's start whether to go on, which caused three bugs. Studies
  outside these three cases give the same results.
  - **The last timestep is solved.** With `block-overlap: 0` and
    `last-time-step - first-time-step` a multiple of `block-length`, the last
    timestep was missing from the output, with no error. It is now solved in a
    block of its own; the other blocks are unchanged.
  - **A time scope of a single timestep runs** in sequential mode, as one
    block, instead of raising `ValueError`.
  - **No block lies inside the previous one.** With `block-overlap > 0`,
    blocks starting after the first block that reaches `last-time-step` were
    solved too, though they only re-solved its timesteps (e.g. `[9..11]` after
    `[6..11]` for `0..11`, `block-length: 6`, `block-overlap: 3`; over a full
    year `0..8759`, one extra block for `48`/`12`, `48`/`24` or `24`/`12`).
    They are no longer solved, so their rows, including their
    `objective-value`, disappear from the output; the values of the other
    blocks do not change. Tooling that reads the latest block for each
    timestep now reads the previous block's values, identical for
    time-dependent variables when the whole overlap is pinned
    (`carry-over-length` omitted or equal to `block-overlap`).
- **Unknown root keys rejected** - `parse_yaml_system` and `parse_yaml_library`
  now reject a key placed at the root of the file instead of under `system:` or
  `library:` (e.g. `connections` or `area-connections` at the wrong indentation
  level); such a key was silently ignored, so a study could run with its
  components disconnected. A file without the `system:` or `library:` key now
  raises a `ValueError` instead of a `KeyError`. Errors name the file that was
  read and give locations from the root of the file (e.g.
  `system.components.0.bogus`).

## [0.4.0] - 2026-11-20

The expression language gains the power operator `^`. Simulation table views
are renamed so they are not confused with GEMS views, and heuristic
inputs/outputs must set `type` explicitly. This release contains breaking
changes, marked **Breaking** below.

### Added
- **Power operator `^`** - `p^2`, `2^p`, `p^(1 + q)` in any expression of a
  model library; `^` was a parse error before. It binds tighter than `*`, `/`
  and unary minus (`-2^2` is `-(2^2) = -4`), and is right-associative (`2^3^2`
  is `2^(3^2)`). Inside a time shift, a power is written in parentheses
  (`x[t-(2^2)]` is `x[t-4]`). In constraints, bounds and objectives, its
  operands can only be parameters and literals: any power of a variable is
  rejected as non-linear, even `x^1` and `x^0`. In extra outputs, variables
  are allowed. `^` never raises on values: a negative base with a fractional
  exponent gives `nan`, zero with a negative exponent or an overflow gives
  `inf`, cell by cell. In the Python API, `param("p") ** 2` builds the new `PowerNode`.

### Changed
- `ComponentView` and `OutputView` are renamed `ComponentResults` and
  `OutputResults`, so that they are not confused with GEMS views. The calls
  `component(...).output(...)`, `value()` and `data` are unchanged.
- **Breaking** - In optim-config `heuristics`, every `inputs`/`outputs` entry
  must now set `type`; it no longer defaults to `parameter`.
- **Breaking** - `ExpressionVisitor.power` is abstract: a custom visitor must
  implement it to be instantiated.
- Faster problem build on large systems: a port field summed from connected
  components no longer builds a dense (components x connected components)
  matrix. YAML files (systems, libraries, taxonomy, optim-config) are read
  with libyaml when it is available.

### Deprecated
- `ComponentView` and `OutputView`: use `ComponentResults` and `OutputResults`.

### Fixed
- A scenario that needs a time series the data-series file does not have
  raises a `ValueError` naming the component, the parameter, the scenarios,
  the file and where the time series number came from, instead of a numpy
  `IndexError`. `SimulationSession.run()` reports it before building any
  problem, through `validate_optim_config(..., database=...)`.
- `modeler-scenariobuilder.dat` refuses a time series number below 1. `0` used
  to read the last column of the file.
- A port field defined by a constant expression (e.g. `definition: 0`) no
  longer makes `build_problem` fail when its component is connected; the
  constant is contributed once per connection.

## [0.3.0] - 2026-10-29

Simulation results are now written to disk as they are solved, as one file per
scenario; model semantics move closer to Antares Simulator; hybrid libraries
can be written in the form Antares Simulator expects. This release contains
breaking changes, marked **Breaking** below.

### Added
- **Simulation tables stored on disk** - `SimulationTable.save(path, format)`
  writes a folder with one file per scenario, a `scenario-common` file for the
  rows shared by all scenarios and a `manifest.json` written last.
  `SimulationTable.open(path)` reads it back lazily, opening only the files a
  call needs. `SimulationTable` is exported from `gems_runner.simulation`.
- **Simulation table read API** - `to_pandas(components, outputs, scenarios)`,
  `iter_scenario_frames()`, `scan()` (a `pyarrow.dataset.Dataset`),
  `scenarios`, `objective_values()`, and `block=` on `component(...).output(...)`
  and `OutputView.value()` to select one block.
- **Parquet output** - zstd-compressed Parquet, chosen with `--output-format` /
  `output_format`. `pyarrow` is now a runtime dependency.
- **Expression language**
  - Time sums accept absolute bounds (e.g. `sum(0 .. 2, x)`, `sum(0 .. t, x)`)
    as well as bounds relative to `t`.
  - Objective contributions may contain constant terms (e.g.
    `sum(cost * generation + 1)`); `objective_value` includes them, the
    linopy objective and the LP export do not.
  - Every expression field of a model library accepts a plain YAML number
    (e.g. `definition: 0`), not only variable bounds.
- **Taxonomy conformance** - `load_study` reads the optional
  `input/taxonomy.yml` and checks every library declaring a `taxonomy` against
  it.
- **Hybrid libraries**
  - `write_yaml_hybrid_library` writes a hybrid library with the three
    mandatory `area-connection` keys (`null` when unused), as Antares Simulator
    requires.
  - Port types accept the optional `price` key in `area-connection` (Antares
    Simulator 10.2).

### Changed
- **Breaking** - **results written to disk as they are solved.** `run_study`
  and the `gemspy` CLI write `output/<run_id>/simulation_table/` (see above),
  in Parquet by default, instead of a single CSV file. Sequential and parallel
  modes write each block as soon as it is solved, so the whole table is never
  held in memory. `SimulationSession(..., output_dir=...)` does the same and
  returns the stored table, on which `data` raises (use `to_pandas()` or
  `iter_scenario_frames()`). Benders mode writes no table.
- **Breaking** - **one fixed simulation table schema**: nullable `Int64`
  indices, `string` labels, `float64` values (`SIMULATION_TABLE_SCHEMA`).
  `OutputView.value()` and `data` raise when the requested values span several
  blocks, unless `block=` is given.
- **Breaking** - **model parameters are time- and scenario-dependent by
  default**, as in Antares Simulator. Declare `time-dependent: false` /
  `scenario-dependent: false` for parameters that must stay constant.
- **Breaking** - **time-sum bounds** must be time-independent and contain no
  variable, which is checked when the model is created.
- **Breaking** - **taxonomy**: loading a study whose library declares a
  `taxonomy` fails if no matching taxonomy is supplied. `TaxonomyData` is
  renamed `TaxonomySchema`.
- **Breaking** - **validation moved to dedicated modules**:
  `check_library_against_taxonomy` to `gems_craft.model.validation`;
  `consistency_check` and `Study.check_consistency()` to
  `gems_craft.study.validation`, as `check_component_models` and
  `check_data_requirements(study)`. No behavior change.
- **Breaking** - `write_yaml_library` raises on a library whose port types have
  `area-connection` or `thermal-capacity-connection`; use
  `write_yaml_hybrid_library`.
- **Unique output folder per run** - run ids now include seconds and a random
  suffix (e.g. `20261009T143502-3f9a1c`), and an existing folder is never
  reused.

### Deprecated
- `SimulationTable.to_csv()`, `to_parquet()`, `to_dataset()` and `to_netcdf()`:
  use `save()`, or build an xarray object from `to_pandas()`.

### Removed
- **Breaking** - the `playlist-file` option of `scenario-scope`; list the
  scenarios inline.
- **Breaking** - `merge_simulation_tables`.

### Fixed
- `solver-options.logs` now controls solver output; it was passed to the
  solver as an unknown option and had no effect.
- Rows of single-scenario solves (every sequential/parallel block) now carry
  their `scenario_index`, so scenarios can be told apart.
- `OutputView.value()` works on outputs without a time or scenario dimension
  for any index of the missing dimension.
- Time sums with bounds relative to `t`: a start after the end gives an empty
  sum, bounds may contain time operators, and scenario-dependent bounds make
  the sum scenario-dependent.
- Invalid time or scenario scopes (`first-time-step` after `last-time-step`,
  an empty scenario selection, a single-time-step sequential run) are rejected
  before solving, with an explicit message.

---

## [0.2.0] - 2026-08-24

### Added
- **Integer strategy and thermal heuristics** - components can now set
  `integer-strategy` (`exact` (default), `relaxed`, or `heuristic` +
  `heuristic-id`) to control how their model's integer/binary variables are
  built. `heuristic` relaxes to continuous and triggers a second solve in
  `SimulationSession`, after which built-in heuristics (`fast`, `accurate`)
  compute tighter variable bounds from the first solve. Each model declares
  what a heuristic reads/writes via `models[].heuristics` in
  `optim-config.yml`.
- **`lower_bound(variable_name)`** and **`upper_bound(variable_name)`** operators in the
  expression language, usable in `extra-outputs` and port-field-definitions. Both take a bare
  variable identifier and return its *current* lower/upper bound post-solve — in particular
  reflecting mutations made by thermal heuristics (see "Integer strategy and thermal
  heuristics" above).

### Changed
- **Sequential mode carry-over length is now user-controlled** through the new
  `resolution.carry-over-length` parameter (default: `block-overlap`), which
  sets how many of the shared leading timesteps of block *N+1* are pinned to
  block *N*'s already-solved values. This also fixes an incorrect stitching
  for `block-overlap >= 2`, where the previous hardcoded behaviour pinned block
  *N+1*'s first timestep to block *N*'s **last** timestep — a different
  absolute timestep.
- **linopy upgraded to `>=0.9.0`** - the minimum supported Python version rises
  to **3.11** accordingly (linopy 0.9 requires Python >= 3.11).

### Fixed
- **Standard library parsing now accepts hybrid port-type fields** -
  `parse_yaml_library` (the standard, non-hybrid parser) no longer rejects
  `area-connection` / `thermal-capacity-connection` on port-types, so a
  library YAML file can be used as-is in both "full GEMS" and hybrid studies.
  `AreaConnectionSchema` and `PortThermalCapacitySchema` moved from the
  deleted `gems_craft_hybrid/model/` (`HybridLibrarySchema` /
  `HybridPortTypeSchema`) directly onto `gems_craft`'s own `PortTypeSchema`;
  the fields are parsed and validated but otherwise ignored outside hybrid
  consumers.

---

## [0.1.3] - 2026-07-24

### Added
- **`taxonomy` field on `LibrarySchema`** - optional free-form string field on
  the library YAML schema; no validation is attached. `taxonomy` is also
  carried through to the resolved `Library` class.

- **`version` field on library YAML** - `LibrarySchema` (standard, not
  hybrid-specific) gains an optional top-level `version` string, for
  tracking the version of a library.
- **Hybrid studies (`gems_craft_hybrid`)** - new package for reading and
  writing GEMS studies extended with fields used to interoperate with
  Antares Simulator. Hybrid studies cannot be simulated by GemsPy.
  - `HybridLibrarySchema` / `HybridPortTypeSchema` add `area-connection` and
    `thermal-capacity-connection` per port-type.
  - `HybridSystemSchema` adds `area-connections` and
    `thermal-capacity-connections`. `AreaConnectionsSchema` moved from the
    standard `SystemSchema` into `HybridSystemSchema` — it was parsed but
    never consumed by the standard resolve/solve pipeline.
  - `gems_craft.model.parsing.parse_yaml_library` and
    `gems_craft.study.parsing.load_input_system` /
    `parse_yaml_system` now accept an optional `schema` parameter to
    validate against a subclass (e.g. the hybrid schemas above); new
    `write_yaml_library` / `write_yaml_system` functions support the
    corresponding round-trip.

### Changed

- **Package split** - the monolithic `gems` package is split into `gems_craft`
  and `gems_runner`.
  - `gems_craft` holds the solver-independent domain model and I/O: `expression`
    (AST, parsing, linearity/indexing analysis), `model`, `optim_config`,
    `study` (`System`, `Component`, `Study`, data, YAML parsing/resolution),
    `utils`, `libs`. Its dependencies are `numpy`, `pandas`, `PyYAML`,
    `pydantic`, `anytree`, `antlr4-python3-runtime` - no solver required.
  - `gems_runner` holds solve-time execution: `expression.evaluate`,
    `session`, `simulation`, `study.runner`, `main` (the `gemspy` CLI). It
    depends on `gems_craft` plus `linopy`, `xarray`, `highspy`.
  - All `gems.*` imports must be updated to `gems_craft.*` or `gems_runner.*`
    accordingly; see the module lists above. The `gemspy` console script now
    points at `gems_runner.main.main:main_cli`.

### Fixed
- Comparison operators (`>=`, `<=`, `=`) in extra-output expressions no longer raise
  `NotImplementedError` at post-solve evaluation; they now evaluate to a 0/1 indicator
  (e.g. `dual(balance) >= unsupplied_cost - 5`).
- Extra-output `minimum()`/`maximum()` no longer break when several models coexist
  in the same problem: solution and constraint-dual arrays are now filtered back
  down to each model's own components before evaluation, instead of keeping the
  NaN-padded entries introduced by linopy's outer join across models.

---

## [0.1.2] - 2026-06-11

### Added
- **Properties in Models and Components** - models in library YAML files may declare an optional `properties` list (entries with an `id`). Components in system YAML files carry optional `properties`.
- **Taxonomy** - new `gems.model.taxonomy` module to represent Taxonomy, i.e. a classification of GEMS models.  Optional `taxonomy-category` on models in library YAML files, exposed as `ModelSchema.taxonomy_category`.
- Math operators `abs` and `round` in the GEMS expression language.
  - Can be applied to parameters and literals in constraints, bounds, and objective contributions (degree-0 context).
  - Can be applied to any expression in extra-outputs (post-solve evaluation), including decision variables.
  - Use `.abs()` and `.round()` methods on expression objects, or `abs(expr)` and `round(expr)` in parsed expression strings.
- **`dual(constraint_name)`** and **`reduced_cost(variable_name)`** operators in
  the expression language, usable in `extra-outputs`.  Both are validated at
  model-build time; using them inside constraints or objective contributions
  raises a `ValueError`.
- **Xpress** (≥ 9.8) and **Gurobi** (≥ 10.0) solver support alongside HiGHS.
  Reduced costs use each solver's native API (`getLpSol` / `getAttr("RC")` /
  `col_dual`) since linopy has no unified reduced-cost interface.
- New `solvers` optional dependency group (`uv sync --group solvers`) for
  running solver-specific tests with a licence; CI now installs it.

### Fixed

- Pre-commit `black` hook no longer passes redundant `--config pyproject.toml`.
- Pre-commit `isort` hook simplified to `--profile black` (removed
  `--filter-files` which conflicted with pre-commit's own file filtering).


### Changed
- Modernized README design: new layout, GEMS favicon, quick-link navigation, and `uv` install instructions.

---

## [0.1.1] - 2026-05-29

### Scenario-scope playlist (replaces `nb-scenarios`)

The `scenario-scope` section of `optim-config.yml` now supports a full
playlist mechanism.  The old `nb-scenarios` integer key is removed and raises
a validation error if still present.

Scenario indices are **0-based** throughout, consistent with the
`modeler-scenariobuilder.dat` convention.

**Inline form** — specify scenarios with integers, string-integers, and
inclusive `"a-b"` range strings:

~~~ yaml
scenario-scope:
  include:
    - "0-49"
    - 74
    - "89-99"
  exclude:
    - 9
    - 14
~~~

**Playlist-file form** — point to a flat JSON array of 0-based integers,
useful for machine-generated playlists:

~~~ yaml
scenario-scope:
  playlist-file: mc_playlist.json
~~~

Other changes:

- `exclude` is now compatible with both `include` and `playlist-file`.
  Use it to subtract a few scenarios at run time without modifying the
  playlist file.
- `validate_optim_config()` now accepts an optional `scenario_builder`
  argument and cross-checks all playlist indices against every scenario group,
  raising a `ValueError` for out-of-bounds indices.
- The playlist is resolved and cached exactly once at `load_optim_config()`
  time; I/O and format errors surface immediately as `ValueError`.
- Boolean values (`true`/`false`) are explicitly rejected in both inline
  lists and JSON playlist files.

---

## [0.1.0] - 2026-04-30

### Study folder structure

Studies are now loaded from a conventional directory layout via `load_study(study_dir)`:

```
<study>/
  input/
    system.yml                          # component topology and connections
    model-libraries/*.yml               # model library files
    data-series/                        # time-series parameter files (TSV)
    data-series/modeler-scenariobuilder.dat   # optional scenario mapping
```

The `Study` object (pairing a `System` with a `DataBase`) is the single input to `SimulationSession`.

### Optimization configuration (`optim-config.yml`)

A new `optim-config.yml` file controls all aspects of a simulation run:

- **`resolution.mode`** — four strategies: `frontal`, `sequential-subproblems`, `parallel-subproblems`, `benders-decomposition`
- **`resolution.block_length` / `block_overlap`** — time-window size and overlap for sequential/parallel modes
- **`time_scope`** — `first_time_step` / `last_time_step`
- **`scenario_scope.nb_scenarios`** — number of Monte-Carlo scenarios to run (replaced by the playlist mechanism in a later release)
- **`solver_options`** — solver name (default: HiGHS), log verbosity, and free-form solver parameters
- **`models[].model_decomposition`** — per-model assignment of variables, constraints, and objective contributions to `master`, `subproblems`, or `master-and-subproblems` (used for Benders decomposition)
- **`models[].out_of_bounds_processing`** — per-constraint handling of time indices that fall outside the horizon (`cyclic` or `drop`)

### Scenario builder

`modeler-scenariobuilder.dat` maps Monte-Carlo scenario indices to data-series column indices on a per-scenario-group basis, allowing different components to draw from different stochastic draws.

### Vectorized solver

The internal optimizer was migrated from a scalar OR-Tools pipeline to a fully vectorized [linopy](https://github.com/PyPSA/linopy) / xarray pipeline. All constraints for all components, time steps, and scenarios are now built in a single pass and solved in one call — significantly reducing build time for large horizons.

### Removed
- OR-Tools dependency.

---

## [0.0.6] - 2025

### Added
- Math operators `floor`, `ceil`, `min`, and `max` in the GemsPy expression language, with `max`/`min` accepting a variadic argument list (`argList` grammar rule).
- Support for complex variable bounds expressions: operator expansion now runs before bounds evaluation, enabling expressions such as `min(p_max_cluster, min_gen_mod * unit_count * p_max_unit)`.
- `visitTimeShiftExpr` and `visitTimeIndexExpr` in the expression visitor interface.
- `AGENTS.md` and agent guidance documentation.
- Status and quality badges in README.

### Fixed
- O(T²) list-copy performance bug in `CopyVisitor.addition` (now O(T)).
- Pandas and Pydantic deprecation warnings resolved.
- `floor`/`ceil`/`max`/`min` visitor implementations in `LinearExpressionBuilder`.
- Degree of `floor`/`ceil`/`max`/`min` returns `inf` for non-constant operands.

---

## [0.0.5] - 2025

### Added
- `load_input_system`: load and validate an input system into memory from a file path.

---

## [0.0.4] - 2025

### Removed
- PyPSA → GEMS converter and related files (out of scope).

---

## [0.0.3] - 2025

### Changed
- Version naming aligned; package prepared for PyPI upload.
- README revised to consistently use GEMS / GemsPy naming.

---

## [0.0.2] - 2025

### Changed
- Initial PyPI preparation: project metadata, classifiers, and packaging configuration.

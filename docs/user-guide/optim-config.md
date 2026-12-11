# Optimisation configuration

The optimisation configuration controls the time scope, scenario scope, solver
options, and resolution strategy used when running a study.

## File location

By convention the file lives at:

```
my_study/
└── input/
    └── optim-config.yml   ← read automatically by run_study() / load_optim_config()
```

When the file is absent, `run_study()` and `SimulationSession` use the defaults
described below.

---

## Full annotated example

~~~ yaml
# Time range (0-based indices, inclusive on both ends)
time-scope:
  first-time-step: 0
  last-time-step: 8759   # 8760 hourly timesteps → one year

# Monte-Carlo scenarios to simulate (0-based, inline form)
scenario-scope:
  include:
    - "0-9"   # scenarios 0 through 9 (10 scenarios)

# Solver settings
solver-options:
  name: highs            # highs (default), xpress, or gurobi
  logs: false            # set to true to print solver output
  parameters: "threads=4 time_limit=300"  # space-separated key=value pairs passed to the solver

# Resolution strategy
resolution:
  mode: sequential-subproblems   # see section below
  block-length: 168               # one week (in timesteps)
  block-overlap: 24               # consecutive blocks share one day
  carry-over-length: 24           # optional; omitted → defaults to block-overlap

# Per-model configuration (optional)
models:
  - id: storage
    out-of-bounds-processing:
      constraints:
        - id: soc_balance
          mode: cyclic   # wrap time index at horizon boundaries

  - id: thermal
    heuristics:                          # see section below
      - id: accurate
        inputs:
          - heuristic-element: num_units_on_opt
            id: num_units_on
            type: variable-solution
          - heuristic-element: num_units_max
            id: num_units_on
            type: variable-upper-bound
          - heuristic-element: min_up_duration
            id: min_up_duration
            type: parameter
          - heuristic-element: min_down_duration
            id: min_down_duration
            type: parameter
        outputs:
          - heuristic-element: minimum_num_units_on
            id: num_units_on
            type: variable-lower-bound
~~~

---

## `time-scope`

| Key | Type | Default | Description |
|---|---|---|---|
| `first-time-step` | int | `0` | First timestep index (0-based, inclusive) |
| `last-time-step` | int | `0` | Last timestep index (0-based, inclusive) |

The total number of timesteps solved is `last-time-step − first-time-step + 1`.
`first-time-step` must not be greater than `last-time-step`; such a
configuration is rejected when `optim-config.yml` is loaded.

---

## `scenario-scope`

Selects which Monte-Carlo scenarios to simulate.  Indices are **0-based**,
consistent with the `modeler-scenariobuilder.dat` file convention.

The base scenario set is defined inline with `include`. `exclude` is optional
and removes scenarios from the included set.

### Inline form (`include` / `exclude`)

Specify scenarios directly in the YAML using individual integers, string
integers, and inclusive `"a-b"` range strings.

| Key | Type | Default | Description |
|---|---|---|---|
| `include` | list | — | Scenarios to run (required in inline form) |
| `exclude` | list | — | Scenarios to remove from the base set (optional) |

Each entry in `include` or `exclude` may be:

- An integer: `5` → scenario 5
- A string integer: `"5"` → scenario 5 (identical to `5`)
- A range: `"0-9"` → scenarios 0 through 9 inclusive (10 scenarios)

**Examples:**

~~~ yaml
# Run a single scenario
scenario-scope:
  include:
    - 0

# Run scenarios 0 to 99
scenario-scope:
  include:
    - "0-99"

# Run scenarios 0–19 and 49–59, but skip 9 and 14
scenario-scope:
  include:
    - "0-19"
    - "49-59"
  exclude:
    - 9
    - 14
~~~

**Rules:**

- All indices must be ≥ 0.
- Overlapping entries in `include` are deduplicated automatically.
- Excludes that do not appear in the base set produce a warning and have no effect.
- Output is always sorted in ascending order.
- `exclude` cannot be used without `include`.
- A scope that selects no scenario (e.g. everything excluded) is rejected
  before anything is solved.

**Default behaviour** (no `scenario-scope` key at all, or an empty block):
runs scenario 0 only.

### ScenarioBuilder cross-validation

If a [scenario builder](scenario-builder.md) file is present,
`validate_optim_config()` checks that every selected scenario index is defined
for every scenario group. Out-of-bounds indices raise a `ValueError` listing
the affected groups.

---

## `solver-options`

| Key | Type | Default | Description |
|---|---|---|---|
| `name` | str | `"highs"` | Solver name: `"highs"` (default), `"xpress"`, or `"gurobi"` |
| `logs` | bool | `false` | Print solver output to stdout |
| `parameters` | str | `""` | Space-separated `key=value` pairs forwarded as solver options |

> **Note** — Xpress (≥ 9.8) and Gurobi (≥ 10.0) require their respective Python
> packages and a valid licence.

`logs` is translated into the solver's own output option: `output_flag` for
HiGHS, `OutputFlag` for Gurobi and `outputlog` for Xpress. The same option set
explicitly in `parameters` takes precedence. HiGHS always prints its one-line
`Running HiGHS ...` banner when the solver starts, even with `logs: false`.

---

## `resolution`

The `resolution` block selects how the time horizon is decomposed into
optimisation subproblems.

| Key | Type | Default | Description |
|---|---|---|---|
| `mode` | str | `"frontal"` | Resolution strategy (see below) |
| `block-length` | int | — | Timesteps per window; required for windowed modes, optional in `benders-decomposition` |
| `split-by` | list | `[]` | `benders-decomposition` only (rejected in other modes): extra axes along which subproblems are split |
| `block-overlap` | int | `0` | Sequential mode only (rejected in other modes): shared timesteps between consecutive blocks; must satisfy `0 <= block-overlap < block-length` |
| `carry-over-length` | int | `block-overlap` | Sequential mode only (rejected in other modes): how many of the shared timesteps are pinned to the previous block's values; must satisfy `0 <= carry-over-length <= block-overlap` |

### `frontal` (default)

The entire time horizon is solved as a single LP.

~~~ yaml
resolution:
  mode: frontal
~~~

**When to use**: Small to medium horizons where the full problem fits in memory.
Produces globally optimal results.

### `sequential-subproblems`

The horizon is split into windows of `block-length` timesteps, each starting
`block-length - block-overlap` timesteps after the previous one.  Blocks are
solved **one after the other**; the state of inter-block dynamics (e.g. storage
level) is carried over from one block to the next by pinning the leading
timesteps of each block to the values the previous block already computed.

~~~ yaml
resolution:
  mode: sequential-subproblems
  block-length: 168       # one week
  block-overlap: 24       # one day shared between consecutive blocks
  carry-over-length: 24   # optional; omitted → defaults to block-overlap (full pin)
                          # 0 is legal and explicit: overlap solved twice, no stitching
~~~

Three parameters shape the stitching between consecutive blocks.  Illustrative
example with `block-length: 10`, `block-overlap: 4`, `carry-over-length: 3`
(a partial pin, so all three parameters are visible at once):

~~~ text
abs t     0   1   2   3   4   5   6   7   8   9   10  11  12  13  14  15
Block N   0   1   2   3   4   5   6   7   8   9
          └──────────────────────────────────────┘
                     block-length = 10

Block N+1                         0   1   2   3   4   5   6   7   8   9
                                  └──────────────────────────────────────┘
                                             block-length = 10

                                  |------------|  overlap = 4  (t=6..9: solved by BOTH blocks)
                                  |========|  carry-over = 3  (t=6..8: PINNED to block N's value)
                                              ^  t=9: still shared, but free in N+1 (re-optimized)
~~~

Reading it:

- **`block-length`** — width of each block's own window (10 for both here).
- **`block-overlap`** — how far block *N+1*'s start reaches back into block
  *N*'s window (4 → t=6..9 exist in both solves).  The overlap gives block
  *N+1* real historical values for lag-dependent constraints (e.g. a storage
  balance using `soc[t-1]`, or min up/down durations spanning several hours).
- **`carry-over-length`** — how many of those *shared* leading timesteps of
  block *N+1* get hard-pinned (`var[t] == value from block N`) to block *N*'s
  already-solved values, counted from the earliest shared timestep (t=6), not
  from t=9.  Here `carry-over-length: 3 < overlap: 4`, so t=6,7,8 are frozen
  but t=9 is left free — an MPC-style partial pin where the optimizer may
  revise the tail of the overlap with more lookback context.

Defaults and special values:

- **Omitted** `carry-over-length` resolves to `block-overlap`: the whole
  overlap zone is pinned.  This is the right default when the overlap exists
  to provide history for lag-dependent constraints without re-litigating
  decisions the previous block already made.
- **Explicit `carry-over-length: 0`** is legal and distinct from omitting the
  field: blocks overlap for lag-constraint history, but no timestep is pinned
  — block *N+1* re-solves the whole overlap window independently.
- Validation requires `0 <= carry-over-length <= block-overlap` (and
  `0 <= block-overlap < block-length`), with no special case at
  `block-overlap: 0`.

Overlapping timesteps appear once per block in the simulation table, tagged
with the `block` column — nothing is lost or silently merged.  Downstream
tooling decides which block's version of a shared timestep is authoritative;
`carry-over-length` only controls how much two consecutive blocks may
*disagree* on that shared window.

**What the carry-over pins.**  The mechanism is plain *variable fixing*: for
block *N+1*, every time-dependent variable whose block-relative timestep falls
in `[0, carry-over-length[` is fixed to the value block *N* computed for the
**same absolute timestep**.  Two consequences are worth spelling out:

- It is **not** an initial-condition mechanism.  Block *N+1*'s problem is not
  given the value of the timestep *preceding* its window, so a `t-1` time-shift
  operator at the block's first timestep still resolves against that block's own
  border condition (cyclic by default) rather than reaching into block *N*.
- It applies to **all** time-dependent variables of all models, not only
  state-like ones such as a storage level.  Finer, per-model granularity can be
  added later if a use case needs it.

**Time-independent** variables (`structure.time = False`, e.g. an investment
capacity) are never carried over — nothing links their values across blocks, so
each block sizes them independently.  Sequential mode is therefore not suited to
investment problems; use `frontal` or `benders-decomposition` for those.



### `parallel-subproblems`

The horizon is split into independent windows of `block-length` timesteps.
Blocks are solved **independently** (no carry-over state between them).

~~~ yaml
resolution:
  mode: parallel-subproblems
  block-length: 168
~~~



### `benders-decomposition`

A Benders decomposition is applied via AntaresXpansion.  Investment decisions
are placed in a master problem (see [`model-decomposition`](#model-decomposition));
operational decisions are split into independent subproblems.

~~~ yaml
resolution:
  mode: benders-decomposition
  block-length: 168        # optional: also split the horizon into weekly blocks
  split-by:                # optional: also split along these axes
    - set: year            # one subproblem per element of global set 'year'
    - property: region     # one subproblem per value of component property 'region'
~~~

One subproblem is built per combination of:

| Axis | Split when | Values |
|---|---|---|
| scenario | always | each scenario of `scenario-scope` |
| time | `block-length` is set | each block of `block-length` timesteps |
| `set: <id>` | listed in `split-by` | each element of the global set `<id>` |
| `property: <p>` | listed in `split-by` | each value of property `<p>` among the components |

Time blocks are independent: `cyclic` and `drop`
([`out-of-bounds-processing`](#out-of-bounds-processing)) apply per block, as in
`parallel-subproblems`.  Information flows between subproblems only through
`master-and-subproblems` variables.

**Placement rules.**  Every `subproblems` element must depend on each split
axis: on the scenario, on time when `block-length` is set, and on each
`split-by` set.  A `property` axis adds no requirement, since each instance
belongs to one component.  GemsPy raises an error, at config validation or
when building the problems, when:

- a `split-by` set is not a global set of the system, or a component with
  `subproblems` elements lacks a `split-by` property;
- a `subproblems` variable does not depend on a split axis;
- a `subproblems` constraint does not depend on a split axis, or reads a
  `subproblems` variable of another subproblem (e.g. through a port to a
  component of another region): place the variable in
  `master-and-subproblems`;
- a `subproblems` objective contribution reads a `master-and-subproblems`
  variable: place the contribution in `master`.

All errors are reported together.

**Output files.**  `SimulationSession` writes in the output directory one MPS
per problem — `master.mps` and `subproblem-s<scenario>[-b<block>][-<set><element>][-<property><value>].mps`
(e.g. `subproblem-s3-b12-year2030-regionfr.mps`) — and `structure.txt`, which
lists each coupling variable once per problem using it, with its MPS column
index:

~~~ text
                  master            continuous_generator_candidate.p_max        0
        subproblem-s0-b0            continuous_generator_candidate.p_max        3
~~~

A coupling variable is named `<component>.<variable>[t=<t>,s=<s>,<set>=<element>]`,
with `t` the absolute timestep and without the dimensions it does not have.
Xpansion's `benders` then solves the decomposition from these files.

---

## `models` — per-model configuration

The optional `models` list lets you override behaviour for specific models.

### `out-of-bounds-processing`

When a constraint reads a time step outside the block, through a time shift, a
time index or a time sum (e.g. `x[t-1]` at `t = 0`), two strategies are
available:

| Mode | Behaviour |
|---|---|
| `cyclic` (default) | Wrap around: time steps are taken modulo `block-length` |
| `drop` | Skip the constraint where it reads a variable, parameter or port field out of the block |

~~~ yaml
models:
  - id: storage
    out-of-bounds-processing:
      constraints:
        - id: soc_balance
          mode: drop   # do not enforce at t=0 where previous state is unknown
~~~

In `drop` mode, the constraint is skipped for a component, time step and
scenario as soon as it reads a **variable**, a **parameter** or a **port field**
at a time step outside the block, whether through a time shift, a time index or
a time sum, in its expression or in its `lower-bound` and `upper-bound`. Shift
amounts, time indices and sum bounds are time-independent: they may vary per
component and scenario only.
Nothing wraps around the block in `drop` mode.

Examples, in a block of 168 time steps (`t` from 0 to 167):

| Expression | Skipped |
|---|---|
| `x[t-1]`, `sum(t-1 .. t, x)` | at `t = 0` |
| `p[t-1]`, `(sum_connections(p.f))[t-1]` | at `t = 0` |
| `x[t + k]`, `x[t - lag]` | where `t + k` or `t - lag` is out of the block, per component and scenario |
| `x[200]`, `sum(-1 .. 1, x)` | at every time step |
| `x[d]` | at every time step, for the components and scenarios where `d` is out of the block |
| `(x[t-1])[t+2]` | at `t = 167`: shifts add up, so it reads `x[t+1]` |
| `(x[t-1])[0]` | at every time step: it reads `x[-1]` |
| `sum(x[t-1])`, `expec(x[t + k])` | aggregations read every time step (or scenario): skipped as soon as one read is out of the block, so `sum(x[t-1])` is always skipped |

A time sum that is empty at a time step reads nothing there.

A constraint skipped for every component, time step and scenario logs a
warning.

**Limitation:** the definition of a port field (e.g. `p.f = x[t-1]`) is not
inspected, so a read of `x[-1]` there does not skip the constraint.

### `model-decomposition`

The `model-decomposition` block assigns individual model elements to the master
problem or subproblems when using Benders decomposition
(`resolution.mode: benders-decomposition`).  It is ignored for other resolution
modes.

Each element (variable, constraint, or objective contribution) can be placed in
one of three locations:

| Location | Description |
|---|---|
| `subproblems` (default) | Element lives in each operational subproblem |
| `master` | Element lives only in the investment master problem |
| `master-and-subproblems` | Variable is decided in the master problem and used in the subproblems (coupling variable) |

Elements not listed keep their default location (`subproblems`).

~~~ yaml
models:
  - id: my_lib.generator_with_invest
    model-decomposition:
      variables:
        - id: nb_units
          location: master
        - id: p_max
          location: master-and-subproblems
        # unlisted variables default to subproblems
      constraints:
        - id: p_max_nb_units_relation
          location: master
      objective-contributions:
        - id: invest_objective
          location: master
        - id: operational_objective
          location: subproblems
~~~

!!! note
    Master constraints and objective contributions may only reference
    variables whose location is `master` or `master-and-subproblems`.  Master
    variables may depend on time.  GemsPy validates these rules at config-load
    time and raises an error for any violation; see
    [`benders-decomposition`](#benders-decomposition) for the subproblem rules.

### `heuristics` — integer strategy and thermal heuristics

A component's `integer-strategy` controls how its model's integer/binary
variables are built:

| `id` | Effect |
|---|---|
| `exact` (default) | Keep integer/binary types (MILP) |
| `relaxed` | Relax to continuous |
| `heuristic` | Relax to continuous, then refine with `heuristic-id` after a first solve |

~~~ yaml
components:
  - id: G1
    model: my_lib.thermal
    integer-strategy:
      id: heuristic
      heuristic-id: fast   # must match a heuristics entry declared below
                            # for model "my_lib.thermal"
~~~

Each heuristic's inputs/outputs are bound to the model's own parameters and
variables via `models[].heuristics`:

| Key | Type | Default | Description |
|---|---|---|---|
| `id` | str | — | Heuristic to run: `fast` or `accurate` |
| `inputs` | list | `[]` | Model elements fed into the heuristic |
| `outputs` | list | `[]` | Model elements the heuristic result is written to |

Each `inputs`/`outputs` entry binds a fixed `heuristic-element` name (see
table below) to one of the model's own parameter/variable ids:

| Key | Type | Description |
|---|---|---|
| `heuristic-element` | str | Fixed name the heuristic function expects |
| `id` | str | The model's own parameter or variable id |
| `type` | str | How the element is read/written |

| `type` | Meaning |
|---|---|
| `parameter` | Read the model's parameter value (inputs only) |
| `variable-solution` | Read the variable's solved value from the first solve (inputs only) |
| `variable-lower-bound` | Read/write the variable's lower bound |
| `variable-upper-bound` | Read/write the variable's upper bound |

`outputs` entries must use `variable-lower-bound` or `variable-upper-bound`.

~~~ yaml
models:
  - id: my_lib.thermal
    heuristics:
      - id: accurate
        inputs:
          - heuristic-element: num_units_on_opt
            id: num_units_on
            type: variable-solution
          - heuristic-element: num_units_max
            id: num_units_on
            type: variable-upper-bound
          - heuristic-element: min_up_duration
            id: min_up_duration
            type: parameter
          - heuristic-element: min_down_duration
            id: min_down_duration
            type: parameter
        outputs:
          - heuristic-element: minimum_num_units_on
            id: num_units_on
            type: variable-lower-bound
~~~

!!! note
    The `heuristic` strategy triggers an automatic second solve in
    `SimulationSession` and is incompatible with `resolution.mode:
    benders-decomposition`. `validate_optim_config()` checks both the
    `heuristic-id` ↔ `heuristics` consistency and that every bound `id` exists
    on the model with the expected time-dependence.

#### Available heuristics

Two heuristics are available. Both derive, from the first solve, a commitment
of the thermal units that respects the minimum up and down durations. Each one
expects a fixed set of `heuristic-element` names, listed below; `inputs` and
`outputs` must list exactly these elements.

**`accurate`** computes the minimum number of units on at each time step by
solving a small linear problem: it starts from the solved number of units on,
rounded up, and enforces the minimum up and down durations.

| Element | Direction | Time-dependent | Meaning |
|---|---|---|---|
| `num_units_on_opt` | input | Yes | Number of units on in the first solve |
| `num_units_max` | input | Either | Maximum number of units on |
| `min_up_duration` | input | No | Minimum up duration, in time steps |
| `min_down_duration` | input | No | Minimum down duration, in time steps |
| `minimum_num_units_on` | output | Yes | Minimum number of units on |

**`fast`** computes the number of units needed at each time step from the
solved generation and the maximum generation of one unit. It groups the time
steps into windows as long as the longer of the minimum up and down durations,
and keeps each window's largest number of units. The minimum and maximum
generation are that number of units times the minimum and maximum generation
of one unit, capped by the maximum generation of the cluster.

| Element | Direction | Time-dependent | Meaning |
|---|---|---|---|
| `generation_power` | input | Yes | Generation in the first solve |
| `cluster_max_generation` | input | Either | Maximum generation of the cluster |
| `min_power_per_unit` | input | No | Minimum generation of one unit |
| `max_power_per_unit` | input | No | Maximum generation of one unit |
| `min_up_duration` | input | No | Minimum up duration, in time steps |
| `min_down_duration` | input | No | Minimum down duration, in time steps |
| `minimum_generation_power` | output | Yes | Minimum generation |
| `maximum_generation_power` | output | Yes | Maximum generation |

"Either" accepts a time-dependent or a constant element.

---

## Python API

You can load, inspect, and build the config programmatically:

~~~ python
from pathlib import Path
from gems_craft.optim_config import (
    load_optim_config,
    OptimConfig,
    ResolutionConfig,
    ResolutionMode,
    TimeScopeConfig,
    ScenarioScopeConfig,
    SolverOptionsConfig,
)

# Load from file (returns None if the file does not exist)
config = load_optim_config(Path("my_study/input/optim-config.yml"))

# Build programmatically — inline form (scenarios 0–9)
config = OptimConfig(
    time_scope=TimeScopeConfig(first_time_step=0, last_time_step=8759),
    scenario_scope=ScenarioScopeConfig(include=["0-9"]),
    solver_options=SolverOptionsConfig(name="highs", logs=False),
    resolution=ResolutionConfig(
        mode=ResolutionMode.SEQUENTIAL_SUBPROBLEMS,
        block_length=168,
    ),
)

# Pass to SimulationSession
from gems_runner.session import SimulationSession
from gems_craft.study.folder import load_study

study = load_study(Path("my_study"))
session = SimulationSession(study=study, optim_config=config)
results = session.run()
~~~

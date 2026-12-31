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
    # carry-over: see section below (sequential mode; beware with heuristics)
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

It also checks that every selected scenario has a time series in the data of
each scenario-dependent parameter, with or without a scenario builder. A
missing time series raises a `ValueError` naming the component, the parameter,
the scenarios and the data-series file.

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
| `block-length` | int | — | Timesteps per window; required for windowed modes |
| `block-overlap` | int | `0` | Sequential mode only (rejected in other modes): shared timesteps between consecutive blocks; must satisfy `0 <= block-overlap < block-length` |
| `carry-over-length` | int | `block-overlap` | Sequential mode only (rejected in other modes): how many of the shared timesteps are pinned to the previous block's values, for every variable not listed in [`models[].carry-over`](#carry-over-per-variable-carry-over-lengths); must satisfy `0 <= carry-over-length <= block-overlap`; required with `block-schedule`, where the bound is the schedule's smallest overlap |
| `block-schedule` | mapping | — | Sequential mode only (rejected in other modes), instead of `block-overlap`: blocks start at given timesteps of a repeating period; see [Uneven blocks](#uneven-blocks-block-schedule) |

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
The last block is cut at `last-time-step`, and it is the first block that
reaches it: a block holding no timestep the previous blocks have not already
solved is skipped.  So every timestep of the time scope is solved, a time scope
of a single timestep is one block, and with `block-overlap: 0` the last
timestep can be a block of its own.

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

Variables listed in [`models[].carry-over`](#carry-over-per-variable-carry-over-lengths)
use their own length instead of `carry-over-length`.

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
  state-like ones such as a storage level.
  [`models[].carry-over`](#carry-over-per-variable-carry-over-lengths) sets
  another length for chosen variables of a model, per component.

**Time-independent** variables (`structure.time = False`, e.g. an investment
capacity) are never carried over — nothing links their values across blocks, so
each block sizes them independently.  Sequential mode is therefore not suited to
investment problems; use `frontal` or `benders-decomposition` for those.

#### Uneven blocks: `block-schedule`

With `block-overlap`, blocks are evenly spaced. `block-schedule` starts them
at chosen timesteps of a pattern that repeats, for example a series of
auctions spread unevenly over the day:

~~~ yaml
resolution:
  mode: sequential-subproblems
  block-length: 36
  block-schedule:
    period: 24                 # the pattern repeats every 24 timesteps
    starts: [10, 12, 15, 22]   # first timestep of each block within a period
  carry-over-length: 4         # required with a schedule
~~~

| Key | Type | Description |
|---|---|---|
| `period` | int ≥ 1 | Number of timesteps after which the pattern repeats |
| `starts` | list of int in `[0, period)` | First timestep of each block within a period, strictly increasing |

- **Where blocks start.** A block starts at every absolute timestep `t`
  (counted from 0, not from `first-time-step`) with `t mod period` in
  `starts`, so changing `time-scope` does not move the blocks. The first block
  is the one with the latest start `<= first-time-step`, cut to begin at
  `first-time-step`: it can be shorter than `block-length`. The last block is
  cut at `last-time-step`, as without a schedule. Over `time-scope` 0..8759,
  the example gives `[0..33]` (the 22h block of the day before, cut),
  `[10..45]`, `[12..47]`, `[15..50]`, `[22..57]`, `[34..69]`, …
- **Overlap.** Each block shares with the previous one `block-length` minus
  the gap between their starts: 24, 34, 33, 29, 24, … in the example. The
  smallest overlap is `block-length` minus the largest gap between consecutive
  starts, from the last start to the first one of the next period included:
  `36 - 12 = 24`. It does not depend on `time-scope`.
- **Carry-over.** Unchanged: the first `carry-over-length` timesteps of every
  block but the first are fixed to the previous block's values. The same
  length applies to every block, so it is required: fixing each block's whole
  overlap would leave the 12h block `[12..47]` only 46..47 to decide.

Validation rejects `block-schedule` together with `block-overlap` (even
`block-overlap: 0`), a gap between consecutive starts larger than
`block-length` (some timesteps would be in no block), and a
`carry-over-length` or a [`models[].carry-over`](#carry-over-per-variable-carry-over-lengths)
length larger than the smallest overlap. With several starts, the error names
the two that give the largest gap.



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
are placed in a master problem; operational subproblems are solved per scenario.

~~~ yaml
resolution:
  mode: benders-decomposition
~~~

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
In `drop` mode, nothing wraps around the block for that constraint. `drop` only
applies to the constraints it lists: objective contributions, extra outputs and
variable bounds always wrap around the block (time steps are taken modulo
`block-length`).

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

### `carry-over` — per-variable carry-over lengths

In `sequential-subproblems` mode, `resolution.carry-over-length` fixes the
same number of leading timesteps for every time-dependent variable. How much
history a block must not rewrite depends on the component, though: a thermal
cluster with 24-hour minimum up/down durations needs about 24 fixed timesteps,
a peaker about 1. `carry-over` sets, for chosen variables of a model, a length
that can differ between its components. Every length must fit in the overlap:
`block-overlap` must be at least the longest one, or, with a
[`block-schedule`](#uneven-blocks-block-schedule), its smallest overlap.

~~~ yaml
resolution:
  mode: sequential-subproblems
  block-length: 48
  block-overlap: 12
  carry-over-length: 2         # every variable not listed below

models:
  - id: antares_legacy_models.thermal
    carry-over:
      variables:
        - id: num_units_on
          length: max(min_up_duration, min_down_duration)
        - id: num_units_starting
          length: max(min_up_duration, min_down_duration)
        - id: num_units_stopping
          length: max(min_up_duration, min_down_duration)
        - id: num_units_failing
          length: max(min_up_duration, min_down_duration)
    out-of-bounds-processing:
      constraints:
        - {id: on_units_dynamics, mode: drop}
        - {id: min_up_duration_cst, mode: drop}
        - {id: min_down_duration_cst, mode: drop}
~~~

Here a cluster with 8-hour minimum durations has its four commitment variables
fixed over the first 8 timesteps of each block but the first, and a cluster
with 1-hour durations over the first timestep only. Every other variable, of
this model or another one, keeps `carry-over-length` (2). (The thermal model is
the one of `tests/e2e/functional/libs/thermal_variants_for_heuristic.yml`.)

The minimum up/down constraints read all four variables over the last
`min_up_duration` or `min_down_duration` timesteps, so all four are fixed:
fixing `num_units_on` alone would let the next block rewrite the others.
`drop` skips these constraints where their look-back leaves the block
(timesteps that are fixed anyway) instead of wrapping around to the block's
end; in the first block, this leaves the initial commitment free.

| Key | Type | Description |
|---|---|---|
| `id` | str | A time-dependent variable of the model (time-independent variables are never carried over) |
| `length` | int or str | Number of leading timesteps fixed: a non-negative integer, or an expression |

- **An expression** reads the model's parameters declared `time-dependent:
  false`, evaluated per component. It may only use numbers, parameters,
  `+ - * /`, parentheses, `max`, `min`, `floor`, `ceil`, `round` and `abs`: no
  variable, port field, time or scenario operator. Parameters may be
  scenario-dependent: sequential mode solves one scenario at a time, so the
  length is evaluated per scenario. `round` rounds half to even (`round(2.5)`
  is 2), as everywhere else in GemsPy; a result within `1e-9` of an integer
  counts as that integer (`(0.1 + 0.2) * 10` is 3).
- **Unlisted variables** keep `resolution.carry-over-length`. To leave a
  variable free, list it with `length: 0`.
- **What is fixed**, and how `t-1` behaves at a block's first timestep, is as in
  [`sequential-subproblems`](#sequential-subproblems).

Integer lengths are checked when `optim-config.yml` is loaded, and expressions
when the run starts (`validate_optim_config()`). Before the first block is
solved, every length is evaluated for every component and scenario: it must be
a finite integer in `[0, block-overlap]` (with a `block-schedule`, up to its
smallest overlap). A value that is not finite anywhere
in the expression (e.g. `min(3, x / 0)`) is an error. Errors name the model, the
variables, the component and, if the length depends on it, the scenario; the
first 20 are listed. A variable may be listed once per model, across all its
`models[]` entries; `carry-over` is rejected in other modes.

!!! warning
    `carry-over` does not change the thermal heuristics, which are computed per
    block without knowledge of the fixed values: with `integer-strategy:
    heuristic`, longer lengths make it more likely that a heuristic bound
    contradicts a fixed value and makes a block infeasible (see
    [#340](https://github.com/AntaresSimulatorTeam/GemsPy/issues/340) and
    [#268](https://github.com/AntaresSimulatorTeam/GemsPy/issues/268)).

!!! note
    In this model, the upper bound of `num_units_failing` reads `[t-1]`: it
    still wraps around the block, since `out-of-bounds-processing` covers
    constraints only.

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
    Master variables must be time-independent.  Master constraints and objective
    contributions may only reference variables whose location is `master` or
    `master-and-subproblems`.  GemsPy validates these rules at config-load time
    and raises an error for any violation.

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

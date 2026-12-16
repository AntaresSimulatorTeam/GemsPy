# AST resolution: from expressions to linopy

This page explains how GemsPy turns the expressions of a model (constraints,
bounds, objective contributions, port field definitions, extra outputs) into
linopy expressions and xarray arrays, and which fast paths keep the build fast.
It is written for contributors who change the expression language or the
problem builder.

## Overview

An expression goes through four stages. Only the last two read the data.

```mermaid
flowchart LR
    S["expression string<br/>(YAML or Python)"]
    A["AST<br/>frozen dataclasses"]
    C["checked AST"]
    L["linopy expression<br/>[component, time, scenario, *sets]"]
    S -- "parse_expression" --> A
    A -- "Model.__post_init__<br/>checks on the declared structure" --> C
    C -- "VectorizedLinearExprBuilder<br/>(reads the data)" --> L
    subgraph nodata ["no data"]
        S
        A
        C
    end
```

The key design choice is that **an expression is visited once per model, not
once per component, time step or scenario**. Every leaf resolves to an array
that covers all the components of the model, the time steps of the block, the
scenarios and the custom sets at once. Every operator is then an xarray or
linopy operation on whole arrays.

```
 one visit per model                      not one per instance

 x ─► ┌───────────────────────┐            x[c1, t0, s0] ─► ...
      │ component × time ×    │            x[c1, t1, s0] ─► ...
      │ scenario × sets       │            x[c2, t0, s0] ─► ...
      └───────────────────────┘            ...
```

## The AST

`parse_expression` (`gems_craft/expression/parsing/parse_expression.py`) runs
the ANTLR parser generated from `grammar/Expr.g4`, then
`ExpressionNodeBuilderVisitor` converts the parse tree into nodes of
`gems_craft/expression/expression.py`. The nodes are frozen dataclasses; the
same nodes can be built from Python with the methods of `ExpressionNode`
(`shift`, `eval`, `time_sum`, `set_index`, `sum_over`, `expec`, ...).

The tree of `p_max * u[t-1] - sum(t-d .. t, x)`, with the dims each node
evaluates to (`p_max` and `d` are constant parameters, `u` and `x` depend on
time and scenario):

```mermaid
flowchart TD
    add["AdditionNode<br/>[c, t, s]"]
    mul["MultiplicationNode<br/>[c, t, s]"]
    neg["NegationNode<br/>[c, t, s]"]
    pmax["ParameterNode p_max<br/>[c]"]
    shift["TimeShiftNode<br/>[c, t, s]"]
    u["VariableNode u<br/>[c, t, s]"]
    m1["NegationNode → LiteralNode 1<br/>amount: int -1"]
    tsum["TimeSumNode<br/>[c, t, s]"]
    x["VariableNode x<br/>[c, t, s]"]
    from["RelativeTimeNode<br/>offset: -d → [c]"]
    to["RelativeTimeNode<br/>offset: 0 → int"]
    add --> mul
    add --> neg
    mul --> pmax
    mul --> shift
    shift -- operand --> u
    shift -- time_shift --> m1
    neg --> tsum
    tsum -- operand --> x
    tsum -- from_time --> from
    tsum -- to_time --> to
```

`p_max` stays a `[c]` array until the multiplication broadcasts it against
`u[t-1]`. The amounts (`-1`, `-d`, `0`) never get a time dim.

The nodes that carry indices:

| Syntax | Node | Meaning |
|---|---|---|
| `x[t]` | `TimeShiftNode(x, 0)` | `x` at the current time step. Kept as a zero shift, so that the model check can require `x` to depend on time |
| `x[t-1]`, `x[t-d]` | `TimeShiftNode(x, amount)` | `x` at `t + amount` |
| `x[2]`, `x[d]` | `TimeEvalNode(x, amount)` | `x` at a fixed time step: the result no longer depends on time |
| `sum(t-2 .. t, x)` | `TimeSumNode(x, RelativeTimeNode(-2), RelativeTimeNode(0))` | sum over a window that moves with `t` |
| `sum(0 .. 2, x)`, `sum(0 .. t, x)` | `TimeSumNode` with a bound that is not a `RelativeTimeNode` | an absolute bound is a time step of the block |
| `sum(x)` | `AllTimeSumNode(x)` | sum over the whole block |
| `x[fuel]`, `x[fuel+1]`, `x[fuel=2]` | `SetIndexNode(x, "fuel", position, relative_shift)` | current, shifted or fixed element of a custom set |
| `sum_over(fuel, x)` | `SumOverNode(x, "fuel")` | sum over the elements of a set |
| `expec(x)` | `ScenarioOperatorNode(x, "Expectation")` | mean over the scenarios |
| `sum_connections(p.f)` | `PortFieldAggregatorNode(PortFieldNode(p, f))` | sum of a port field over the connections |

Several terms in one bracket are applied in a fixed order, the time term first,
then the set terms sorted by set id, so their order in the bracket does not
matter. Separate brackets are applied as written:

```
x[fuel=2, t-1]  ==  x[t-1, fuel=2]  ──►  SetIndexNode(fuel=2)
                                            └── TimeShiftNode(-1)
                                                  └── x

(x[fuel])[t+1]                      ──►  TimeShiftNode(+1)
                                            └── SetIndexNode(fuel)
                                                  └── x
```

A time shift, a time index, a time sum bound, a set position and a set shift
are written in the `time_amount` sub-grammar: numbers, parameters, scalar
functions, `+ - * / ^` and parentheses. The grammar already rejects variables,
port fields, time operators, sums and comparisons there.

## Checks at model creation

`Model.__post_init__` checks every expression of the model against the declared
structure of its parameters and variables, without any data:

- `_check_time_amounts`: a time shift, time index or time sum bound is
  time-independent (its parameters are declared `time-dependent: false`) and
  contains no variable, port field or time operator. A time shift, time index
  or bounded time sum applies to an expression that depends on time.
- `_check_set_amounts`: the position or shift of a set index does not depend on
  the indexed set.
- `_check_model_set_indexing`: a set index applies to an expression indexed by
  that set, a bound is not indexed by a set its owner is not indexed by, and a
  port field definition does not carry a local set across a port.

These checks use `TimeScenarioIndexingVisitor` (`gems_craft/expression/indexing.py`),
which computes the `IndexingStructure` (time, scenario, sets) of an expression:

| Node | Structure of the result |
|---|---|
| `x[t + a]` | the structure of `x`, plus the scenario dependency of `a` |
| `x[a]` | the structure of `x` without time, plus the dependency of `a` |
| `sum(t+a .. t+b, x)` | the structure of `x`, plus the scenario dependency of the bounds |
| `sum` with one absolute bound | depends on time, whatever `x` |
| `sum` with two absolute bounds, `sum(x)` | does not depend on time |
| `x[fuel=a]` | the structure of `x` without `fuel`, plus the dependency of `a` |
| `sum_over(fuel, x)` | the structure of `x` without `fuel` |
| `expec(x)` | the structure of `x` without scenario |

The checks matter for performance as much as for correctness. Because every
time amount is time-independent, its value is at most a `[component, scenario]`
array. The indexers built at evaluation time are therefore at most
`[component, time, scenario]`, never a `time × time` array:

```
 amount d                 indexer (t - d) mod T             never built
 [component]              [time, component]                 [time, time]

 c1 │ 1                    t:  0 1 2 3 4 5                  T × T entries
 c2 │ 2           ──►     c1 │ 5 0 1 2 3 4
                          c2 │ 4 5 0 1 2 3
```

The builder only needs to check the values (integers, no NaN), not the shapes.

Port fields are resolved only when the problem is built, so the structure of an
expression that contains one is not checked here (`UnresolvedPortFieldError`
defers the check).

## The arrays the builder works on

`_OptimizationProblemBuilder` (`gems_runner/simulation/optimization.py`)
prepares all the leaves before it visits any constraint:

```mermaid
flowchart LR
    P["1. parameter arrays<br/>_build_param_array"]
    V["2. linopy variables<br/>_add_variable_for_group"]
    PF["3. port arrays<br/>build_port_arrays"]
    CO["4. constraints and objective<br/>one builder per model"]
    CA["5. carry-over constraints<br/>(sequential mode)"]
    P --> V --> PF --> CO --> CA
    P -. "variable bounds read parameters" .-> V
```

1. **Parameters** (`_build_param_array`): one `xr.DataArray` per (model,
   parameter), with dims `component` plus only the dims of the parameter's
   declared structure (`time`, `scenario`, its sets). A constant parameter is
   a `[component]` array, so `cost * p_max` does not gain time or scenario dims.
   Set dims are padded with zeros to the largest instantiation among the
   components, and `set_sizes` stores each component's own size.
2. **Variables** (`_add_variable_for_group`): one linopy `Variable` per (model,
   variable), with the same dims. Padded set positions are masked.
3. **Port fields** (`build_port_arrays`): for the model that defines a field
   (the master), the definition is visited once. Each model connected to it
   (a slave) sums the definitions of the components it is connected to, with a
   **sparse gather** (`_sparse_gather`, see below). A definition that reads a
   variable absent from the current problem (decomposition) or that is not
   linear counts as 0.

Minimal dims and set padding, for a model with two components where `c1` has
three `fuel` elements and `c2` has two:

```
 p_max  [component]            cost  [component, fuel]       y  [component, fuel]  (variable)

 c1 │ 100                       fuel:  0   1   2              fuel:  0    1    2
 c2 │ 250                      c1 │  3   5   8               c1 │ y    y    y
                               c2 │  4   6   0 ◄─ padding     c2 │ y    y    ✗ ◄─ masked
                                                   (0)                         (no variable)
 set_sizes["fuel"]:  c1 │ 3   c2 │ 2
```

`_build_slave_port_array` groups the connections by (master model, master port
field). For each group, it visits the master definition, renames its
`component` dim to `component_master`, and gathers it instead of multiplying it
by a dense incidence matrix `[component, component_master]`. With two buses
(slaves) connected to three generators (masters), `bus1` to `g1` and `g2`, and
`bus2` to `g3`:

```
 dense product (not built)                 sparse gather

 A [component, component_master]           index [component, _rank]   valid
            g1  g2  g3                                 0    1
  bus1  │   1   1   0                       bus1  │   g1   g2           ✓  ✓
  bus2  │   0   0   1                       bus2  │   g3   -1           ✓  ✗ ◄─ padding

 size: slaves × masters                    size: slaves × (most masters of one slave)
```

- The index has one column (`_rank`) per master of the slave with the most
  connections, not one per master component. Masters are looked up by id in
  the definition's `component_master` index, so the component order does not
  matter. A connection listed twice appears twice in the index, and counts
  twice, as in the dense product.
- The definition is read with **one vectorized `isel`** on that index. For an
  `xr.DataArray`, the padding is set to 0 and the result summed over `_rank`.
- For a linopy expression, the `_rank` and `_term` dims are flattened into one
  `_term` dim (`_merge_rank_into_term`), so each master becomes extra terms of
  the slave's row. The padding becomes the label `-1` with a coefficient of 0,
  which linopy ignores, and the constants are summed over `_rank`.

```
 definition of g1, g2, g3                  sum_connections(p.f) at bus1, bus2
 _term:  0                                 _term:  0        1
  g1  │  1.0 × gen(g1)                      bus1  │  gen(g1)  gen(g2)
  g2  │  1.0 × gen(g2)          ──►         bus2  │  gen(g3)  ·        ◄─ label -1, coeff 0
  g3  │  1.0 × gen(g3)
```

The linopy contributions of all the master groups are then combined with a
**single `linopy.merge`** along `_term`; pairwise `+` would copy the
accumulated expression at each step. Constant contributions (`xr.DataArray`)
are summed apart and added once at the end. A slave with no connection gets
the scalar `0.0`.

Each array has the coordinates `time = 0 .. T-1` and `scenario = 0 .. S-1` of
the block, so xarray and linopy align operands by dimension name.

The visitors that work on these arrays:

```mermaid
classDiagram
    direction TB
    class ExpressionVisitor {
        <<abstract>>
        one method per node
    }
    class VectorizedBuilderBase {
        <<abstract>>
        every node, xarray semantics
        variable() abstract
    }
    class VectorizedLinearExprBuilder {
        pre-solve
        variable → linopy.Variable
    }
    class VectorizedExtraOutputBuilder {
        post-solve
        variable → solution array
    }
    class _TimeAmountEvaluator {
        time amounts in drop mode
        variable → error
    }
    class ShiftValidityVisitor {
        drop-mode mask
    }
    class TimeScenarioIndexingVisitor {
        IndexingStructure
    }
    class ExpressionVisitorOperations {
        <<abstract>>
        + - * / for free
    }
    class EvaluationVisitor {
        constants → float
    }
    ExpressionVisitor <|-- VectorizedBuilderBase
    VectorizedBuilderBase <|-- VectorizedLinearExprBuilder
    VectorizedBuilderBase <|-- VectorizedExtraOutputBuilder
    VectorizedBuilderBase <|-- _TimeAmountEvaluator
    ExpressionVisitor <|-- ShiftValidityVisitor
    ExpressionVisitor <|-- TimeScenarioIndexingVisitor
    ExpressionVisitor <|-- ExpressionVisitorOperations
    ExpressionVisitorOperations <|-- EvaluationVisitor
    ShiftValidityVisitor ..> _TimeAmountEvaluator : evaluates amounts with
```

| Class | File | Role |
|---|---|---|
| `VectorizedBuilderBase` | `vectorized_builder.py` | implements every node once, with xarray semantics; only `variable` is abstract |
| `VectorizedLinearExprBuilder` | `linearize.py` | pre-solve: variables are linopy `Variable`s; non-linear functions of variables raise |
| `VectorizedExtraOutputBuilder` | `extra_output.py` | post-solve: variables, duals, reduced costs and bounds are solution arrays; comparisons give 0/1 indicators |
| `_TimeAmountEvaluator` | `vectorized_builder.py` | evaluates time amounts for the drop mode; a variable raises |
| `ShiftValidityVisitor` | `vectorized_builder.py` | validity mask of a constraint in drop mode |
| `TimeScenarioIndexingVisitor` | `gems_craft/expression/indexing.py` | structure (time, scenario, sets) of an expression, for the model checks |
| `EvaluationVisitor` | `gems_runner/expression/evaluate.py` | evaluates constant expressions to a Python number |

The pre-solve and post-solve builders share all the operator code below, so
extra outputs get the same fast paths as constraints.

## Evaluating time and set amounts

Every amount (time shift, time index, time sum bound, set position, set shift)
goes through `VectorizedBuilderBase._int_value`:

```mermaid
flowchart TD
    A["amount node"] --> E{"_eval_int:<br/>EvaluationVisitor<br/>with an empty context"}
    E -- "constant" --> I["Python int<br/>(fast path, no data read)"]
    E -- "reads a parameter<br/>(KeyError / NotImplementedError)" --> D["_int_values:<br/>visit with the builder"]
    D --> K{"NaN, infinite or<br/>not an integer?"}
    K -- "yes" --> X["ValueError naming<br/>the model and the amount"]
    K -- "no" --> R["integer DataArray<br/>dims ⊆ {component, scenario}"]
```

1. **Constant fast path**: `_eval_int` evaluates the amount with an empty
   `EvaluationVisitor`. A constant amount, such as the `-1` of `x[t-1]` or the
   `2 * 24` of `x[2 * 24]`, gives a Python `int` without reading any data.
2. **Data path**: if the amount reads a parameter, the empty context raises, and
   `_int_values` visits the amount with the builder itself. The result is an
   integer `xr.DataArray` with dims among `component` and `scenario`. NaN,
   infinite and non-integer values raise an error that names the model and the
   amount; values within `_INTEGER_TOLERANCE` (1e-9) of an integer are rounded,
   so that `d / 3 * 3` is accepted.

`_time_value` adds a defensive check that the result has no `time` dim, which
the model checks already rule out.

The operators below treat an `int` amount and a 0-d array as the same for every
component and scenario. They treat an array with dims as varying per component
or scenario.

## Operators and their fast paths

`T` is the block length. Time is always cyclic in the builders: a read at
`t + k` reads `(t + k) mod T`. The drop mode is a separate mask, described
below.

### Fast paths at a glance

Each row is detailed in the subsections below.

| Operator | Fast path | General case |
|---|---|---|
| `x[t]` | operand as is | — |
| `x[t+a]` | operand as is if no `time` dim | one `isel` with a `[time(, component, scenario)]` indexer |
| `x[a]` | `isel(time=int)` | one `isel` with a `[component, scenario]` indexer |
| `sum(t+a .. t+b, x)` | constant bounds: shifts added, no mask | widest window, one mask per shift |
| `sum` with an absolute bound | `x * count` if no `time` dim | one weighted product over `time_src` |
| `sum(x)` | `x * T` if no `time` dim | `x.sum("time")` |
| `x[fuel=k]`, `x[fuel+k]` | operand as is if no `fuel` dim | one `isel` |
| `sum_over(fuel, x)` | `x * int` if no `fuel` dim and equal sizes | `x.sum("fuel")` |
| `expec(x)` | operand as is if no `scenario` dim | `x.sum("scenario") / S` |
| `sum_connections(p.f)` | `0.0` if not connected | port array precomputed with one `isel` per master group and one `linopy.merge` |
| any amount | constant: Python `int` | integer array from the data |

### Time shift: `x[t + a]`

`time_shift` → `_apply_time_shift` → `_take_time`:

- `x[t]` (amount `0`): the operand is returned as is, with no copy and no
  indexing.
- Operand without a `time` dim: returned as is (a port field can reach this
  case; the model checks reject it for parameters and variables).
- Otherwise: the indexer `(arange(T) + a) mod T` is built once and applied with
  **a single vectorized `isel`**. When `a` varies per component or scenario, the
  indexer is `[time, component]` or `[time, scenario]`, and each element reads
  its own time step in that same `isel`: there is no loop over the distinct
  shift values. The time coordinate is then reset to `0 .. T-1`, so the result
  aligns on the time step it is read at, not the one it reads.

With `T = 6`:

```
 x[t-1]: one indexer for every component

   t         │ 0   1   2   3   4   5
   reads     │ 5   0   1   2   3   4        ◄─ x[5] wraps around to t = 0

 x[t-d] with d = 1 for c1, d = 2 for c2: one [time, component] indexer, one isel

   t         │ 0   1   2   3   4   5
   c1 reads  │ 5   0   1   2   3   4
   c2 reads  │ 4   5   0   1   2   3
```

### Time index: `x[a]`

`time_eval` → `_take_time`:

- Constant index: `isel(time=a mod T)`, which drops the `time` dim.
- Index varying per component or scenario: one vectorized `isel`, then the
  `time` coordinate left behind is dropped. A linopy `Variable` is converted to
  a `LinearExpression` first, because `Variable` has no `drop_vars`.

```
 x [component, time]                 x[2] [component]       x[d], d = (1, 4) [component]

        t:  0   1   2   3   4   5
   c1   │  a0  a1 [a2] a3  a4  a5    ──►  c1 │ a2            c1 │ a1
   c2   │  b0  b1 [b2] b3  b4  b5    ──►  c2 │ b2            c2 │ b4
```

### Time sum with relative bounds: `sum(t+a .. t+b, x)`

`time_sum`:

- **Constant bounds** (the common case, e.g. `sum(t-23 .. t, x)`): `b < a` gives
  `x * 0`. Otherwise the result is the sum of the `b - a + 1` shifts of `x`,
  each a single `isel`, with no mask.
- **Bounds varying per component or scenario**: the loop runs over the widest
  window, `min(a) .. max(b)`, and each shift is multiplied by a 0/1 mask of the
  components and scenarios whose own window contains it.

```
 sum(t-2 .. t, x), constant bounds        sum(t-d .. t, x), d = 1 for c1, d = 2 for c2

    x[t-2]                                   x[t-2] × mask   c1 │ 0   c2 │ 1
  + x[t-1]       3 isel, 2 additions       + x[t-1] × mask   c1 │ 1   c2 │ 1
  + x[t]         no mask                   + x[t]   × mask   c1 │ 1   c2 │ 1
```

### Time sum with an absolute bound: `sum(0 .. t, x)`, `sum(0 .. 2, x)`

`_time_sum_with_absolute_bound` evaluates the start and end of the window at
every time step (`t + offset` for a relative bound, the bound itself for an
absolute one):

- Empty at every time step: `x * 0`.
- **Operand without a `time` dim**: the sum is `x * count`, where `count` is
  the number of positions in the window. Nothing is indexed.
- Otherwise, **one weighted product instead of one operation per position**:
  the distinct time steps read, `unique((first .. last) mod T)`, are selected
  once along a new `time_src` dim. Each is weighted by the number of positions
  of the window that wrap onto it (0 outside the window, more than 1 if the
  window wraps past it), and the product is summed over `time_src`. With two
  absolute bounds the weights do not depend on `t`, and the result is
  time-independent.

The weights, with `T = 4`:

```
 sum(0 .. t, x)                            sum(0 .. 5, x): positions 0..5 wrap onto 0..3

 weight [time_src, time]                   weight [time_src]

 time_src \ t │ 0   1   2   3              time_src │
 ─────────────┼────────────────            ─────────┼───
       0      │ 1   1   1   1                  0    │ 2   ◄─ positions 0 and 4
       1      │ 0   1   1   1                  1    │ 2   ◄─ positions 1 and 5
       2      │ 0   0   1   1                  2    │ 1
       3      │ 0   0   0   1                  3    │ 1

 result = (x.isel(time=time_src) × weight).sum("time_src")
```

### Sum over the block: `sum(x)`

`all_time_sum`: `x.sum("time")`, or `x * T` when `x` has no `time` dim.

### Custom sets: `x[fuel]`, `x[fuel+k]`, `x[fuel=k]`, `sum_over(fuel, x)`

- `set_index`: an operand without the set dim, or the bare form `x[fuel]`, is
  returned as is. A position (`x[fuel=k]`) is a single `isel` that drops the
  set dim; out-of-range positions raise, with the components concerned. A shift
  (`x[fuel+k]`) is a single `isel`, cyclic within each component's own number
  of elements (`set_sizes`), not the padded length.
- `sum_over`: `x.sum(set)`. Padded positions add nothing: parameters are padded
  with 0 and padded variables are masked. When `x` is not indexed by the set,
  the sum is `x * size`: a plain `int` when every component has the same size,
  a `[component]` array otherwise.

`x[fuel+1]`, where `c1` has three elements and `c2` has two (padded to three):

```
 position   │ 0   1   2
 c1 reads   │ 1   2   0       cyclic within 3 elements
 c2 reads   │ 1   0   1       cyclic within 2 elements; position 2 is padding,
                              masked in the constraint anyway
```

### Scenarios and ports

- `expec(x)`: `x.sum("scenario") / S`, or `x` as is when it has no `scenario`
  dim.
- `sum_connections(p.f)`: the port array, precomputed by the sparse gather
  described above. A port with no connection gives the scalar `0.0`, which
  broadcasts for free.

### Arithmetic and functions

- Literals are 0-d arrays, so they broadcast without being expanded.
- `+ - * /` rely on xarray and linopy broadcasting by dimension name. Operands
  keep their minimal dims until an operation combines them.
  `xr.DataArray + LinearExpression` raises in xarray, so `_linopy_add` puts the
  linopy operand on the left.
- `floor`, `ceil`, `abs`, `round`, `max`, `min` and `^` are xarray operations.
  The pre-solve builder raises if one of their operands contains a variable;
  the post-solve builder accepts them.

```
 p_max [c]  ×  u[t-1] [c, t, s]   ──►   [c, t, s]       broadcast at the product,
 2.0 (0-d)  ×  p_max [c]          ──►   [c]             not before
```

## Assembling the problem

`_OptimizationProblemBuilder._create_constraints_for_model` and
`_add_objectives_for_model` use one builder per model:

```mermaid
flowchart TD
    C["constraint"] --> D{"drop mode?"}
    D -- "yes" --> M["ShiftValidityVisitor<br/>on expression and bounds"]
    D -- "no" --> L
    M --> L["visit the expression"]
    L --> V{"pure DataArray?<br/>(no variable)"}
    V -- "yes" --> S["skipped"]
    V -- "no" --> B["visit each bound<br/>that is not unbounded"]
    B --> MK["apply the validity mask (if any)<br/>and the padding mask (if any)"]
    MK --> ADD["linopy add_constraints"]
```

- **Constraints**: the expression is visited once for all the components of the
  model. An expression without any variable (a pure `xr.DataArray`, e.g. an
  unconnected port sum) is skipped. The lower and upper bounds are visited only
  when they are not unbounded. The padding mask is built only when a set dim is
  padded (`_set_validity` returns `None` otherwise).
- **Objective contributions**: a contribution without variables is summed to a
  Python `float` at once; the constant part of the objective is moved out of
  the linopy expression, which linopy requires.
- **Variable bounds**: visited once per variable with a builder that has no
  variables (a bound that reads a variable raises), restricted to the
  components of the group when integer relaxation splits the variable.

## Drop mode: `ShiftValidityVisitor`

For a constraint listed with `mode: drop` in `optim-config.yml` (see
[out-of-bounds processing](../user-guide/optim-config.md#out-of-bounds-processing)),
the constraint is removed where it reads a variable, a parameter or a port field
outside the block. The builders always wrap time, so the mask is computed by a
separate visitor and applied afterwards.

`ShiftValidityVisitor` carries `positions`: the time steps at which the
current sub-expression is read, **not** wrapped into the block (`None` stands
for `t` itself).

- `time_shift` adds the amount to `positions`. `time_eval` replaces them with
  the index. So nested reads compose: `(x[t-1])[t+1]` reads `x[t]`, and
  `(x[t-1])[0]` reads `x[-1]`.
- Parameters, variables and port fields return the mask `0 <= positions < T`.
  Literals and post-solve nodes return `None`.
- `+ - * /`, functions and set operators AND the masks of their operands.
- `sum(x)` reads every time step: it resets `positions`, then reduces with
  `all("time")`. `expec(x)` reduces with `all("scenario")`.
- `time_sum` reads its operand once at every position `first .. last` of the
  widest window, along a private dim, then takes a **running count** (`cumsum`)
  of the invalid positions. The number of invalid positions in each window
  `start .. end` is the difference of two entries of the count, so the cost is
  proportional to `T + window`, not `T × window`.

How `positions` moves down the tree of `(x[t-1])[t+2]`, with `T = 6`:

```mermaid
flowchart TD
    A["TimeShiftNode +2<br/>positions: t = 0 1 2 3 4 5"]
    B["TimeShiftNode -1<br/>positions: 2 3 4 5 6 7"]
    X["VariableNode x<br/>positions: 1 2 3 4 5 6<br/>mask: ✓ ✓ ✓ ✓ ✓ ✗"]
    A -- "+2" --> B -- "-1" --> X
```

The constraint is dropped at `t = 5`, where it reads `x[6]`.

The running count for `sum(t-2 .. t, x)`, with `T = 5`:

```
 positions read (first .. last)   │  -2  -1   0   1   2   3   4
 invalid                          │   1   1   0   0   0   0   0
 running count (0 prepended)      │ 0   1   2   2   2   2   2   2
                                    ▲
                                    index 0

 at t:   window t-2 .. t   count[t+3] - count[t]    valid
   0       -2 .. 0          2 - 0 = 2                 ✗
   1       -1 .. 1          2 - 1 = 1                 ✗
   2        0 .. 2          2 - 2 = 0                 ✓
   3        1 .. 3          2 - 2 = 0                 ✓
   4        2 .. 4          2 - 2 = 0                 ✓
```

**`None` means "valid everywhere"**, and every combination keeps `None` when
both sides are `None`. A constraint whose reads all stay in the block never
builds a mask and is added exactly as in cyclic mode.

`_constraint_validity_mask` ANDs the masks of the expression and both bounds.
`_apply_validity_mask` applies the result with `expr.where(mask)` to each side.
A side without a `time` dim is left as is when the mask has one, since the
time-dependent side carries the mask. A constraint dropped everywhere logs a
warning.

```
 mask(expression)   ✓ ✓ ✓ ✓ ✓ ✗
 mask(lower bound)  None              ──►  ✓ ✓ ✓ ✓ ✓ ✗   applied to both sides
 mask(upper bound)  None                   (None everywhere: nothing applied)
```

The definition of a port field (`p.f = x[t-1]`) is not inspected: a read
outside the block there does not drop the constraint.

## Costs that remain

The fast paths remove per-component, per-time-step and per-shift-value loops.
Some costs are inherent:

- A relative time sum of width `K` builds `K` shifted copies of its operand and
  adds them. In a linopy expression, each row then has `K` terms.
- A relative time sum with varying bounds loops over the widest window of all
  the components and scenarios, and multiplies each shift by a mask.
- A time sum with an absolute bound over a time-dependent linopy operand has one
  term per distinct time step read, with weight 0 outside the window of each
  row.
- Drop mode adds one pass over the constraint, its bounds and their amounts,
  and one comparison of positions per parameter, variable and port field.
- In a slave port array, each row has as many term slots as the slave with the
  most connections needs. Slaves with fewer connections carry padded terms
  (label `-1`, coefficient 0) up to that width.
- A master definition is visited once by its own model, and once more by each
  slave model connected to it, for each (master model, port field) group.

## Adding a node or an operator

1. Add the node to `gems_craft/expression/expression.py` (frozen dataclass,
   `eq=False`) and, if useful, a method on `ExpressionNode`.
2. Add an abstract method to `ExpressionVisitor` and a branch to `visit` in
   `gems_craft/expression/visitor.py`.
3. Implement it in every visitor: `CopyVisitor`, `ExpressionDegreeVisitor`,
   `PrinterVisitor`, `TimeScenarioIndexingVisitor`,
   `UsesSumConnectionsOnVisitor`, `_PortFieldExpressionChecker`,
   `EvaluationVisitor`, `VectorizedBuilderBase` (plus the overrides of
   `VectorizedLinearExprBuilder` if the node is not linear) and
   `ShiftValidityVisitor`, and in the structural comparison of `equality.py`.
4. For new syntax, edit `grammar/Expr.g4`, regenerate the parser (never edit
   the files under `expression/parsing/antlr/` by hand) and build the node in
   `ExpressionNodeBuilderVisitor`.
5. If the node takes an amount, check it in `Model.__post_init__` so that the
   builder never sees an amount with an unexpected dim.
6. Keep the fast paths of the existing operators:
    - return the operand as is when it lacks the dim the operator acts on;
    - evaluate constant amounts to Python `int`s with `_int_value`;
    - express per-component or per-scenario variation as one vectorized
      `isel` or one broadcast product, not as a loop over components or values;
    - keep arrays at their minimal dims and let broadcasting combine them.
7. Test the operator in
   `tests/unittests/gems_runner/simulation/test_vectorized_linear_expr_builder.py`
   and, if it reads time, in `test_shift_validity_visitor.py`.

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

"""Benders decomposition into one master and one subproblem per scenario,
time block and ``split-by`` axis value.

The master is built once, over the whole horizon. The subproblem side is
built once per time block, with every scenario, as in ``parallel-subproblems``:
time shifts and out-of-bounds processing apply to the block. Each row and
column of a block is then given the subproblem its coordinates designate
(scenario, ``split-by`` set element, ``split-by`` property value of its
component), and the block is split along these keys:

- a row reading a ``subproblems`` column of another subproblem is an error;
- a ``master-and-subproblems`` column is copied in every subproblem reading it;
- an objective term goes to the subproblem of its column.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import highspy
import numpy as np
import scipy.sparse as sp
import xarray as xr

from gems_craft.optim_config.parsing import (
    ElementLocation,
    OptimConfig,
    ResolutionConfig,
)
from gems_craft.study.study import Study
from gems_craft.study.system import System
from gems_craft.study.validation import check_data_requirements
from gems_runner.simulation.optimization import (
    DecompositionFilter,
    OptimizationProblem,
    OutOfBoundsFilter,
    _has_any_master_element,
    _OptimizationProblemBuilder,
)
from gems_runner.simulation.time_block import TimeBlock

_MASTER_LOCS = {ElementLocation.MASTER, ElementLocation.MASTER_AND_SUBPROBLEMS}
_SUB_LOCS = {ElementLocation.SUBPROBLEMS, ElementLocation.MASTER_AND_SUBPROBLEMS}


@dataclass(frozen=True, order=True)
class SubproblemKey:
    """Coordinates of a subproblem on the splitting axes."""

    scenario: int
    block: int
    sets: Tuple[Tuple[str, str], ...] = ()
    properties: Tuple[Tuple[str, str], ...] = ()

    def name(self) -> str:
        """E.g. ``subproblem-s3-b12-year2030-regionfr``."""
        axes = "".join(f"-{axis}{value}" for axis, value in self.sets + self.properties)
        return f"subproblem-s{self.scenario}-b{self.block}{axes}"


@dataclass
class LpMatrices:
    """Active rows and columns of a built problem, in linopy's order."""

    A: sp.csr_array
    b: np.ndarray
    sense: np.ndarray
    lb: np.ndarray
    ub: np.ndarray
    c: np.ndarray
    vtypes: np.ndarray
    vlabels: np.ndarray
    clabels: np.ndarray

    @classmethod
    def of(cls, problem: OptimizationProblem) -> "LpMatrices":
        m = problem.linopy_model.matrices
        vlabels = np.asarray(m.vlabels)
        # linopy gives no matrix for a problem without constraints.
        a = m.A if m.A is not None else sp.csr_array((0, len(vlabels)))
        return cls(
            A=sp.csr_array(a),
            b=np.asarray(m.b, dtype=float),
            sense=np.asarray(m.sense),
            lb=np.asarray(m.lb),
            ub=np.asarray(m.ub),
            c=np.asarray(m.c),
            vtypes=np.asarray(m.vtypes),
            vlabels=vlabels,
            clabels=np.asarray(m.clabels, dtype=np.int64),
        )


@dataclass
class DecomposedProblem:
    """The master or a subproblem: rows and columns taken from the matrices of
    a built problem.

    Attributes
    ----------
    rows, columns:
        Positions in *matrices*; ``columns`` is the column order of the problem.
    objective:
        Cost of each column.
    couplings:
        Column index in this problem -> coupling name
        ``<component>.<variable>[t=..,s=..,<set>=..]``, the same in every
        problem holding a copy of the instance.
    """

    name: str
    matrices: LpMatrices
    rows: np.ndarray
    columns: np.ndarray
    objective: np.ndarray
    couplings: Dict[int, str]
    objective_offset: float = 0.0

    def to_highspy(self) -> highspy.Highs:
        """The problem as a HiGHS model."""
        mat = self.matrices
        a = sp.csc_array(mat.A[self.rows][:, self.columns])
        sense, b = mat.sense[self.rows], mat.b[self.rows]

        lp = highspy.HighsLp()
        lp.num_col_ = len(self.columns)
        lp.num_row_ = len(self.rows)
        lp.offset_ = self.objective_offset
        lp.col_cost_ = self.objective
        lp.col_lower_ = mat.lb[self.columns]
        lp.col_upper_ = mat.ub[self.columns]
        lp.row_lower_ = np.where(sense == "<", -highspy.kHighsInf, b)
        lp.row_upper_ = np.where(sense == ">", highspy.kHighsInf, b)
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.start_ = a.indptr
        lp.a_matrix_.index_ = a.indices
        lp.a_matrix_.value_ = a.data
        vtypes = mat.vtypes[self.columns]
        if np.isin(vtypes, ["I", "B"]).any():
            lp.integrality_ = [
                (
                    highspy.HighsVarType.kInteger
                    if t in ("I", "B")
                    else highspy.HighsVarType.kContinuous
                )
                for t in vtypes
            ]

        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.passModel(lp)
        return h


@dataclass
class BendersProblems:
    master: DecomposedProblem
    subproblems: List[DecomposedProblem] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Splitting axes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Axis:
    """A splitting axis other than time: ``kind`` is scenario, set or property."""

    kind: str
    id: str
    values: Tuple[str, ...]

    @property
    def label(self) -> str:
        return self.id if self.kind == "scenario" else f"{self.kind} '{self.id}'"


def _axes(
    optim_config: OptimConfig, system: System, scenario_ids: List[int]
) -> List[_Axis]:
    axes = [_Axis("scenario", "scenario", tuple(str(s) for s in scenario_ids))]
    for axis in optim_config.resolution.split_by:
        if axis.set_id is not None:
            elements = system.global_sets.get(axis.set_id, ())
            axes.append(_Axis("set", axis.set_id, tuple(str(e) for e in elements)))
        else:
            prop = axis.property_id
            assert prop is not None
            values = {
                c.properties[prop]
                for c in system.all_components
                if prop in c.properties
            }
            axes.append(_Axis("property", prop, tuple(sorted(values))))
    return axes


def _key_count(axes: Sequence[_Axis]) -> int:
    return int(np.prod([len(a.values) for a in axes]))


def _decode(key: int, axes: Sequence[_Axis], block: int) -> SubproblemKey:
    """Inverse of :func:`_keys`: the coordinates of the mixed-radix *key*."""
    values: List[Tuple[_Axis, str]] = []
    for axis in reversed(axes):
        key, index = divmod(key, len(axis.values))
        values.append((axis, axis.values[index]))
    values.reverse()
    return SubproblemKey(
        scenario=int(values[0][1]),
        block=block,
        sets=tuple((a.id, v) for a, v in values if a.kind == "set"),
        properties=tuple((a.id, v) for a, v in values if a.kind == "property"),
    )


def _keys(labels: xr.DataArray, axes: Sequence[_Axis], system: System) -> np.ndarray:
    """Subproblem key of each entry of *labels*, mixed radix over *axes*.
    Every axis dimension must be in *labels* (``component`` for a property)."""
    key: xr.DataArray = xr.DataArray(0)
    for axis in axes:
        if axis.kind == "property":
            index_of = {v: i for i, v in enumerate(axis.values)}
            components = [str(c) for c in labels.coords["component"].values]
            index = xr.DataArray(
                [
                    index_of.get(system.get_component(c).properties.get(axis.id, ""), 0)
                    for c in components
                ],
                dims=["component"],
                coords={"component": components},
            )
        else:
            index = xr.DataArray(np.arange(labels.sizes[axis.id]), dims=[axis.id])
        key = key * len(axis.values) + index
    return key.broadcast_like(labels).transpose(*labels.dims).values


def _missing_axes(
    dims: Sequence[str], axes: Sequence[_Axis], time_split: bool
) -> List[str]:
    """Labels of the split axes a row or column of *dims* does not depend on."""
    missing = [
        a.label
        for a in axes
        if (a.id if a.kind != "property" else "component") not in dims
    ]
    if time_split and "time" not in dims:
        missing.append("time")
    return missing


# ---------------------------------------------------------------------------
# Variable instances
# ---------------------------------------------------------------------------


def _instance_name(
    problem: OptimizationProblem,
    var_name: str,
    labels: xr.DataArray,
    idx: Tuple[int, ...],
) -> str:
    """``<component>.<variable>[t=..,s=..,<set>=..]`` of the instance at *idx*."""
    coords = dict(zip(labels.dims, idx))
    comp_id = str(labels.coords["component"].values[coords["component"]])
    parts: List[str] = []
    if "time" in coords:
        parts.append(f"t={problem.block.timesteps[coords['time']]}")
    if "scenario" in coords:
        assert problem.scenario_ids is not None
        parts.append(f"s={problem.scenario_ids[coords['scenario']]}")
    system = problem.study.system
    set_dims = [d for d in coords if d not in ("component", "time", "scenario")]
    for dim in sorted(set_dims, key=str):
        element = system.set_elements(system.get_component(comp_id), str(dim))
        parts.append(f"{dim}={element[coords[dim]]}")
    return f"{comp_id}.{var_name}" + (f"[{','.join(parts)}]" if parts else "")


def _coupling_names(
    problem: OptimizationProblem, location_filter: DecompositionFilter
) -> Dict[int, str]:
    """Linopy label -> coupling name, for every ``master-and-subproblems`` instance."""
    names: Dict[int, str] = {}
    for model_id, var_name in problem.variable_keys():
        if (
            location_filter.location_of_variable(model_id, var_name)
            != ElementLocation.MASTER_AND_SUBPROBLEMS
        ):
            continue
        labels = problem.get_variable_labels(model_id, var_name)
        assert labels is not None
        for idx, label in np.ndenumerate(labels.values):
            if label >= 0:
                names[int(label)] = _instance_name(problem, var_name, labels, idx)
    return names


def _describe_column(problem: OptimizationProblem, label: int) -> Tuple[str, str]:
    """``(variable id, component id)`` of the instance *label*, for messages."""
    for model_id, var_name in problem.variable_keys():
        labels = problem.get_variable_labels(model_id, var_name)
        assert labels is not None
        hits = np.argwhere(labels.values == label)
        if len(hits):
            comp = labels.coords["component"].values[
                hits[0][labels.dims.index("component")]
            ]
            return var_name, str(comp)
    return "?", "?"


def _describe_row(problem: OptimizationProblem, label: int) -> Tuple[str, str]:
    """``(constraint id, component id)`` of the row *label*, for messages."""
    for name, constraint in problem.linopy_model.constraints.items():
        labels = constraint.labels
        hits = np.argwhere(labels.values == label)
        if len(hits):
            _, constraint_id = problem.constraint_origins.get(name, ("?", name))
            dims = list(labels.dims)
            comp = (
                labels.coords["component"].values[hits[0][dims.index("component")]]
                if "component" in dims
                else "?"
            )
            return constraint_id, str(comp)
    return "?", "?"


# ---------------------------------------------------------------------------
# Splitting one block
# ---------------------------------------------------------------------------


def _column_keys(
    problem: OptimizationProblem,
    location_filter: DecompositionFilter,
    axes: Sequence[_Axis],
    time_split: bool,
    errors: List[str],
) -> np.ndarray:
    """Subproblem key of each ``subproblems`` column (by label), -1 elsewhere."""
    keys = np.full(int(problem.linopy_model._xCounter), -1, dtype=np.int64)
    for model_id, var_name in problem.variable_keys():
        if (
            location_filter.location_of_variable(model_id, var_name)
            != ElementLocation.SUBPROBLEMS
        ):
            continue
        labels = problem.get_variable_labels(model_id, var_name)
        assert labels is not None
        missing = _missing_axes([str(d) for d in labels.dims], axes, time_split)
        if missing:
            # Rejected by validate_optim_config; reported here if it was skipped.
            errors += [
                f"Variable '{var_name}' of model '{model_id}' does not depend on "
                f"{axis}: place it in master or master-and-subproblems"
                for axis in missing
            ]
            continue
        valid = labels.values >= 0
        keys[labels.values[valid]] = _keys(labels, axes, problem.study.system)[valid]
    return keys


def _row_keys(
    problem: OptimizationProblem,
    axes: Sequence[_Axis],
    time_split: bool,
    errors: List[str],
) -> np.ndarray:
    """Subproblem key of each row (by label); -1 for a constraint missing a
    split axis, which is reported in *errors*."""
    keys = np.full(int(problem.linopy_model._cCounter), -1, dtype=np.int64)
    for name, constraint in problem.linopy_model.constraints.items():
        labels = constraint.labels
        model_id, constraint_id = problem.constraint_origins.get(name, ("?", name))
        missing = _missing_axes([str(d) for d in labels.dims], axes, time_split)
        if missing:
            errors += [
                f"Constraint '{constraint_id}' of model '{model_id}' does not "
                f"depend on {axis}: place it in master"
                for axis in missing
            ]
            continue
        valid = labels.values >= 0
        keys[labels.values[valid]] = _keys(labels, axes, problem.study.system)[valid]
    return keys


def _group(keys: np.ndarray, values: np.ndarray, n_keys: int) -> List[np.ndarray]:
    """*values* grouped by *keys* (entries with key -1 dropped)."""
    kept = keys >= 0
    keys, values = keys[kept], values[kept]
    order = np.argsort(keys, kind="stable")
    bounds = np.searchsorted(keys[order], np.arange(n_keys + 1))
    return [values[order][bounds[k] : bounds[k + 1]] for k in range(n_keys)]


def _split_block(
    problem: OptimizationProblem,
    location_filter: DecompositionFilter,
    axes: Sequence[_Axis],
    time_split: bool,
    errors: List[str],
) -> List[Tuple[SubproblemKey, DecomposedProblem]]:
    mat = LpMatrices.of(problem)
    col_key = _column_keys(problem, location_filter, axes, time_split, errors)
    col_key = col_key[mat.vlabels]
    row_key = _row_keys(problem, axes, time_split, errors)[mat.clabels]
    names = _coupling_names(problem, location_filter)
    coupling = np.isin(mat.vlabels, list(names))

    # Reads: (row, column) of every nonzero coefficient.
    coo = mat.A.tocoo()
    read_key = row_key[coo.row]
    outside = (read_key >= 0) & (col_key[coo.col] >= 0) & (col_key[coo.col] != read_key)
    reported = set()
    for r, c in zip(coo.row[outside], coo.col[outside]):
        constraint_id, comp = _describe_row(problem, int(mat.clabels[r]))
        var_name, var_comp = _describe_column(problem, int(mat.vlabels[c]))
        if (constraint_id, var_name) in reported:
            continue
        reported.add((constraint_id, var_name))
        errors.append(
            f"Constraint '{constraint_id}' of '{comp}' reads '{var_name}' of "
            f"'{var_comp}' outside its subproblem: place '{var_name}' in "
            f"master-and-subproblems"
        )

    # Objective terms go to the subproblem of their column.
    costly = mat.c != 0
    if (costly & coupling).any():
        var_name, comp = _describe_column(
            problem, int(mat.vlabels[np.flatnonzero(costly & coupling)[0]])
        )
        errors.append(
            f"An objective contribution in subproblems reads '{var_name}' of "
            f"'{comp}', which is master-and-subproblems: place it in master"
        )

    n_keys = _key_count(axes)
    rows_of = _group(row_key, np.arange(len(row_key)), n_keys)
    read_cols_of = _group(read_key, coo.col, n_keys)
    cost_cols_of = _group(
        np.where(costly, col_key, -1), np.arange(len(col_key)), n_keys
    )

    parts = []
    for k in range(n_keys):
        key = _decode(k, axes, problem.block.id)
        columns = np.union1d(read_cols_of[k], cost_cols_of[k])
        parts.append(
            (
                key,
                DecomposedProblem(
                    name=key.name(),
                    matrices=mat,
                    rows=rows_of[k],
                    columns=columns,
                    objective=np.where(col_key[columns] == k, mat.c[columns], 0.0),
                    couplings={
                        i: names[int(mat.vlabels[col])]
                        for i, col in enumerate(columns)
                        if coupling[col]
                    },
                ),
            )
        )
    return parts


def _master(
    problem: OptimizationProblem, location_filter: DecompositionFilter
) -> DecomposedProblem:
    mat = LpMatrices.of(problem)
    names = _coupling_names(problem, location_filter)
    return DecomposedProblem(
        name=problem.name,
        matrices=mat,
        rows=np.arange(len(mat.clabels)),
        columns=np.arange(len(mat.vlabels)),
        objective=mat.c,
        couplings={
            i: names[int(label)]
            for i, label in enumerate(mat.vlabels)
            if int(label) in names
        },
        objective_offset=problem.objective_constant,
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def _time_blocks(
    resolution: ResolutionConfig, first: int, last: int
) -> List[TimeBlock]:
    if resolution.block_length is None:
        return [TimeBlock(0, list(range(first, last + 1)))]
    length = resolution.block_length
    return [
        TimeBlock(i, list(range(t, min(t + length, last + 1))))
        for i, t in enumerate(range(first, last + 1, length))
    ]


def build_benders_problems(
    study: Study,
    optim_config: OptimConfig,
    scenario_ids: List[int],
) -> BendersProblems:
    """Build the master and every subproblem of the Benders decomposition.

    The master holds every ``master`` and ``master-and-subproblems`` element
    over the whole horizon and all scenarios. Each subproblem holds the
    ``subproblems`` elements of one scenario, one time block and one value of
    each ``split-by`` axis, plus a copy of each ``master-and-subproblems``
    instance it reads. Subproblems are sorted by scenario, block, then axes.

    The constant terms of the subproblem objective contributions are not
    kept: they cannot be assigned to one subproblem and do not change the
    solution.

    Raises ``ValueError`` listing every rule violation: a constraint missing a
    split axis, a read of a ``subproblems`` instance of another subproblem, a
    subproblem objective term on a coupling instance, no master element.
    """
    check_data_requirements(study)
    oob_filter = OutOfBoundsFilter(optim_config)
    master_filter = DecompositionFilter(optim_config, _MASTER_LOCS)
    sub_filter = DecompositionFilter(optim_config, _SUB_LOCS)
    resolution = optim_config.resolution
    axes = _axes(optim_config, study.system, scenario_ids)

    errors: List[str] = []
    if not _has_any_master_element(optim_config):
        errors.append(
            "Benders decomposition requires at least one element in master or "
            "master-and-subproblems"
        )

    time_scope = optim_config.time_scope
    parts: List[Tuple[SubproblemKey, DecomposedProblem]] = []
    for block in _time_blocks(
        resolution, time_scope.first_time_step, time_scope.last_time_step
    ):
        problem = _OptimizationProblemBuilder(
            name=f"block-{block.id}",
            study=study,
            block=block,
            scenario_ids=scenario_ids,
            location_filter=sub_filter,
            oob_filter=oob_filter,
        ).build()
        parts += _split_block(
            problem, sub_filter, axes, resolution.block_length is not None, errors
        )

    if errors:
        raise ValueError(
            "Errors in Benders decomposition:\n"
            + "\n".join(f"  - {e}" for e in dict.fromkeys(errors))
        )

    master = _OptimizationProblemBuilder(
        name="master",
        study=study,
        block=TimeBlock(
            0, list(range(time_scope.first_time_step, time_scope.last_time_step + 1))
        ),
        scenario_ids=scenario_ids,
        location_filter=master_filter,
        oob_filter=oob_filter,
    ).build()
    return BendersProblems(
        master=_master(master, master_filter),
        subproblems=[part for _, part in sorted(parts, key=lambda kp: kp[0])],
    )

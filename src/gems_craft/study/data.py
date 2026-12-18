# Copyright (c) 2024, RTE (https://www.rte-france.com)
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
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, FrozenSet, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from gems_craft.study.scenario_builder import ScenarioBuilder


@dataclass(frozen=True)
class TimeScenarioIndex:
    time: int
    scenario: int


@dataclass(frozen=True)
class TimeIndex:
    time: int


@dataclass(frozen=True)
class ScenarioIndex:
    scenario: int


@dataclass(frozen=True)
class AbstractDataStructure(ABC):
    @property
    def set_dims(self) -> Tuple[str, ...]:
        """Ids of the custom sets the values vary over (none for legacy structures)."""
        return ()

    @abstractmethod
    def get_value(
        self,
        timestep: Optional[List[int]],
        scenario: Optional[np.ndarray],
    ) -> Union[float, np.ndarray]:
        raise NotImplementedError()

    @abstractmethod
    def check_requirement(
        self, time: bool, scenario: bool, sets: FrozenSet[str]
    ) -> bool:
        """Check if the data structure meets certain requirements."""
        pass

    def column_count(self) -> Optional[int]:
        """Number of data-series columns (time series), None if the data does
        not depend on the scenario."""
        return None


@dataclass(frozen=True)
class ConstantData(AbstractDataStructure):
    value: float

    def get_value(
        self,
        timestep: Optional[List[int]],
        scenario: Optional[np.ndarray],
    ) -> float:
        return self.value

    def check_requirement(
        self, time: bool, scenario: bool, sets: FrozenSet[str]
    ) -> bool:
        if not isinstance(self, ConstantData):
            raise ValueError("Invalid data type for ConstantData")
        return True


@dataclass(frozen=True)
class TimeSeriesData(AbstractDataStructure):
    """Time-only series: one value per timestep, scenario-independent."""

    time_series: pd.Series

    def get_value(
        self,
        timestep: Optional[List[int]],
        scenario: Optional[np.ndarray],
    ) -> np.ndarray:
        if timestep is None:
            raise KeyError("Time series data requires a time index.")
        result: np.ndarray = np.asarray(self.time_series.values)[np.asarray(timestep)]
        if scenario is not None:
            return np.broadcast_to(
                result[:, np.newaxis], (len(timestep), len(scenario))
            )
        return result

    def check_requirement(
        self, time: bool, scenario: bool, sets: FrozenSet[str]
    ) -> bool:
        if not isinstance(self, TimeSeriesData):
            raise ValueError("Invalid data type for TimeSeriesData")
        return time


@dataclass(frozen=True)
class ScenarioSeriesData(AbstractDataStructure):
    """Scenario-only series: one value per data-series column, time-independent.

    ``scenario_series`` is a 1-D numpy array indexed by 0-based column index.
    """

    scenario_series: np.ndarray

    def get_value(
        self,
        timestep: Optional[List[int]],
        scenario: Optional[np.ndarray],
    ) -> np.ndarray:
        if scenario is None:
            raise KeyError("Scenario series data requires a scenario index.")
        result = self.scenario_series[scenario]  # (S,)
        if timestep is not None:
            return np.broadcast_to(
                result[np.newaxis, :], (len(timestep), len(scenario))
            )
        return result

    def column_count(self) -> int:
        return len(self.scenario_series)

    def check_requirement(
        self, time: bool, scenario: bool, sets: FrozenSet[str]
    ) -> bool:
        if not isinstance(self, ScenarioSeriesData):
            raise ValueError("Invalid data type for ScenarioSeriesData")
        return scenario


@dataclass(frozen=True)
class TimeScenarioSeriesData(AbstractDataStructure):
    """Time × scenario series: values for every (timestep, column) pair."""

    time_scenario_series: pd.DataFrame

    def get_value(
        self,
        timestep: Optional[List[int]],
        scenario: Optional[np.ndarray],
    ) -> np.ndarray:
        if timestep is None:
            raise KeyError("Time scenario data requires a time index.")
        if scenario is None:
            raise KeyError("Time scenario data requires a scenario index.")
        return self.time_scenario_series.values[np.ix_(np.asarray(timestep), scenario)]

    def column_count(self) -> int:
        return self.time_scenario_series.shape[1]

    def check_requirement(
        self, time: bool, scenario: bool, sets: FrozenSet[str]
    ) -> bool:
        if not isinstance(self, TimeScenarioSeriesData):
            raise ValueError("Invalid data type for TimeScenarioSeriesData")
        return time and scenario


@dataclass(frozen=True)
class SetIndexedSeriesData(AbstractDataStructure):
    """Series indexed by custom sets, optionally also by time and/or scenario.

    ``values`` axes follow ``dims``: ``time`` (if present), ``scenario`` (if
    present), then one axis per custom set, with labels given by ``coords``.
    """

    values: np.ndarray
    dims: Tuple[str, ...]
    coords: Dict[str, Tuple[str, ...]]

    @property
    def set_dims(self) -> Tuple[str, ...]:
        return tuple(d for d in self.dims if d not in ("time", "scenario"))

    def get_value(
        self,
        timestep: Optional[List[int]],
        scenario: Optional[np.ndarray],
    ) -> np.ndarray:
        arr = self.values
        if "time" in self.dims:
            if timestep is None:
                raise KeyError("Set-indexed data requires a time index.")
            arr = np.take(arr, np.asarray(timestep), axis=0)
        if "scenario" in self.dims:
            if scenario is None:
                raise KeyError("Set-indexed data requires a scenario index.")
            arr = np.take(arr, np.asarray(scenario), axis=self.dims.index("scenario"))
        if "time" not in self.dims and timestep is not None:
            arr = np.broadcast_to(arr[np.newaxis], (len(timestep),) + arr.shape)
        if "scenario" not in self.dims and scenario is not None:
            pos = 1 if timestep is not None else 0
            arr = np.broadcast_to(
                np.expand_dims(arr, pos),
                arr.shape[:pos] + (len(scenario),) + arr.shape[pos:],
            )
        return arr

    def column_count(self) -> Optional[int]:
        if "scenario" not in self.dims:
            return None
        return self.values.shape[self.dims.index("scenario")]

    def check_requirement(
        self, time: bool, scenario: bool, sets: FrozenSet[str]
    ) -> bool:
        if "time" in self.dims and not time:
            return False
        if "scenario" in self.dims and not scenario:
            return False
        return set(self.set_dims) <= set(sets)


_SERIES_SEPARATORS = {".txt": r"\s+", ".tsv": "\t", ".csv": ","}


def _read_series_file(
    name: Optional[str], directory: Optional[Path], **read_kwargs: Any
) -> pd.DataFrame:
    """Read the single ``<name>.txt``, ``.tsv`` or ``.csv`` file in ``directory``."""
    if directory is None or name is None:
        raise FileNotFoundError(f"File '{name}' does not exist")
    candidates = [
        (directory / name).with_suffix(suffix) for suffix in _SERIES_SEPARATORS
    ]
    found = [c for c in candidates if c.exists()]
    if not found:
        raise FileNotFoundError(
            f"File '{name}' ({', '.join(_SERIES_SEPARATORS)}) does not exist"
        )
    if len(found) > 1:
        raise ValueError(
            f"Several files match '{name}': {', '.join(c.name for c in found)}"
        )
    candidate = found[0]
    try:
        return pd.read_csv(
            candidate, sep=_SERIES_SEPARATORS[candidate.suffix], **read_kwargs
        )
    except Exception as e:
        raise Exception(f"An error has arrived when processing '{candidate}': {e}")


def load_ts_from_file(
    timeseries_name: Optional[str], path_to_file: Optional[Path]
) -> pd.DataFrame:
    return _read_series_file(timeseries_name, path_to_file, header=None)


def dataframe_to_time_series(ts_dataframe: pd.DataFrame) -> pd.Series:
    if ts_dataframe.shape[1] != 1:
        raise ValueError(
            f"Could not convert input data to time series data. Expect data series with exactly one column, got shape {ts_dataframe.shape}"
        )
    return ts_dataframe.iloc[:, 0]


def dataframe_to_scenario_series(ts_dataframe: pd.DataFrame) -> np.ndarray:
    """Return a 1-D numpy array of floats indexed by 0-based column index."""
    if ts_dataframe.shape[0] != 1:
        raise ValueError(
            f"Could not convert input data to scenario series data. Expect data series with exactly one line, got shape {ts_dataframe.shape}"
        )
    return ts_dataframe.iloc[0, :].to_numpy(dtype=float)


def is_tidy_series(ts_dataframe: pd.DataFrame) -> bool:
    """Whether the first row of a headerless read is a tidy header (has ``value``)."""
    return "value" in ts_dataframe.iloc[0].astype(str).str.strip().tolist()


def tidy_dataframe_to_series_data(
    ts_dataframe: pd.DataFrame, time_dependent: bool, scenario_dependent: bool
) -> AbstractDataStructure:
    """Tidy series without sets (``[time], [scenario], value``) as the matching
    time and/or scenario structure."""
    values = dataframe_to_set_indexed_series(
        ts_dataframe, time_dependent, scenario_dependent, {}
    ).values
    if time_dependent and scenario_dependent:
        return TimeScenarioSeriesData(pd.DataFrame(values))
    if time_dependent:
        return TimeSeriesData(pd.Series(values))
    return ScenarioSeriesData(values)


def load_tidy_series_from_file(
    series_name: Optional[str], path_to_dir: Optional[Path]
) -> pd.DataFrame:
    """Read a tidy series (header row) as strings."""
    return _read_series_file(series_name, path_to_dir, dtype=str, skipinitialspace=True)


def _positional_codes(column: pd.Series, name: str) -> np.ndarray:
    """Codes of a ``time``/``scenario`` column, which must be exactly 0..n-1."""
    try:
        codes = column.astype(int).to_numpy()
    except ValueError:
        raise ValueError(f"Column '{name}' must contain integers.")
    distinct = np.unique(codes)
    if len(distinct) and (distinct[0] != 0 or distinct[-1] != len(distinct) - 1):
        raise ValueError(f"Column '{name}' values must be exactly 0..n-1.")
    return codes


def dataframe_to_set_indexed_series(
    ts_dataframe: pd.DataFrame,
    time_dependent: bool,
    scenario_dependent: bool,
    set_elements: Dict[str, List[Union[str, int]]],
) -> SetIndexedSeriesData:
    """Pivot a tidy dataframe (``[time], [scenario], <set columns>, value``)
    into a ``SetIndexedSeriesData``; columns are matched by name.

    ``set_elements`` maps each indexing set id to its instantiated elements, in
    the order the set axes should take.
    """
    key_cols = (
        (["time"] if time_dependent else [])
        + (["scenario"] if scenario_dependent else [])
        + list(set_elements)
    )
    present = set(ts_dataframe.columns)
    required = set(key_cols) | {"value"}
    if present != required:
        raise ValueError(
            "Tidy series columns do not match the declared dependence: "
            f"missing {sorted(required - present)}, "
            f"unexpected {sorted(present - required)}."
        )

    codes: List[np.ndarray] = []
    shape: List[int] = []
    coords: Dict[str, Tuple[str, ...]] = {}
    for col in key_cols:
        if col in set_elements:
            labels = tuple(str(e) for e in set_elements[col])
            if ts_dataframe[col].isna().any():
                raise ValueError(f"Column '{col}' must not contain empty cells.")
            got = set(ts_dataframe[col].unique())
            if got != set(labels):
                raise ValueError(
                    f"Column '{col}' values {sorted(got)} do not match the "
                    f"instantiated elements {list(labels)}."
                )
            coords[col] = labels
            index = {label: i for i, label in enumerate(labels)}
            codes.append(ts_dataframe[col].map(index).to_numpy())
            shape.append(len(labels))
        else:
            col_codes = _positional_codes(ts_dataframe[col], col)
            codes.append(col_codes)
            shape.append(int(col_codes.max()) + 1 if len(col_codes) else 0)

    n_rows = len(ts_dataframe)
    flat = np.ravel_multi_index(codes, shape) if codes else np.zeros(n_rows, int)
    if n_rows != int(np.prod(shape)) or len(np.unique(flat)) != n_rows:
        raise ValueError(
            "Tidy series must contain exactly one row per combination of "
            f"{key_cols} (found duplicate or missing rows)."
        )
    try:
        value = pd.to_numeric(ts_dataframe["value"]).to_numpy(dtype=float)
    except ValueError:
        raise ValueError("Column 'value' must contain numbers.")
    if np.isnan(value).any():
        raise ValueError("Column 'value' must not contain empty cells.")
    values = np.empty(tuple(shape))
    values.flat[flat] = value
    return SetIndexedSeriesData(values=values, dims=tuple(key_cols), coords=coords)


def _flatten_nested(node: Any, set_ids: List[str]) -> List[Dict[str, Any]]:
    if not set_ids:
        if isinstance(node, bool) or not isinstance(node, (int, float)):
            raise ValueError(f"Inline values must be numbers, got {node!r}.")
        return [{"value": node}]
    if not isinstance(node, dict):
        raise ValueError(f"Inline values need a mapping over set '{set_ids[0]}'.")
    if any(isinstance(k, bool) for k in node):
        raise ValueError(f"Set '{set_ids[0]}' elements must not be booleans.")
    return [
        {set_ids[0]: str(k), **row}
        for k, sub in node.items()
        for row in _flatten_nested(sub, set_ids[1:])
    ]


def nested_dict_to_set_indexed_series(
    value: Dict[Union[str, int], Any],
    set_elements: Dict[str, List[Union[str, int]]],
) -> SetIndexedSeriesData:
    """Inline set-only values, nested per set in order, as a tidy series."""
    df = pd.DataFrame(
        _flatten_nested(value, list(set_elements)), columns=[*set_elements, "value"]
    )
    return dataframe_to_set_indexed_series(df, False, False, set_elements)


@dataclass(frozen=True)
class ComponentParameterIndex:
    component_id: str
    parameter_name: str


class DataBase:
    """Container for component parameter data.

    Resolves MC scenario indices to data-series column indices at use time
    via the optional ``ScenarioBuilder``.  The mapping is vectorized: a
    single numpy array index per call, no Python loop over scenarios.
    """

    def __init__(
        self,
        scenario_builder: Optional["ScenarioBuilder"] = None,
    ) -> None:
        self._data: Dict[ComponentParameterIndex, AbstractDataStructure] = {}
        self._scenario_groups: Dict[ComponentParameterIndex, Optional[str]] = {}
        self._series_names: Dict[ComponentParameterIndex, Optional[str]] = {}
        self._scenario_builder = scenario_builder

    def get_data(self, component_id: str, parameter_name: str) -> AbstractDataStructure:
        return self._data[ComponentParameterIndex(component_id, parameter_name)]

    def add_data(
        self,
        component_id: str,
        parameter_name: str,
        data: AbstractDataStructure,
        scenario_group: Optional[str] = None,
        series_name: Optional[str] = None,
    ) -> None:
        """*series_name* is the data-series file the data was read from, named
        in error messages."""
        idx = ComponentParameterIndex(component_id, parameter_name)
        self._data[idx] = data
        self._scenario_groups[idx] = scenario_group
        self._series_names[idx] = series_name

    def get_values(
        self,
        component_id: str,
        parameter_name: str,
        timesteps: Optional[List[int]],
        mc_scenarios: Optional[List[int]],
    ) -> Union[float, np.ndarray]:
        """Return parameter data for all requested timesteps and MC scenarios.

        MC scenario → col_idx resolution happens here (use-time, vectorized):
        a single numpy array index, no Python loop over S.

        Returns shape ``(T, S)``, ``(T,)``, ``(S,)``, or scalar depending on
        the underlying data type; set-indexed data appends one axis per set.
        Raises ``ValueError`` if a scenario needs a time series past the end of
        the data.
        """
        idx = ComponentParameterIndex(component_id, parameter_name)
        raw_data = self._data[idx]
        group = self._scenario_groups.get(idx)

        cols: Optional[np.ndarray] = None
        if mc_scenarios is not None:
            mc_arr = np.asarray(mc_scenarios, dtype=int)
            cols = (
                self._scenario_builder.resolve_vectorized(group, mc_arr)
                if self._scenario_builder
                else mc_arr
            )

        try:
            return raw_data.get_value(timesteps, cols)
        except IndexError:
            # Explained only on failure, so that valid reads cost nothing more.
            # Negative columns do not raise; validate_optim_config() reports them.
            message = (
                None if cols is None else self._missing_time_series(idx, mc_arr, cols)
            )
            if message is None:
                raise
            raise ValueError(message) from None

    def check_time_series(
        self,
        component_id: str,
        parameter_name: str,
        mc_scenarios: Union[List[int], np.ndarray],
    ) -> Optional[str]:
        """Return the error ``get_values()`` would raise for a time series that
        does not exist, None otherwise, so that it can be reported before the
        problem is built.

        Data that is missing, or whose scenarios the scenario builder refuses,
        is left to the other checks."""
        idx = ComponentParameterIndex(component_id, parameter_name)
        if idx not in self._data:
            return None
        mc_arr = np.asarray(mc_scenarios, dtype=int)
        cols = mc_arr
        if self._scenario_builder:
            try:
                cols = self._scenario_builder.resolve_vectorized(
                    self._scenario_groups.get(idx), mc_arr
                )
            except ValueError:
                return None
        return self._missing_time_series(idx, mc_arr, cols)

    def _missing_time_series(
        self, idx: ComponentParameterIndex, mc_scenarios: np.ndarray, cols: np.ndarray
    ) -> Optional[str]:
        """The error for the columns of *cols* that are not in the data of
        *idx*, None if they all are: numpy would raise an ``IndexError``
        without context, or read a negative column from the end."""
        count = self._data[idx].column_count()
        if count is None:
            return None
        missing = (cols < 0) | (cols >= count)
        if not missing.any():
            return None
        scenarios = _sorted_distinct(mc_scenarios[missing])
        # Distinct and sorted: several scenarios can need the same one.
        numbers = _sorted_distinct(cols[missing]) + 1  # 1-based, as in the files
        series = self._series_names.get(idx)
        group = self._scenario_groups.get(idx)
        # A scenario without a line in its group is refused by the scenario
        # builder, so with a group every column comes from the file.
        source = (
            f"set by modeler-scenariobuilder.dat, group '{group}'"
            if group is not None and self._scenario_builder is not None
            else "default: scenario n uses time series n+1"
        )
        what = (
            f"{'scenario' if len(scenarios) == 1 else 'scenarios'} "
            f"{_compact(scenarios, 'scenarios')}: time series "
            f"{_compact(numbers, 'time series')} "
            f"{'does' if len(numbers) == 1 else 'do'} not exist"
        )
        where = f"in '{series}'" if series is not None else "in its data series"
        return (
            f"Component '{idx.component_id}', parameter '{idx.parameter_name}', "
            f"{what} {where}, which has {count} time series ({source})."
        )

    def get_value(
        self, index: ComponentParameterIndex, timestep: int, scenario: int
    ) -> Union[float, np.ndarray]:
        """Scalar convenience wrapper used by tests."""
        result = self.get_values(
            index.component_id,
            index.parameter_name,
            [timestep],
            [scenario],
        )
        if isinstance(result, np.ndarray):
            return result.flat[0]
        return result


def _sorted_distinct(values: np.ndarray) -> np.ndarray:
    """*values* sorted and without duplicates; scenarios usually already are,
    and checking it is much cheaper than ``np.unique``."""
    if len(values) < 2 or bool(np.all(values[1:] > values[:-1])):
        return values
    return np.unique(values)


def _compact(values: np.ndarray, noun: str, limit: int = 10) -> str:
    """*values* (sorted, distinct) for a message: runs of 3 or more as ranges
    (``4–999``), at most *limit* items, then ``…`` and the count of *noun*.
    Loops over the runs, not the values."""
    values = np.asarray(values)
    ends = np.flatnonzero(np.diff(values) != 1)
    starts = np.concatenate(([0], ends + 1))
    stops = np.concatenate((ends, [len(values) - 1]))
    items: List[str] = []
    for start, stop in zip(starts, stops):
        if len(items) > limit:
            break
        if stop - start >= 2:
            items.append(f"{values[start]}–{values[stop]}")
        else:
            items.extend(str(v) for v in values[start : stop + 1])
    if len(items) <= limit:
        return ", ".join(items)
    return ", ".join(items[:limit]) + f", … ({len(values)} {noun})"

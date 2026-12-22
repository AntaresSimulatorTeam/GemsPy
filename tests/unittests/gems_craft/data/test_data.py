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
"""Unit tests for gems_craft.study.data — data structures, converters, and DataBase."""

import io
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pytest

from gems_craft.study.data import (
    ConstantData,
    DataBase,
    ScenarioSeriesData,
    TimeScenarioSeriesData,
    TimeSeriesData,
    check_scenario_ids,
    compact_numbers,
    dataframe_to_scenario_series,
    dataframe_to_time_series,
    load_ts_from_file,
)
from gems_craft.study.parsing import parse_yaml_system
from gems_craft.study.resolve_components import _build_data, build_data_base
from gems_craft.study.scenario_builder import ScenarioBuilder

# ---------------------------------------------------------------------------
# load_ts_from_file
# ---------------------------------------------------------------------------


def test_load_ts_from_file_txt(tmp_path: Path) -> None:
    """Reads a whitespace-separated .txt file into a DataFrame."""
    (tmp_path / "series.txt").write_text("1 2 3\n4 5 6\n")
    df = load_ts_from_file("series", tmp_path)
    assert df.shape == (2, 3)
    assert df.iloc[0, 0] == 1
    assert df.iloc[1, 2] == 6


def test_load_ts_from_file_tsv(tmp_path: Path) -> None:
    """Reads a tab-separated .tsv file when no .txt exists."""
    (tmp_path / "series.tsv").write_text("10\t20\t30\n40\t50\t60\n")
    df = load_ts_from_file("series", tmp_path)
    assert df.shape == (2, 3)
    assert df.iloc[0, 1] == 20
    assert df.iloc[1, 2] == 60


def test_load_ts_from_file_not_found_raises(tmp_path: Path) -> None:
    """Raises FileNotFoundError when neither .txt nor .tsv exists."""
    with pytest.raises(FileNotFoundError):
        load_ts_from_file("missing", tmp_path)


def test_load_ts_from_file_none_inputs_raises() -> None:
    """Raises FileNotFoundError when inputs are None."""
    with pytest.raises(FileNotFoundError):
        load_ts_from_file(None, None)


# ---------------------------------------------------------------------------
# dataframe_to_time_series
# ---------------------------------------------------------------------------


def test_dataframe_to_time_series_single_column() -> None:
    df = pd.DataFrame([1.0, 2.0, 3.0])
    series = dataframe_to_time_series(df)
    assert list(series) == [1.0, 2.0, 3.0]


def test_dataframe_to_time_series_multi_column_raises() -> None:
    """Raises ValueError when the DataFrame has more than one column."""
    df = pd.DataFrame([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(ValueError, match="exactly one column"):
        dataframe_to_time_series(df)


# ---------------------------------------------------------------------------
# dataframe_to_scenario_series
# ---------------------------------------------------------------------------


def test_dataframe_to_scenario_series_single_row() -> None:
    df = pd.DataFrame([[10.0, 20.0, 30.0]])
    arr = dataframe_to_scenario_series(df)
    assert list(arr) == [10.0, 20.0, 30.0]


def test_dataframe_to_scenario_series_multi_row_raises() -> None:
    """Raises ValueError when the DataFrame has more than one row."""
    df = pd.DataFrame([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(ValueError, match="exactly one line"):
        dataframe_to_scenario_series(df)


# ---------------------------------------------------------------------------
# Data structure get_value error paths
# ---------------------------------------------------------------------------


def test_time_series_data_requires_timestep() -> None:
    """TimeSeriesData.get_value raises KeyError when timestep is None."""
    ts = TimeSeriesData(pd.Series([1.0, 2.0, 3.0]))
    with pytest.raises(KeyError):
        ts.get_value(None, None)


def test_scenario_series_data_requires_scenario() -> None:
    """ScenarioSeriesData.get_value raises KeyError when scenario is None."""
    ss = ScenarioSeriesData(np.array([10.0, 20.0]))
    with pytest.raises(KeyError):
        ss.get_value([0], None)


def test_time_scenario_series_data_requires_timestep() -> None:
    """TimeScenarioSeriesData.get_value raises KeyError when timestep is None."""
    df = pd.DataFrame([[1.0, 2.0], [3.0, 4.0]])
    tss = TimeScenarioSeriesData(df)
    with pytest.raises(KeyError):
        tss.get_value(None, np.array([0]))


def test_time_scenario_series_data_requires_scenario() -> None:
    """TimeScenarioSeriesData.get_value raises KeyError when scenario is None."""
    df = pd.DataFrame([[1.0, 2.0], [3.0, 4.0]])
    tss = TimeScenarioSeriesData(df)
    with pytest.raises(KeyError):
        tss.get_value([0], None)


# ---------------------------------------------------------------------------
# _build_data error paths
# ---------------------------------------------------------------------------


def test_build_data_str_not_time_not_scenario_raises(tmp_path: Path) -> None:
    """String param value with neither flag set raises ValueError."""
    (tmp_path / "series.txt").write_text("1 2\n")
    with pytest.raises(ValueError, match="float value is expected"):
        _build_data(
            time_dependent=False,
            scenario_dependent=False,
            param_value="series",
            timeseries_dir=tmp_path,
        )


def test_build_data_float_time_dependent_raises() -> None:
    """Float param value with time_dependent=True raises ValueError."""
    with pytest.raises(ValueError, match="timeseries name is expected"):
        _build_data(
            time_dependent=True,
            scenario_dependent=False,
            param_value=5.0,
            timeseries_dir=None,
        )


def test_build_data_float_scenario_dependent_raises() -> None:
    """Float param value with scenario_dependent=True raises ValueError."""
    with pytest.raises(ValueError, match="timeseries name is expected"):
        _build_data(
            time_dependent=False,
            scenario_dependent=True,
            param_value=5.0,
            timeseries_dir=None,
        )


# ---------------------------------------------------------------------------
# build_data_base — scenario_group priority
# ---------------------------------------------------------------------------

_SYSTEM_WITH_PARAM_GROUP = """\
system:
  model-libraries: basic
  components:
    - id: G
      model: basic.generator
      scenario-group: component-group
      parameters:
        - id: cost
          value: 0
        - id: p_max
          scenario-dependent: true
          scenario-group: param-group
          value: series
"""


def test_build_data_base_param_group_overrides_component_group(
    tmp_path: Path,
) -> None:
    """Parameter-level scenario_group takes precedence over component-level group."""
    (tmp_path / "series.txt").write_text("100 200\n")
    sb = ScenarioBuilder()
    db = build_data_base(
        parse_yaml_system(io.StringIO(_SYSTEM_WITH_PARAM_GROUP)),
        tmp_path,
        scenario_builder=sb,
    )
    from gems_craft.study.data import ComponentParameterIndex

    # p_max has param-group; cost has component-group (constant so group is irrelevant)
    idx_pmax = ComponentParameterIndex("G", "p_max")
    assert db._entries[idx_pmax].scenario_group == "param-group"

    idx_cost = ComponentParameterIndex("G", "cost")
    assert db._entries[idx_cost].scenario_group == "component-group"


# ---------------------------------------------------------------------------
# DataBase.get_values — no ScenarioBuilder path
# ---------------------------------------------------------------------------


def test_database_get_values_no_builder_passes_mc_through() -> None:
    """Without a ScenarioBuilder mc_scenarios are used as col indices directly."""
    db = DataBase()  # no scenario_builder
    db.add_data("C", "param", ScenarioSeriesData(np.array([10.0, 20.0, 30.0])))
    result = db.get_values("C", "param", timesteps=None, mc_scenarios=[2, 0, 1])
    assert list(result) == [30.0, 10.0, 20.0]


def test_database_get_values_mc_scenarios_none() -> None:
    """mc_scenarios=None keeps cols=None (used for time-only or constant data)."""
    db = DataBase()
    db.add_data("C", "param", ConstantData(42.0))
    result = db.get_values("C", "param", timesteps=None, mc_scenarios=None)
    assert result == 42.0


# ---------------------------------------------------------------------------
# DataBase.get_value — scalar path
# ---------------------------------------------------------------------------


def test_database_get_value_constant_returns_scalar() -> None:
    """get_value on ConstantData returns a plain float, not a numpy array."""
    db = DataBase()
    db.add_data("C", "val", ConstantData(7.5))
    from gems_craft.study.data import ComponentParameterIndex

    result = db.get_value(ComponentParameterIndex("C", "val"), 0, 0)
    assert result == 7.5
    assert not isinstance(result, np.ndarray)


def test_database_get_data_missing_key_raises() -> None:
    """get_data raises KeyError for an unknown (component, parameter) pair."""
    db = DataBase()
    with pytest.raises(KeyError):
        db.get_data("unknown", "param")


# ---------------------------------------------------------------------------
# DataBase.get_values — time series that do not exist
# ---------------------------------------------------------------------------

_SYSTEM_WITH_WIND = """\
system:
  model-libraries: basic
  components:
    - id: wind_farm
      model: basic.generator
      scenario-group: wind
      parameters:
        - id: p_max
          time-dependent: true
          scenario-dependent: true
          value: wind_data
"""


def _wind_database(tmp_path: Path, scenario_builder_lines: str) -> DataBase:
    """wind_farm.p_max reads wind_data, which has 4 time series."""
    (tmp_path / "wind_data.txt").write_text("1 2 3 4\n5 6 7 8\n")
    sb_path = tmp_path / "modeler-scenariobuilder.dat"
    sb_path.write_text(scenario_builder_lines)
    return build_data_base(
        parse_yaml_system(io.StringIO(_SYSTEM_WITH_WIND)),
        tmp_path,
        scenario_builder=ScenarioBuilder.load(sb_path),
    )


def test_database_missing_time_series_set_by_scenario_builder(
    tmp_path: Path,
) -> None:
    db = _wind_database(tmp_path, "wind, 0 = 1\nwind, 1 = 5\n")

    with pytest.raises(ValueError) as error:
        db.get_values("wind_farm", "p_max", [0], [0, 1])
    assert str(error.value) == (
        "Component 'wind_farm', parameter 'p_max', scenario 1: time series 5 "
        "does not exist in 'wind_data', which has 4 time series "
        "(set by modeler-scenariobuilder.dat, group 'wind')."
    )


def test_database_missing_time_series_from_default_lists_every_scenario() -> None:
    db = DataBase()
    db.add_data(
        "wind_farm",
        "p_max",
        TimeScenarioSeriesData(pd.DataFrame([[1.0, 2.0, 3.0, 4.0]])),
        series_name="wind_data",
    )

    with pytest.raises(ValueError) as error:
        db.get_values("wind_farm", "p_max", [0], [3, 4, 5])
    assert str(error.value) == (
        "Component 'wind_farm', parameter 'p_max', scenarios 4, 5: time series "
        "5, 6 do not exist in 'wind_data', which has 4 time series "
        "(default: scenario n uses time series n+1)."
    )


def test_database_missing_time_series_of_scenario_only_data() -> None:
    db = DataBase()
    db.add_data("C", "param", ScenarioSeriesData(np.array([10.0, 20.0])))

    with pytest.raises(ValueError, match="scenario 2: time series 3 does not exist"):
        db.get_values("C", "param", timesteps=None, mc_scenarios=[2])


def test_database_last_time_series_is_read(tmp_path: Path) -> None:
    db = _wind_database(tmp_path, "wind, 0 = 4\n")

    assert db.get_values("wind_farm", "p_max", [0, 1], [0]).tolist() == [[4.0], [8.0]]


def test_database_time_only_data_ignores_the_scenarios() -> None:
    db = DataBase()
    db.add_data("C", "param", TimeSeriesData(pd.Series([1.0, 2.0])))

    result = db.get_values("C", "param", timesteps=[0, 1], mc_scenarios=[0, 7])
    assert result.tolist() == [[1.0, 1.0], [2.0, 2.0]]


def test_database_index_error_not_about_time_series_is_kept() -> None:
    """A time step out of range is not explained as a missing time series."""
    db = DataBase()
    db.add_data("C", "param", TimeScenarioSeriesData(pd.DataFrame([[1.0, 2.0]])))

    with pytest.raises(IndexError):
        db.get_values("C", "param", timesteps=[5], mc_scenarios=[0])


@pytest.mark.parametrize(
    "values, expected",
    [
        pytest.param([4], "4", id="one"),
        pytest.param([4, 5], "4, 5", id="two-in-a-row"),
        pytest.param(list(range(4, 1000)), "4–999", id="range"),
        pytest.param(
            list(range(50, 100)) + list(range(200, 300)),
            "50–99, 200–299",
            id="two-ranges",
        ),
        pytest.param([1, 2, 3, 5, 6, 10], "1–3, 5, 6, 10", id="mixed"),
        pytest.param(
            list(range(1, 1000, 2)),
            "1, 3, 5, 7, 9, 11, 13, 15, 17, 19, … (500 scenarios)",
            id="capped",
        ),
    ],
)
def test_compact_numbers(values: list, expected: str) -> None:
    assert compact_numbers(values, "scenarios") == expected


def test_database_missing_time_series_of_many_scenarios_as_a_range() -> None:
    db = DataBase()
    db.add_data(
        "wind_farm",
        "p_max",
        ScenarioSeriesData(np.ones(4)),
        series_name="wind_data",
    )

    with pytest.raises(ValueError) as error:
        db.get_values("wind_farm", "p_max", None, list(range(1000)))
    assert str(error.value) == (
        "Component 'wind_farm', parameter 'p_max', scenarios 4–999: time series "
        "5–1000 do not exist in 'wind_data', which has 4 time series "
        "(default: scenario n uses time series n+1)."
    )


def test_database_missing_time_series_shared_by_scenarios_is_listed_once(
    tmp_path: Path,
) -> None:
    db = _wind_database(
        tmp_path, "wind, 0 = 1\nwind, 1 = 7\nwind, 2 = 12\nwind, 3 = 7\n"
    )

    with pytest.raises(ValueError) as error:
        db.get_values("wind_farm", "p_max", [0], [0, 1, 2, 3])
    assert str(error.value) == (
        "Component 'wind_farm', parameter 'p_max', scenarios 1–3: time series "
        "7, 12 do not exist in 'wind_data', which has 4 time series "
        "(set by modeler-scenariobuilder.dat, group 'wind')."
    )


@pytest.mark.parametrize(
    "cached, scenarios",
    [(None, [-1]), ([0, 1, 2], [-1]), (None, [-1, 0])],
    ids=["fresh", "after-a-call", "with-a-valid-one"],
)
def test_check_time_series_reports_a_negative_scenario(
    tmp_path: Path, cached: Optional[list], scenarios: list
) -> None:
    """The same error whatever the scenario builder has cached: a negative
    scenario would read its cache from the end."""
    db = _wind_database(tmp_path, "wind, 0 = 3\nwind, 1 = 2\n")
    if cached is not None:
        db.get_values("wind_farm", "p_max", [0], cached)

    assert db.check_time_series("wind_farm", "p_max", scenarios) == [
        "MC scenarios start at 0, got -1."
    ]


def test_check_scenario_ids() -> None:
    check_scenario_ids([])
    check_scenario_ids([0, 3])
    with pytest.raises(ValueError, match=r"^MC scenarios start at 0, got -3, -1\.$"):
        check_scenario_ids([2, -1, -3, -1])


def test_database_one_missing_time_series_for_many_scenarios() -> None:
    """Every odd scenario is set to time series 9, which does not exist."""
    columns = np.array([8 if s % 2 else 0 for s in range(1000)])
    db = DataBase(ScenarioBuilder(_group_arrays={"g": columns}))
    db.add_data(
        "C",
        "param",
        ScenarioSeriesData(np.ones(4)),
        scenario_group="g",
        series_name="data",
    )

    with pytest.raises(ValueError) as error:
        db.get_values("C", "param", None, list(range(1000)))
    assert (
        "scenarios 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, … (500 scenarios): "
        "time series 9 does not exist in 'data'"
    ) in str(error.value)


def test_database_missing_time_series_for_a_scenario_without_line(
    tmp_path: Path,
) -> None:
    """A scenario without a line in its group uses the default, and says so."""
    db = _wind_database(tmp_path, "wind, 0 = 1\nwind, 1 = 2\n")

    with pytest.raises(ValueError) as error:
        db.get_values("wind_farm", "p_max", [0], list(range(6)))
    assert str(error.value) == (
        "Component 'wind_farm', parameter 'p_max', scenarios 4, 5: time series "
        "5, 6 do not exist in 'wind_data', which has 4 time series "
        "(default: scenario n uses time series n+1)."
    )


def test_database_missing_time_series_from_the_file_and_the_default(
    tmp_path: Path,
) -> None:
    """One message per source, so that each says what to fix."""
    db = _wind_database(tmp_path, "wind, 0 = 7\n")

    with pytest.raises(ValueError) as error:
        db.get_values("wind_farm", "p_max", [0], list(range(6)))
    assert str(error.value).splitlines() == [
        "Component 'wind_farm', parameter 'p_max', scenario 0: time series 7 "
        "does not exist in 'wind_data', which has 4 time series "
        "(set by modeler-scenariobuilder.dat, group 'wind').",
        "Component 'wind_farm', parameter 'p_max', scenarios 4, 5: time series "
        "5, 6 do not exist in 'wind_data', which has 4 time series "
        "(default: scenario n uses time series n+1).",
    ]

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

import warnings

import numpy as np
import pytest

from gems_craft.optim_config.parsing import ScenarioScopeConfig

# ---------------------------------------------------------------------------
# Inline form — include only
# ---------------------------------------------------------------------------


def test_include_single_int() -> None:
    cfg = ScenarioScopeConfig(include=[0])
    assert cfg.scenario_ids == [0]


def test_include_multiple_ints() -> None:
    cfg = ScenarioScopeConfig(include=[0, 2, 4])
    assert cfg.scenario_ids == [0, 2, 4]


def test_include_range_string() -> None:
    cfg = ScenarioScopeConfig(include=["0-4"])
    assert cfg.scenario_ids == [0, 1, 2, 3, 4]


def test_include_mixed_ints_and_ranges() -> None:
    cfg = ScenarioScopeConfig(include=["0-2", 4, "7-9"])
    assert cfg.scenario_ids == [0, 1, 2, 4, 7, 8, 9]


def test_include_deduplicates_overlapping_entries() -> None:
    cfg = ScenarioScopeConfig(include=["0-4", 2, "3-5"])
    assert cfg.scenario_ids == [0, 1, 2, 3, 4, 5]


def test_include_output_is_sorted_ascending() -> None:
    cfg = ScenarioScopeConfig(include=[4, 1, 7, 0])
    assert cfg.scenario_ids == [0, 1, 4, 7]


# ---------------------------------------------------------------------------
# Inline form — include + exclude
# ---------------------------------------------------------------------------


def test_exclude_ints_from_include() -> None:
    cfg = ScenarioScopeConfig(include=["0-9"], exclude=[2, 6])
    assert cfg.scenario_ids == [0, 1, 3, 4, 5, 7, 8, 9]


def test_exclude_range_from_include() -> None:
    cfg = ScenarioScopeConfig(include=["0-9"], exclude=["3-5"])
    assert cfg.scenario_ids == [0, 1, 2, 6, 7, 8, 9]


def test_exclude_mixed_from_include() -> None:
    cfg = ScenarioScopeConfig(include=["0-9"], exclude=["1-3", 7])
    assert cfg.scenario_ids == [0, 4, 5, 6, 8, 9]


def test_exclude_all_leaves_empty_list() -> None:
    cfg = ScenarioScopeConfig(include=["0-2"], exclude=["0-2"])
    assert cfg.scenario_ids == []


def test_exclude_orphan_raises_warning() -> None:
    cfg = ScenarioScopeConfig(include=[0, 1], exclude=[4])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = cfg.scenario_ids
    assert result == [0, 1]
    assert len(caught) == 1
    assert "4" in str(caught[0].message)


def test_exclude_without_any_base_raises() -> None:
    with pytest.raises(ValueError, match="'exclude' requires 'include'"):
        ScenarioScopeConfig(exclude=[0])


# ---------------------------------------------------------------------------
# Inline form — validation errors
# ---------------------------------------------------------------------------


def test_include_negative_index_raises() -> None:
    with pytest.raises(ValueError, match=">= 0"):
        ScenarioScopeConfig(include=[-1]).scenario_ids


def test_include_zero_is_valid() -> None:
    cfg = ScenarioScopeConfig(include=[0])
    assert cfg.scenario_ids == [0]


def test_include_invalid_range_format_raises() -> None:
    with pytest.raises(ValueError, match="Invalid entry"):
        ScenarioScopeConfig(include=["abc"]).scenario_ids


def test_include_reversed_range_raises() -> None:
    with pytest.raises(ValueError, match="start must be <= end"):
        ScenarioScopeConfig(include=["5-3"]).scenario_ids


# ---------------------------------------------------------------------------
# Default behaviour (no include)
# ---------------------------------------------------------------------------


def test_default_returns_single_scenario_zero() -> None:
    cfg = ScenarioScopeConfig()
    assert cfg.scenario_ids == [0]


# ---------------------------------------------------------------------------
# YAML round-trip via OptimConfig
# ---------------------------------------------------------------------------


def test_yaml_inline_include_only() -> None:
    from gems_craft.optim_config.parsing import OptimConfig

    cfg = OptimConfig.model_validate({"scenario-scope": {"include": ["0-2", 4]}})
    assert cfg.scenario_scope.scenario_ids == [0, 1, 2, 4]


def test_yaml_inline_include_exclude() -> None:
    from gems_craft.optim_config.parsing import OptimConfig

    cfg = OptimConfig.model_validate(
        {"scenario-scope": {"include": ["0-4"], "exclude": [2]}}
    )
    assert cfg.scenario_scope.scenario_ids == [0, 1, 3, 4]


def test_yaml_nb_scenarios_rejected() -> None:
    from gems_craft.optim_config.parsing import OptimConfig

    with pytest.raises(ValueError):
        OptimConfig.model_validate({"scenario-scope": {"nb-scenarios": 1}})


# ---------------------------------------------------------------------------
# String integer entries
# ---------------------------------------------------------------------------


def test_include_string_integer_accepted() -> None:
    cfg = ScenarioScopeConfig(include=["4"])
    assert cfg.scenario_ids == [4]


def test_include_string_zero_accepted() -> None:
    cfg = ScenarioScopeConfig(include=["0"])
    assert cfg.scenario_ids == [0]


def test_include_string_integer_mixed_with_range() -> None:
    cfg = ScenarioScopeConfig(include=["0-2", "4", "7"])
    assert cfg.scenario_ids == [0, 1, 2, 4, 7]


def test_exclude_string_integer_accepted() -> None:
    cfg = ScenarioScopeConfig(include=["0-4"], exclude=["2"])
    assert cfg.scenario_ids == [0, 1, 3, 4]


# ---------------------------------------------------------------------------
# Boolean values rejected
# ---------------------------------------------------------------------------


def test_include_boolean_raises() -> None:
    with pytest.raises(ValueError, match="boolean"):
        ScenarioScopeConfig(include=[True]).scenario_ids


def test_exclude_boolean_raises() -> None:
    with pytest.raises(ValueError, match="boolean"):
        ScenarioScopeConfig(include=[0, 1], exclude=[False]).scenario_ids


# ---------------------------------------------------------------------------
# scenario_ids computed and stored only once
# ---------------------------------------------------------------------------


def test_scenario_ids_cached_inline() -> None:
    cfg = ScenarioScopeConfig(include=["0-4"])
    first = cfg.scenario_ids
    second = cfg.scenario_ids
    assert first is second


# ---------------------------------------------------------------------------
# validate_optim_config — ScenarioBuilder cross-check
# ---------------------------------------------------------------------------


def test_validate_optim_config_warns_for_scenarios_without_line() -> None:
    import numpy as np

    from gems_craft.optim_config.parsing import OptimConfig
    from gems_craft.optim_config.validation import validate_optim_config
    from gems_craft.study.scenario_builder import ScenarioBuilder
    from gems_craft.study.system import System

    config = OptimConfig.model_validate(
        {"scenario-scope": {"include": ["0-4"]}}  # scenarios 0,1,2,3,4
    )
    # ScenarioBuilder has lines for scenarios 0, 1, 2 of group "load"
    sb = ScenarioBuilder(_group_arrays={"load": np.array([0, 1, 0])})
    system = System(id="test")

    with pytest.warns(UserWarning) as record:
        validate_optim_config(config, system, sb)
    assert [str(w.message) for w in record] == [
        "Scenario group 'load': scenarios 3, 4 have no line in "
        "modeler-scenariobuilder.dat and use the default "
        "(scenario n uses time series n+1)."
    ]


def test_validate_optim_config_scenario_builder_accepts_valid_scenario_ids() -> None:
    import numpy as np

    from gems_craft.optim_config.parsing import OptimConfig
    from gems_craft.optim_config.validation import validate_optim_config
    from gems_craft.study.scenario_builder import ScenarioBuilder
    from gems_craft.study.system import System

    config = OptimConfig.model_validate(
        {"scenario-scope": {"include": ["0-2"]}}  # scenarios 0,1,2
    )
    sb = ScenarioBuilder(_group_arrays={"load": np.array([0, 1, 0])})
    system = System(id="test")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        validate_optim_config(config, system, sb)  # no error, no warning


@pytest.mark.parametrize(
    "scope",
    [
        pytest.param({"include": ["0-2"], "exclude": ["0-2"]}, id="all-excluded"),
        pytest.param({"include": []}, id="empty-include"),
    ],
)
def test_validate_optim_config_rejects_an_empty_scenario_scope(scope: dict) -> None:
    from gems_craft.optim_config.parsing import OptimConfig
    from gems_craft.optim_config.validation import validate_optim_config
    from gems_craft.study.system import System

    config = OptimConfig.model_validate({"scenario-scope": scope})

    with pytest.raises(ValueError, match="selects no scenario"):
        validate_optim_config(config, System(id="test"))


# ---------------------------------------------------------------------------
# validate_optim_config — time series of the scenario-dependent parameters
# ---------------------------------------------------------------------------


def _wind_system_and_database() -> tuple:
    """wind_farm.p_max is scenario-dependent with 4 time series;
    wind_farm.cost is time-dependent only, with 1 column."""
    import numpy as np
    import pandas as pd

    from gems_craft.expression.indexing_structure import IndexingStructure
    from gems_craft.model.model import model
    from gems_craft.model.parameter import float_parameter
    from gems_craft.study.data import (
        DataBase,
        TimeScenarioSeriesData,
        TimeSeriesData,
    )
    from gems_craft.study.system import System, create_component

    wind = model(
        id="wind",
        parameters=[
            float_parameter("p_max", IndexingStructure(time=True, scenario=True)),
            float_parameter("cost", IndexingStructure(time=True, scenario=False)),
        ],
    )
    system = System(id="test")
    system.add_component(create_component(model=wind, id="wind_farm"))
    database = DataBase()
    database.add_data(
        "wind_farm",
        "p_max",
        TimeScenarioSeriesData(pd.DataFrame(np.ones((2, 4)))),
        series_name="wind_data",
    )
    database.add_data("wind_farm", "cost", TimeSeriesData(pd.Series([1.0, 2.0])))
    return system, database


def test_validate_optim_config_rejects_missing_time_series() -> None:
    from gems_craft.optim_config.parsing import OptimConfig
    from gems_craft.optim_config.validation import validate_optim_config

    config = OptimConfig.model_validate({"scenario-scope": {"include": ["0-5"]}})
    system, database = _wind_system_and_database()

    with pytest.raises(
        ValueError,
        match=r"Component 'wind_farm', parameter 'p_max', scenarios 4, 5: "
        r"time series 5, 6 do not exist in 'wind_data'",
    ):
        validate_optim_config(config, system, None, database)


def test_validate_optim_config_accepts_existing_time_series() -> None:
    from gems_craft.optim_config.parsing import OptimConfig
    from gems_craft.optim_config.validation import validate_optim_config

    config = OptimConfig.model_validate({"scenario-scope": {"include": ["0-3"]}})
    system, database = _wind_system_and_database()

    validate_optim_config(config, system, None, database)  # must not raise


def test_validate_optim_config_warns_only_for_groups_in_use() -> None:
    """A group in the file that no scenario-dependent parameter uses does not
    warn: here 'solar', and 'load', used only by a constant parameter."""
    import pandas as pd

    from gems_craft.expression.indexing_structure import IndexingStructure
    from gems_craft.model.model import model
    from gems_craft.model.parameter import float_parameter
    from gems_craft.optim_config.parsing import OptimConfig
    from gems_craft.optim_config.validation import validate_optim_config
    from gems_craft.study.data import ConstantData, DataBase, TimeScenarioSeriesData
    from gems_craft.study.scenario_builder import ScenarioBuilder
    from gems_craft.study.system import System, create_component

    farm = model(
        id="farm",
        parameters=[
            float_parameter("p_max", IndexingStructure(time=True, scenario=True)),
            float_parameter("cost", IndexingStructure(time=False, scenario=False)),
        ],
    )
    sb = ScenarioBuilder(
        _group_arrays={
            "wind": np.array([1]),
            "load": np.array([0]),
            "solar": np.array([0]),
        }
    )
    database = DataBase(sb)
    system = System(id="test")
    system.add_component(create_component(model=farm, id="north"))
    database.add_data(
        "north",
        "p_max",
        TimeScenarioSeriesData(pd.DataFrame(np.ones((2, 4)))),
        scenario_group="wind",
    )
    database.add_data("north", "cost", ConstantData(1), scenario_group="load")
    config = OptimConfig.model_validate({"scenario-scope": {"include": ["0-2"]}})

    with pytest.warns(UserWarning) as record:
        validate_optim_config(config, system, sb, database)
    assert [str(w.message) for w in record] == [
        "Scenario group 'wind': scenarios 1, 2 have no line in "
        "modeler-scenariobuilder.dat and use the default "
        "(scenario n uses time series n+1)."
    ]


def test_validate_optim_config_rejects_a_group_not_in_the_scenario_builder() -> None:
    """Reported once before the run, though two components use the group."""
    import pandas as pd

    from gems_craft.expression.indexing_structure import IndexingStructure
    from gems_craft.model.model import model
    from gems_craft.model.parameter import float_parameter
    from gems_craft.optim_config.parsing import OptimConfig
    from gems_craft.optim_config.validation import validate_optim_config
    from gems_craft.study.data import DataBase, TimeScenarioSeriesData
    from gems_craft.study.scenario_builder import ScenarioBuilder
    from gems_craft.study.system import System, create_component

    wind = model(
        id="wind",
        parameters=[
            float_parameter("p_max", IndexingStructure(time=True, scenario=True))
        ],
    )
    system = System(id="test")
    database = DataBase(ScenarioBuilder(_group_arrays={"wind": np.array([0])}))
    for component_id in ("north", "south"):
        system.add_component(create_component(model=wind, id=component_id))
        database.add_data(
            component_id,
            "p_max",
            TimeScenarioSeriesData(pd.DataFrame(np.ones((2, 4)))),
            scenario_group="wnd",
        )
    config = OptimConfig.model_validate({"scenario-scope": {"include": ["0-1"]}})

    with pytest.raises(ValueError) as error:
        validate_optim_config(config, system, None, database)
    assert str(error.value).count("Scenario group 'wnd' is not defined") == 1

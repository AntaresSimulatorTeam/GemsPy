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

import pytest

from gems_craft.expression.expression import literal, param, var
from gems_craft.expression.indexing_structure import IndexingStructure
from gems_craft.model import float_parameter, float_variable, model
from gems_craft.study import ConstantData, DataBase, Study, System, create_component
from gems_runner.simulation import TimeBlock, build_problem


def _study() -> Study:
    plant = model(
        id="PLANT",
        parameters=[float_parameter("cost", IndexingStructure(False, False))],
        variables=[
            float_variable("gen", lower_bound=literal(0), upper_bound=literal(10))
        ],
        objective_contributions={
            "operational": (param("cost") * var("gen")).time_sum().expec()
        },
    )
    database = DataBase()
    database.add_data("P", "cost", ConstantData(1))
    system = System("scenario_ids")
    system.add_component(create_component(model=plant, id="P"))
    return Study(system, database)


def test_build_problem_rejects_a_negative_scenario() -> None:
    with pytest.raises(ValueError, match=r"^MC scenarios start at 0, got -1\.$"):
        build_problem(_study(), TimeBlock(1, [0, 1]), [0, -1])

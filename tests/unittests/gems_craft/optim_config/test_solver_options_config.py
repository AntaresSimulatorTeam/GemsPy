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

from pathlib import Path

from gems_craft.optim_config.parsing import SolverOptionsConfig, load_optim_config


def test_warm_start_heuristic_is_off_by_default() -> None:
    assert SolverOptionsConfig().warm_start_heuristic is False


def test_warm_start_heuristic_is_read_from_the_file(tmp_path: Path) -> None:
    config_path = tmp_path / "optim-config.yml"
    config_path.write_text("solver-options:\n  warm-start-heuristic: true\n")

    config = load_optim_config(config_path)

    assert config is not None
    assert config.solver_options.warm_start_heuristic is True

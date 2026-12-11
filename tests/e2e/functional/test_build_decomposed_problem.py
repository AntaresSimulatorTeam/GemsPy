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

"""
Tests for the files of a Benders decomposition.

Each study directory contains:
  - input/system.yml           : network and component definitions
  - input/model-libraries/     : model library YAML files
  - input/optim-config.yml     : decomposition configuration
  - expected_outputs/          : expected MPS of the master and of each
                                 subproblem, and expected structure.txt

The test builds the decomposed problems from the input files, writes them with
write_benders_files, and asserts that the produced files match
expected_outputs byte-for-byte.
"""

from pathlib import Path

import pytest

from gems_craft.optim_config.parsing import load_optim_config
from gems_craft.optim_config.validation import validate_optim_config
from gems_craft.study import Study
from gems_runner.main.main import input_database, input_libs, input_system
from gems_runner.simulation import build_benders_problems, write_benders_files

STUDIES_DIR = Path(__file__).parent / "studies"
STUDY_IDS = ["13_1", "13_2"]


@pytest.mark.parametrize("study_id", STUDY_IDS)
def test_study_files_match_expected(study_id: str, tmp_path: Path) -> None:
    study_dir = STUDIES_DIR / study_id
    input_dir = study_dir / "input"
    expected_dir = study_dir / "expected_outputs"

    lib_dict = input_libs(sorted((input_dir / "model-libraries").glob("*.yml")))
    system_path = input_dir / "system.yml"
    system = input_system(system_path, lib_dict)
    database = input_database(system_path, timeseries_path=None)

    optim_config = load_optim_config(input_dir / "optim-config.yml")
    assert optim_config is not None, f"optim-config.yml not found in {input_dir}"
    validate_optim_config(optim_config, system)

    benders = build_benders_problems(Study(system, database), optim_config, [0])
    write_benders_files(benders, tmp_path)

    generated = sorted(p.name for p in tmp_path.iterdir())
    assert generated == sorted(p.name for p in expected_dir.iterdir())
    for name in generated:
        assert (tmp_path / name).read_text() == (expected_dir / name).read_text(), (
            f"[{study_id}] {name} mismatch.\n"
            f"Generated:\n{(tmp_path / name).read_text()}\n"
            f"Expected:\n{(expected_dir / name).read_text()}"
        )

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

"""Files of a Benders decomposition: one MPS per problem and ``structure.txt``."""

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, List

if TYPE_CHECKING:
    from gems_runner.simulation.decomposition import BendersProblems


@dataclass(frozen=True)
class CouplingRow:
    """A single entry in the Benders structure file: a coupling instance and
    its column in one problem."""

    problem_id: str
    variable_name: str
    column: int


def _format_row(row: CouplingRow) -> str:
    # The leading spaces keep the fields apart when a value is wider than its column.
    return (
        f"{row.problem_id:>24}"
        f"{' ' + row.variable_name:>48}"
        f"{' ' + str(row.column):>9}"
    )


def build_couplings(benders: "BendersProblems") -> List[CouplingRow]:
    """One row per (problem, coupling instance present in the problem)."""
    return [
        CouplingRow(part.name, name, column)
        for part in [benders.master, *benders.subproblems]
        for column, name in sorted(part.couplings.items())
    ]


def dump_couplings(rows: List[CouplingRow], output_dir: Path) -> None:
    """Write ``structure.txt`` to *output_dir*."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "structure.txt").write_text(
        "\n".join(_format_row(row) for row in rows) + "\n"
    )


def write_benders_files(benders: "BendersProblems", output_dir: Path) -> None:
    """Write ``<problem>.mps`` for the master and each subproblem, and
    ``structure.txt``, to *output_dir*."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for part in [benders.master, *benders.subproblems]:
        part.to_highspy().writeModel(str(output_dir / f"{part.name}.mps"))
    dump_couplings(build_couplings(benders), output_dir)

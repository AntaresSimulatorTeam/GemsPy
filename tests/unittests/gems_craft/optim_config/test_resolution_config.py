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

from pathlib import Path
from typing import Any, Dict

import pytest
from pydantic import ValidationError

from gems_craft.optim_config.parsing import (
    OptimConfig,
    ResolutionConfig,
    ResolutionMode,
    load_optim_config,
)

# ---------------------------------------------------------------------------
# Defaults and parsing
# ---------------------------------------------------------------------------


def test_defaults() -> None:
    cfg = ResolutionConfig()
    assert cfg.mode == ResolutionMode.FRONTAL
    assert cfg.block_length is None
    assert cfg.block_overlap == 0
    assert cfg.carry_over_length is None
    assert cfg.effective_carry_over_length == 0


def test_kebab_case_aliases() -> None:
    cfg = ResolutionConfig.model_validate(
        {
            "mode": "sequential-subproblems",
            "block-length": 168,
            "block-overlap": 24,
            "carry-over-length": 12,
        }
    )
    assert cfg.block_length == 168
    assert cfg.block_overlap == 24
    assert cfg.carry_over_length == 12


def test_block_length_required_for_windowed_modes() -> None:
    with pytest.raises(ValidationError, match="block_length"):
        ResolutionConfig(mode=ResolutionMode.SEQUENTIAL_SUBPROBLEMS)


# ---------------------------------------------------------------------------
# effective_carry_over_length resolution
# ---------------------------------------------------------------------------


def test_carry_over_defaults_to_block_overlap() -> None:
    cfg = ResolutionConfig(
        mode=ResolutionMode.SEQUENTIAL_SUBPROBLEMS,
        block_length=168,
        block_overlap=24,
    )
    assert cfg.carry_over_length is None
    assert cfg.effective_carry_over_length == 24


def test_explicit_zero_is_distinct_from_unset() -> None:
    cfg = ResolutionConfig(
        mode=ResolutionMode.SEQUENTIAL_SUBPROBLEMS,
        block_length=168,
        block_overlap=24,
        carry_over_length=0,
    )
    assert cfg.carry_over_length == 0
    assert cfg.effective_carry_over_length == 0


def test_partial_carry_over() -> None:
    cfg = ResolutionConfig(
        mode=ResolutionMode.SEQUENTIAL_SUBPROBLEMS,
        block_length=10,
        block_overlap=4,
        carry_over_length=3,
    )
    assert cfg.effective_carry_over_length == 3


# ---------------------------------------------------------------------------
# block-overlap validation
# ---------------------------------------------------------------------------


def test_negative_block_overlap_rejected() -> None:
    with pytest.raises(ValidationError, match="'block-overlap' must be >= 0"):
        ResolutionConfig(
            mode=ResolutionMode.SEQUENTIAL_SUBPROBLEMS,
            block_length=10,
            block_overlap=-1,
        )


def test_block_overlap_equal_to_block_length_rejected() -> None:
    with pytest.raises(ValidationError, match="must be < 'block-length'"):
        ResolutionConfig(
            mode=ResolutionMode.SEQUENTIAL_SUBPROBLEMS,
            block_length=10,
            block_overlap=10,
        )


def test_block_overlap_greater_than_block_length_rejected() -> None:
    with pytest.raises(ValidationError, match="must be < 'block-length'"):
        ResolutionConfig(
            mode=ResolutionMode.SEQUENTIAL_SUBPROBLEMS,
            block_length=10,
            block_overlap=11,
        )


# ---------------------------------------------------------------------------
# smallest_overlap
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("block_overlap", [0, 1, 4, 9])
def test_smallest_overlap_is_block_overlap(block_overlap: int) -> None:
    cfg = ResolutionConfig(
        mode=ResolutionMode.SEQUENTIAL_SUBPROBLEMS,
        block_length=10,
        block_overlap=block_overlap,
    )
    assert cfg.smallest_overlap == block_overlap


def test_smallest_overlap_outside_sequential_is_zero() -> None:
    assert ResolutionConfig().smallest_overlap == 0
    assert (
        ResolutionConfig(
            mode=ResolutionMode.PARALLEL_SUBPROBLEMS, block_length=10
        ).smallest_overlap
        == 0
    )


# ---------------------------------------------------------------------------
# carry-over-length validation
# ---------------------------------------------------------------------------


def test_negative_carry_over_length_rejected() -> None:
    with pytest.raises(ValidationError, match="'carry-over-length' must be >= 0"):
        ResolutionConfig(
            mode=ResolutionMode.SEQUENTIAL_SUBPROBLEMS,
            block_length=10,
            block_overlap=2,
            carry_over_length=-1,
        )


def test_carry_over_length_greater_than_overlap_rejected() -> None:
    with pytest.raises(ValidationError, match="must be <= 'block-overlap'"):
        ResolutionConfig(
            mode=ResolutionMode.SEQUENTIAL_SUBPROBLEMS,
            block_length=10,
            block_overlap=2,
            carry_over_length=3,
        )


def test_carry_over_length_rejected_when_overlap_is_zero() -> None:
    # No special case at block_overlap == 0: any positive carry-over-length
    # is rejected, there is no implicit single-timestep seeding any more.
    with pytest.raises(ValidationError, match="must be <= 'block-overlap'"):
        ResolutionConfig(
            mode=ResolutionMode.SEQUENTIAL_SUBPROBLEMS,
            block_length=10,
            block_overlap=0,
            carry_over_length=1,
        )


def test_carry_over_length_equal_to_overlap_accepted() -> None:
    cfg = ResolutionConfig(
        mode=ResolutionMode.SEQUENTIAL_SUBPROBLEMS,
        block_length=10,
        block_overlap=4,
        carry_over_length=4,
    )
    assert cfg.effective_carry_over_length == 4


# ---------------------------------------------------------------------------
# Sequential-only fields rejected in other modes
# ---------------------------------------------------------------------------

_NON_SEQUENTIAL_MODES = [
    ResolutionMode.FRONTAL,
    ResolutionMode.PARALLEL_SUBPROBLEMS,
    ResolutionMode.BENDERS_DECOMPOSITION,
]


@pytest.mark.parametrize("mode", _NON_SEQUENTIAL_MODES)
def test_block_overlap_rejected_outside_sequential(mode: ResolutionMode) -> None:
    with pytest.raises(ValidationError, match="'block-overlap' only applies to mode"):
        ResolutionConfig(mode=mode, block_length=10, block_overlap=2)


@pytest.mark.parametrize("mode", _NON_SEQUENTIAL_MODES)
def test_carry_over_length_rejected_outside_sequential(mode: ResolutionMode) -> None:
    with pytest.raises(
        ValidationError, match="'carry-over-length' only applies to mode"
    ):
        ResolutionConfig(mode=mode, block_length=10, carry_over_length=1)


def test_both_sequential_only_fields_reported_together() -> None:
    with pytest.raises(
        ValidationError,
        match="'block-overlap', 'carry-over-length' only apply to mode",
    ):
        ResolutionConfig(
            mode=ResolutionMode.FRONTAL, block_overlap=2, carry_over_length=1
        )


def test_explicit_zero_block_overlap_rejected_outside_sequential() -> None:
    # The check is on the keys the user wrote, not on their values: an explicit
    # 'block-overlap: 0' is just as ignored as any other value.
    with pytest.raises(ValidationError, match="'block-overlap' only applies to mode"):
        ResolutionConfig(mode=ResolutionMode.FRONTAL, block_overlap=0)


def test_kebab_aliases_are_detected_as_declared() -> None:
    with pytest.raises(ValidationError, match="'block-overlap' only applies to mode"):
        ResolutionConfig.model_validate(
            {"mode": "parallel-subproblems", "block-length": 6, "block-overlap": 0}
        )


@pytest.mark.parametrize("mode", _NON_SEQUENTIAL_MODES)
def test_non_sequential_modes_accepted_without_the_fields(mode: ResolutionMode) -> None:
    cfg = ResolutionConfig(mode=mode, block_length=10)
    assert cfg.block_overlap == 0
    assert cfg.effective_carry_over_length == 0


def test_sequential_mode_still_accepts_both_fields() -> None:
    cfg = ResolutionConfig(
        mode=ResolutionMode.SEQUENTIAL_SUBPROBLEMS,
        block_length=10,
        block_overlap=4,
        carry_over_length=2,
    )
    assert cfg.effective_carry_over_length == 2


# ---------------------------------------------------------------------------
# block-schedule: validation and smallest overlap
# ---------------------------------------------------------------------------

# Auctions at 10h, 12h, 15h and 22h every day.
_SCHEDULE = {"period": 24, "starts": [10, 12, 15, 22]}


def _resolution(**fields: Any) -> Dict[str, Any]:
    return {
        "mode": "sequential-subproblems",
        "block-length": 36,
        "block-schedule": _SCHEDULE,
        "carry-over-length": 4,
        **fields,
    }


def _error(resolution: Dict[str, Any], **config: Any) -> str:
    """The message of the single error refusing the config."""
    with pytest.raises(ValidationError) as excinfo:
        OptimConfig.model_validate({"resolution": resolution, **config})
    (error,) = excinfo.value.errors()
    return str(error["msg"])


@pytest.mark.parametrize(
    "schedule",
    [
        _SCHEDULE,
        # An invalid schedule is reported as out of place, not as invalid.
        {"period": 24, "starts": []},
    ],
)
def test_block_schedule_rejected_outside_sequential(schedule: Dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="'block-schedule' only applies"):
        ResolutionConfig.model_validate(
            {"mode": "frontal", "block-length": 36, "block-schedule": schedule}
        )


def test_valid_block_schedule_has_no_error() -> None:
    OptimConfig.model_validate({"resolution": _resolution()})


@pytest.mark.parametrize(
    "fields, message",
    [
        ({"block-overlap": 0}, "cannot be combined"),
        # Not "'block-overlap' (40) must be < 'block-length' (36)".
        ({"block-overlap": 40}, "cannot be combined"),
        # Not about 'block-overlap', which a schedule leaves out.
        ({"block-length": 0}, "'block-length' must be >= 1, got 0"),
        (
            {"block-overlap": 0, "block-schedule": {"period": 24, "starts": []}},
            "cannot be combined: the schedule sets the overlap of each block; "
            "remove 'block-overlap'; 'block-schedule': 'starts' must not be empty",
        ),
        ({"block-schedule": {"period": 0, "starts": [0]}}, "'period' must be >= 1"),
        ({"block-schedule": {"period": 24, "starts": []}}, "must not be empty"),
        ({"block-schedule": {"period": 24, "starts": [10, 24]}}, "in [0, 24)"),
        ({"block-schedule": {"period": 24, "starts": [10, 10]}}, "strictly increasing"),
        # From 22h to 10h the next day is 12 timesteps: more than a block of 10.
        ({"block-length": 10, "carry-over-length": 0}, "in no block"),
        ({"carry-over-length": None}, "'carry-over-length' is required"),
        (
            {"carry-over-length": 25},
            "'carry-over-length' (25) must be <= the smallest overlap of "
            "'block-schedule' (24, between the blocks starting at 22 and 10)",
        ),
    ],
)
def test_invalid_block_schedule(fields: Dict[str, Any], message: str) -> None:
    resolution = {k: v for k, v in _resolution(**fields).items() if v is not None}
    assert message in _error(resolution)


def test_per_variable_lengths_must_fit_in_the_block_schedule() -> None:
    error = _error(
        _resolution(),
        models=[
            {
                "id": "lib.thermal",
                "carry-over": {"variables": [{"id": "on", "length": 25}]},
            }
        ],
    )
    assert "model 'lib.thermal', variable 'on': 'length' (25)" in error


def test_load_optim_config_checks_the_block_schedule(tmp_path: Path) -> None:
    path = tmp_path / "optim-config.yml"
    path.write_text(
        "resolution:\n"
        "  mode: sequential-subproblems\n"
        "  block-length: 36\n"
        "  block-schedule:\n"
        "    period: 24\n"
        "    starts: [10, 12, 15, 22]\n"
    )
    with pytest.raises(ValueError, match="'carry-over-length' is required"):
        load_optim_config(path)


@pytest.mark.parametrize(
    "schedule, expected",
    [
        # 36 minus the largest gap, across the period: 22h -> 10h (12).
        (_SCHEDULE, 24),
        # 36 minus the largest gap, inside the period: 0h -> 20h (20).
        ({"period": 24, "starts": [0, 20]}, 16),
    ],
)
def test_smallest_overlap_of_a_block_schedule(
    schedule: Dict[str, Any], expected: int
) -> None:
    cfg = ResolutionConfig.model_validate(
        _resolution(**{"block-schedule": schedule, "carry-over-length": 0})
    )
    assert cfg.smallest_overlap == expected

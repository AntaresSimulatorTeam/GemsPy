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

import re
import warnings
from collections import Counter
from enum import Enum
from numbers import Integral
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from pydantic import (
    Field,
    PrivateAttr,
    StrictInt,
    ValidationError,
    field_validator,
    model_validator,
)

from gems_craft.study.parsing import HeuristicId
from gems_craft.utils import ModifiedBaseModel, load_yaml


class ElementLocation(str, Enum):
    MASTER = "master"
    SUBPROBLEMS = "subproblems"
    MASTER_AND_SUBPROBLEMS = "master-and-subproblems"


class ElementLocationConfig(ModifiedBaseModel):
    id: str
    location: ElementLocation


class ModelDecompositionConfig(ModifiedBaseModel):
    variables: List[ElementLocationConfig] = Field(default_factory=list)
    constraints: List[ElementLocationConfig] = Field(default_factory=list)
    objective_contributions: List[ElementLocationConfig] = Field(default_factory=list)


class OutOfBoundsMode(str, Enum):
    CYCLIC = "cyclic"
    DROP = "drop"


class OutOfBoundsConstraintConfig(ModifiedBaseModel):
    id: str
    mode: OutOfBoundsMode


class OutOfBoundsProcessingConfig(ModifiedBaseModel):
    constraints: List[OutOfBoundsConstraintConfig] = Field(default_factory=list)


class ModelElementAccessType(str, Enum):
    PARAMETER = "parameter"
    VARIABLE_SOLUTION = "variable-solution"
    VARIABLE_LOWER_BOUND = "variable-lower-bound"
    VARIABLE_UPPER_BOUND = "variable-upper-bound"


class HeuristicElementConfig(ModifiedBaseModel):
    heuristic_element: str
    id: str
    type: ModelElementAccessType


_HEURISTIC_SCHEMA: Dict[HeuristicId, Dict[str, Set[str]]] = {
    HeuristicId.ACCURATE: {
        "inputs": {
            "num_units_on_opt",
            "num_units_max",
            "min_up_duration",
            "min_down_duration",
        },
        "outputs": {"minimum_num_units_on"},
    },
    HeuristicId.FAST: {
        "inputs": {
            "generation_power",
            "cluster_max_generation",
            "min_power_per_unit",
            "max_power_per_unit",
            "min_up_duration",
            "min_down_duration",
        },
        "outputs": {"minimum_generation_power", "maximum_generation_power"},
    },
}


class HeuristicConfig(ModifiedBaseModel):
    id: HeuristicId
    inputs: List[HeuristicElementConfig] = Field(default_factory=list)
    outputs: List[HeuristicElementConfig] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_inputs_outputs(self) -> "HeuristicConfig":
        schema = _HEURISTIC_SCHEMA[self.id]
        declared_inputs = {inp.heuristic_element for inp in self.inputs}
        declared_outputs = {out.heuristic_element for out in self.outputs}
        if declared_inputs != schema["inputs"]:
            raise ValueError(
                f"Heuristic '{self.id.value}': expected inputs {sorted(schema['inputs'])}, "
                f"got {sorted(declared_inputs)}"
            )
        if declared_outputs != schema["outputs"]:
            raise ValueError(
                f"Heuristic '{self.id.value}': expected outputs {sorted(schema['outputs'])}, "
                f"got {sorted(declared_outputs)}"
            )
        invalid_output_types = {
            out.heuristic_element
            for out in self.outputs
            if out.type
            not in (
                ModelElementAccessType.VARIABLE_LOWER_BOUND,
                ModelElementAccessType.VARIABLE_UPPER_BOUND,
            )
        }
        if invalid_output_types:
            raise ValueError(
                f"Heuristic '{self.id.value}': outputs {sorted(invalid_output_types)} have "
                f"invalid type — only 'variable-lower-bound' and 'variable-upper-bound' are allowed."
            )
        return self


class CarryOverVariableConfig(ModifiedBaseModel):
    """How many leading timesteps of a time-dependent variable are fixed to the
    previous block's values, in sequential mode.

    ``length`` is a non-negative integer, or an expression of the model's
    time-independent parameters, evaluated for each component and scenario
    (see ``gems_craft.optim_config.carry_over``)."""

    id: str
    length: Union[int, str]

    @field_validator("length", mode="before")
    @classmethod
    def _integer_or_expression(cls, value: object) -> object:
        # Pydantic would read `true` as 1 and `8.0` as 8: neither is a length.
        if isinstance(value, bool) or not isinstance(value, (Integral, str)):
            raise ValueError(
                f"'length' must be an integer or an expression, got {value!r}"
            )
        if isinstance(value, Integral) and value < 0:
            raise ValueError(f"'length' must be >= 0, got {value}")
        if isinstance(value, str) and not value.strip():
            raise ValueError("'length' must not be empty")
        return value


class CarryOverConfig(ModifiedBaseModel):
    """Per-variable carry-over lengths of a model. Unlisted variables keep
    ``resolution.carry-over-length``. ``OptimConfig`` checks that a variable
    is listed once per model, across all the ``models[]`` entries of the
    model."""

    variables: List[CarryOverVariableConfig] = Field(default_factory=list)


class ModelOptimConfig(ModifiedBaseModel):
    id: str
    model_decomposition: Optional[ModelDecompositionConfig] = None
    out_of_bounds_processing: Optional[OutOfBoundsProcessingConfig] = None
    heuristics: List[HeuristicConfig] = Field(default_factory=list)
    carry_over: Optional[CarryOverConfig] = None


class ResolutionMode(str, Enum):
    FRONTAL = "frontal"
    SEQUENTIAL_SUBPROBLEMS = "sequential-subproblems"
    PARALLEL_SUBPROBLEMS = "parallel-subproblems"
    BENDERS_DECOMPOSITION = "benders-decomposition"


_SEQUENTIAL_ONLY_FIELDS = ("block_overlap", "carry_over_length", "block_schedule")


class BlockScheduleConfig(ModifiedBaseModel):
    """Where the blocks of sequential mode start: at every timestep ``t`` with
    ``t mod period`` in ``starts``, anchored on absolute timestep 0. Used
    instead of ``block-overlap``; ``check_block_schedule`` checks the
    values."""

    period: StrictInt
    starts: List[StrictInt]


class ResolutionConfig(ModifiedBaseModel):
    mode: ResolutionMode = ResolutionMode.FRONTAL
    block_length: Optional[int] = None
    block_overlap: int = 0
    carry_over_length: Optional[int] = None
    block_schedule: Optional[BlockScheduleConfig] = None

    @model_validator(mode="after")
    def _block_length_required_for_windowed_modes(self) -> "ResolutionConfig":
        windowed = {
            ResolutionMode.SEQUENTIAL_SUBPROBLEMS,
            ResolutionMode.PARALLEL_SUBPROBLEMS,
        }
        if self.mode in windowed and self.block_length is None:
            raise ValueError(f"'block_length' is required for mode '{self.mode.value}'")
        return self

    @model_validator(mode="after")
    def _reject_sequential_only_fields(self) -> "ResolutionConfig":
        """'block-overlap' and 'carry-over-length' steer the stitching of
        consecutive blocks, which only exists in sequential mode.  Reject them
        elsewhere instead of dropping them silently.  The check is on the keys
        the user actually wrote (``model_fields_set``), so an explicit
        'block-overlap: 0' is rejected too."""
        if self.mode == ResolutionMode.SEQUENTIAL_SUBPROBLEMS:
            return self
        declared = [
            name for name in _SEQUENTIAL_ONLY_FIELDS if name in self.model_fields_set
        ]
        if declared:
            keys = ", ".join(f"'{name.replace('_', '-')}'" for name in declared)
            plural = len(declared) > 1
            raise ValueError(
                f"{keys} only appl{'y' if plural else 'ies'} to mode "
                f"'{ResolutionMode.SEQUENTIAL_SUBPROBLEMS.value}', but mode is "
                f"'{self.mode.value}'; remove {'them' if plural else 'it'} "
                f"or switch mode"
            )
        return self

    @model_validator(mode="after")
    def _validate_block_overlap(self) -> "ResolutionConfig":
        if self.block_overlap < 0:
            raise ValueError(f"'block-overlap' must be >= 0, got {self.block_overlap}")
        if self.block_length is not None and self.block_overlap >= self.block_length:
            raise ValueError(
                f"'block-overlap' ({self.block_overlap}) must be < 'block-length' "
                f"({self.block_length})"
            )
        return self

    @model_validator(mode="after")
    def _validate_carry_over_length(self) -> "ResolutionConfig":
        if self.carry_over_length is not None:
            if self.carry_over_length < 0:
                raise ValueError(
                    f"'carry-over-length' must be >= 0, got {self.carry_over_length}"
                )
            # With a schedule, the bound needs a valid schedule:
            # `check_block_schedule` checks both.
            if (
                self.block_schedule is None
                and self.carry_over_length > self.smallest_overlap
            ):
                raise ValueError(
                    f"'carry-over-length' ({self.carry_over_length}) must be <= "
                    f"{self.smallest_overlap_label}"
                )
        return self

    @property
    def largest_schedule_gap(self) -> Tuple[int, int, int]:
        """``(start, next start, gap)`` for the two consecutive starts of
        ``block-schedule`` that are the furthest apart, from the last start to
        the first one of the next period included. Needs a schedule that
        passed ``check_block_schedule``."""
        assert self.block_schedule is not None
        period = self.block_schedule.period
        starts = self.block_schedule.starts
        nexts = starts[1:] + [starts[0] + period]
        start, next_start = max(zip(starts, nexts), key=lambda pair: pair[1] - pair[0])
        return start, next_start % period, next_start - start

    @property
    def smallest_overlap(self) -> int:
        """The fewest timesteps two consecutive blocks share: the bound of every
        carry-over length. ``block-overlap`` while blocks are evenly spaced;
        with ``block-schedule``, ``block-length`` minus the largest gap between
        consecutive starts, whatever the time scope."""
        if self.block_schedule is None:
            return self.block_overlap
        assert self.block_length is not None
        return self.block_length - self.largest_schedule_gap[2]

    @property
    def smallest_overlap_label(self) -> str:
        """How errors name the smallest overlap: the setting it comes from and
        its value, e.g. ``'block-overlap' (12)``."""
        if self.block_schedule is None:
            return f"'block-overlap' ({self.smallest_overlap})"
        return (
            f"the smallest overlap of 'block-schedule' ({self.smallest_overlap}, "
            f"{self.largest_schedule_gap_label})"
        )

    @property
    def largest_schedule_gap_label(self) -> str:
        """How errors name the two blocks of ``largest_schedule_gap``."""
        start, next_start, _ = self.largest_schedule_gap
        if start == next_start:
            return "between consecutive blocks"
        return f"between the blocks starting at {start} and {next_start}"

    @property
    def effective_carry_over_length(self) -> int:
        """Resolved carry-over length: explicit value if set, else full pin of
        the overlap zone (``block_overlap``). ``0`` is a legal explicit value,
        distinct from "unset", meaning blocks overlap for lag-constraint
        history but are not stitched at all."""
        return (
            self.carry_over_length
            if self.carry_over_length is not None
            else self.block_overlap
        )


class TimeScopeConfig(ModifiedBaseModel):
    first_time_step: int = 0
    last_time_step: int = 0

    @model_validator(mode="after")
    def _validate_time_step_order(self) -> "TimeScopeConfig":
        # An empty time scope would otherwise fail later with an error that does
        # not mention it, or end without solving anything.
        if self.first_time_step > self.last_time_step:
            raise ValueError(
                f"'first-time-step' ({self.first_time_step}) must be <= "
                f"'last-time-step' ({self.last_time_step})"
            )
        return self


class SolverOptionsConfig(ModifiedBaseModel):
    name: str = "highs"
    logs: bool = False
    parameters: str = ""

    def parsed_parameters(self) -> Dict[str, Any]:
        """Parse 'KEY VALUE KEY2 VALUE2 ...' into a dict with numeric coercion."""
        if not self.parameters.strip():
            return {}
        tokens = self.parameters.split()
        if len(tokens) % 2 != 0:
            raise ValueError(
                f"parameters must be space-separated key-value pairs, got: {self.parameters!r}"
            )
        result: Dict[str, Any] = {}
        for i in range(0, len(tokens), 2):
            key, raw = tokens[i], tokens[i + 1]
            try:
                result[key] = int(raw)
            except ValueError:
                try:
                    result[key] = float(raw)
                except ValueError:
                    result[key] = raw
        return result


def _expand_entries(entries: List[Union[int, str]]) -> Set[int]:
    """Expand a list of scenario specifiers into a set of 0-based indices.

    Each entry may be:
    - a non-negative integer (e.g. ``5``),
    - a string integer (e.g. ``"5"``), or
    - an inclusive range string (e.g. ``"0-9"``).

    Booleans are rejected upstream by the Pydantic field validator and will
    never reach this function.
    """
    result: Set[int] = set()
    for entry in entries:
        if isinstance(entry, int):
            if entry < 0:
                raise ValueError(f"Scenario index must be >= 0, got {entry}")
            result.add(entry)
        else:
            s = str(entry).strip()
            if re.fullmatch(r"\d+", s):
                val = int(s)
                result.add(val)
            else:
                match = re.fullmatch(r"(\d+)-(\d+)", s)
                if not match:
                    raise ValueError(
                        f"Invalid entry {entry!r}: expected an integer or a range 'a-b'"
                        " (e.g. '5' or '0-9')"
                    )
                a, b = int(match.group(1)), int(match.group(2))
                if a > b:
                    raise ValueError(f"Range start must be <= end, got {entry!r}")
                result.update(range(a, b + 1))
    return result


class ScenarioScopeConfig(ModifiedBaseModel):
    """Declares which Monte-Carlo scenarios to simulate.

    ``include`` is a list of 0-based integers, string-integers, and/or
    ``"a-b"`` range strings. ``exclude`` is optional and subtracts a set of
    scenarios from the included set using the same entry format. Entries in
    ``exclude`` that are not in the included set are silently ignored (a
    ``UserWarning`` is emitted).

    ``exclude`` without ``include`` raises ``ValueError``.

    All indices are 0-based, consistent with
    ``modeler-scenariobuilder.dat``.

    The resolved list is computed lazily on first access to ``scenario_ids``
    and cached for the lifetime of the object.
    """

    include: Optional[List[Union[int, str]]] = None
    exclude: Optional[List[Union[int, str]]] = None

    _scenario_ids: Optional[List[int]] = PrivateAttr(default=None)

    @field_validator("include", "exclude", mode="before")
    @classmethod
    def _reject_booleans(cls, v: object) -> object:
        if isinstance(v, list):
            for item in v:
                if isinstance(item, bool):
                    raise ValueError(
                        f"Scenario index must be an integer, got boolean {item!r}"
                    )
        return v

    @model_validator(mode="after")
    def _check_constraints(self) -> "ScenarioScopeConfig":
        has_inline = self.include is not None
        if self.exclude is not None and not has_inline:
            raise ValueError("'exclude' requires 'include'")
        return self

    @property
    def scenario_ids(self) -> List[int]:
        if self._scenario_ids is None:
            self._scenario_ids = self._compute_scenario_ids()
        return self._scenario_ids

    def _compute_scenario_ids(self) -> List[int]:
        if self.include is not None:
            included = _expand_entries(self.include)
        else:
            return [0]

        if self.exclude is not None:
            excluded = _expand_entries(self.exclude)
            orphans = excluded - included
            if orphans:
                warnings.warn(
                    f"Excluded scenario indices {sorted(orphans)} "
                    "are not in the base set and have no effect",
                    UserWarning,
                    stacklevel=2,
                )
            included -= excluded

        return sorted(included)


class OptimConfig(ModifiedBaseModel):
    time_scope: TimeScopeConfig = Field(default_factory=TimeScopeConfig)
    solver_options: SolverOptionsConfig = Field(default_factory=SolverOptionsConfig)
    scenario_scope: ScenarioScopeConfig = Field(default_factory=ScenarioScopeConfig)
    resolution: ResolutionConfig = Field(default_factory=ResolutionConfig)
    models: List[ModelOptimConfig] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_carry_over(self) -> "OptimConfig":
        """'carry-over' only applies to sequential mode, like
        'carry-over-length'; its integer lengths must fit in the smallest
        overlap. Expression lengths are checked once evaluated, before the
        first block is solved."""
        with_carry_over = [
            (model, model.carry_over)
            for model in self.models
            if model.carry_over is not None
        ]
        if not with_carry_over:
            return self
        if self.resolution.mode != ResolutionMode.SEQUENTIAL_SUBPROBLEMS:
            ids = ", ".join(f"'{model.id}'" for model, _ in with_carry_over)
            raise ValueError(
                f"'carry-over' (models {ids}) only applies to mode "
                f"'{ResolutionMode.SEQUENTIAL_SUBPROBLEMS.value}', but mode is "
                f"'{self.resolution.mode.value}'; remove it or switch mode"
            )
        # Once per model, across all the `models[]` entries of the model.
        listings = Counter(
            (model.id, variable.id)
            for model, carry_over in with_carry_over
            for variable in carry_over.variables
        )
        errors = [
            f"model '{model_id}': 'carry-over' lists '{variable_id}' more than once"
            for (model_id, variable_id), count in listings.items()
            if count > 1
        ]
        if self.resolution.block_schedule is not None:
            # The bound needs a valid schedule: `check_block_schedule` checks
            # these lengths.
            if errors:
                raise ValueError("; ".join(errors))
            return self
        bound = self.resolution.smallest_overlap
        errors.extend(
            f"model '{model.id}', variable '{variable.id}': 'length' "
            f"({variable.length}) must be <= {self.resolution.smallest_overlap_label}"
            for model, carry_over in with_carry_over
            for variable in carry_over.variables
            if isinstance(variable.length, int) and variable.length > bound
        )
        if errors:
            raise ValueError("; ".join(errors))
        return self


def check_block_schedule(config: OptimConfig, errors: List[str]) -> None:
    """Append to *errors* what is wrong with ``resolution.block-schedule``, and
    with the carry-over lengths it bounds. Mode compatibility is checked at
    parsing, with the other sequential-only keys."""
    resolution = config.resolution
    schedule = resolution.block_schedule
    if schedule is None or resolution.mode != ResolutionMode.SEQUENTIAL_SUBPROBLEMS:
        return
    if "block_overlap" in resolution.model_fields_set:
        errors.append(
            "'block-schedule' and 'block-overlap' cannot be combined: the "
            "schedule sets the overlap of each block; remove 'block-overlap'"
        )
    period, starts = schedule.period, schedule.starts
    if period < 1:
        errors.append(f"'block-schedule': 'period' must be >= 1, got {period}")
        return
    if not starts:
        errors.append("'block-schedule': 'starts' must not be empty")
        return
    valid = True
    outside = [start for start in starts if not 0 <= start < period]
    if outside:
        errors.append(
            f"'block-schedule': 'starts' must be in [0, {period}), got {outside}"
        )
        valid = False
    for start, next_start in zip(starts, starts[1:]):
        if start >= next_start:
            errors.append(
                f"'block-schedule': 'starts' must be strictly increasing, got "
                f"{start} then {next_start}"
            )
            valid = False
            break
    if not valid:
        return
    block_length: int = resolution.block_length  # type: ignore[assignment]
    gap = resolution.largest_schedule_gap[2]
    if gap > block_length:
        errors.append(
            f"'block-schedule': {gap} timesteps "
            f"{resolution.largest_schedule_gap_label}, more than 'block-length' "
            f"({block_length}): some timesteps are in no block"
        )
        return
    if resolution.carry_over_length is None:
        errors.append(
            "'carry-over-length' is required with 'block-schedule': fixing the "
            "whole overlap would leave some blocks almost nothing to decide"
        )
    elif resolution.carry_over_length > resolution.smallest_overlap:
        errors.append(
            f"'carry-over-length' ({resolution.carry_over_length}) must be <= "
            f"{resolution.smallest_overlap_label}"
        )
    # Expression lengths are checked once evaluated, before the first block.
    errors.extend(
        f"model '{model.id}', variable '{variable.id}': 'length' "
        f"({variable.length}) must be <= {resolution.smallest_overlap_label}"
        for model in config.models
        if model.carry_over is not None
        for variable in model.carry_over.variables
        if isinstance(variable.length, int)
        and variable.length > resolution.smallest_overlap
    )


def load_optim_config(config_path: Path) -> Optional[OptimConfig]:
    """Load an ``optim-config.yml`` file.

    Returns ``None`` if the file does not exist.
    """
    if not config_path.exists():
        return None
    try:
        with config_path.open() as config_file:
            config = OptimConfig.model_validate(load_yaml(config_file))
    except ValidationError as e:
        raise ValueError(f"Invalid {config_path.stem}: {e}")
    errors: List[str] = []
    check_block_schedule(config, errors)
    if errors:
        raise ValueError(f"Invalid {config_path.stem}: " + "; ".join(errors))

    return config

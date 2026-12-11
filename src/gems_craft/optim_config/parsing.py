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
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Union

from pydantic import (
    Field,
    PrivateAttr,
    ValidationError,
    field_validator,
    model_validator,
)
from yaml import safe_load

from gems_craft.study.parsing import HeuristicId
from gems_craft.utils import ModifiedBaseModel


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


class ModelOptimConfig(ModifiedBaseModel):
    id: str
    model_decomposition: Optional[ModelDecompositionConfig] = None
    out_of_bounds_processing: Optional[OutOfBoundsProcessingConfig] = None
    heuristics: List[HeuristicConfig] = Field(default_factory=list)


class ResolutionMode(str, Enum):
    FRONTAL = "frontal"
    SEQUENTIAL_SUBPROBLEMS = "sequential-subproblems"
    PARALLEL_SUBPROBLEMS = "parallel-subproblems"
    BENDERS_DECOMPOSITION = "benders-decomposition"


_SEQUENTIAL_ONLY_FIELDS = ("block_overlap", "carry_over_length")


class SplitAxisConfig(ModifiedBaseModel):
    """One extra Benders splitting axis: a global set or a component property."""

    set_id: Optional[str] = Field(default=None, alias="set")
    property_id: Optional[str] = Field(default=None, alias="property")

    @model_validator(mode="after")
    def _exactly_one_axis(self) -> "SplitAxisConfig":
        if (self.set_id is None) == (self.property_id is None):
            raise ValueError(
                "a 'split-by' entry must have exactly one of 'set' or 'property'"
            )
        return self

    @property
    def label(self) -> str:
        """``set 'year'`` or ``property 'region'``, for messages."""
        if self.set_id is not None:
            return f"set '{self.set_id}'"
        return f"property '{self.property_id}'"


class ResolutionConfig(ModifiedBaseModel):
    mode: ResolutionMode = ResolutionMode.FRONTAL
    block_length: Optional[int] = None
    block_overlap: int = 0
    carry_over_length: Optional[int] = None
    split_by: List[SplitAxisConfig] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_split_by(self) -> "ResolutionConfig":
        if not self.split_by:
            return self
        if self.mode != ResolutionMode.BENDERS_DECOMPOSITION:
            raise ValueError(
                f"'split-by' only applies to mode "
                f"'{ResolutionMode.BENDERS_DECOMPOSITION.value}', but mode is "
                f"'{self.mode.value}'"
            )
        labels = [axis.label for axis in self.split_by]
        duplicates = sorted({label for label in labels if labels.count(label) > 1})
        if duplicates:
            raise ValueError(f"split-by: {', '.join(duplicates)} listed twice")
        return self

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
            if self.carry_over_length > self.block_overlap:
                raise ValueError(
                    f"'carry-over-length' ({self.carry_over_length}) must be <= "
                    f"'block-overlap' ({self.block_overlap})"
                )
        return self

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


def load_optim_config(config_path: Path) -> Optional[OptimConfig]:
    """Load an ``optim-config.yml`` file.

    Returns ``None`` if the file does not exist.
    """
    if not config_path.exists():
        return None
    try:
        with config_path.open() as config_file:
            config = OptimConfig.model_validate(safe_load(config_file))
    except ValidationError as e:
        raise ValueError(f"Invalid {config_path.stem}: {e}")

    return config

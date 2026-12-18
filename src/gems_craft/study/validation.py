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

"""Cross-validation of a resolved system against the models and data it refers to.

Kept apart from `resolve_components.py` (which only resolves the parsed system
into its runtime objects) and from `study.py` (which only holds them together)
— mirroring `optim_config/parsing.py` and `optim_config/validation.py`.
"""

from typing import Dict, List, Optional, Set

from gems_craft.model import Model
from gems_craft.model.library import Library
from gems_craft.model.model import sets_used_by_model
from gems_craft.study.parsing import SetInstanceSchema, SystemSchema
from gems_craft.study.study import Study
from gems_craft.study.system import System


def check_component_models(system: System, input_models: Dict[str, Model]) -> bool:
    """
    Checks if all components in the System have a valid model from the library.
    Returns True if all components are consistent, raises ValueError otherwise.
    """
    # TODO: Update this check to verify that each component has a valid model from the lib it refers to (and not all libs)
    model_ids_set = input_models.keys()
    for component in system.all_components:
        if component.model.id not in model_ids_set:
            raise ValueError(
                f"Error: Component {component.id} has invalid model ID: {component.model.id}"
            )
    return True


def _check_set_elements(instance: SetInstanceSchema) -> None:
    # Compared as strings: elements are written as text in output tables
    names = [str(e) for e in instance.elements]
    if len(set(names)) != len(names):
        raise ValueError(f"Set '{instance.id}' has duplicate elements.")
    # '|' joins element names in output tables' `set_index` column
    if any("|" in name for name in names):
        raise ValueError(f"Set '{instance.id}' has an element containing '|'.")


def _instances_by_id(
    instances: Optional[List[SetInstanceSchema]], where: str
) -> Dict[str, SetInstanceSchema]:
    by_id: Dict[str, SetInstanceSchema] = {}
    for instance in instances or []:
        if instance.id in by_id:
            raise ValueError(f"Set '{instance.id}' is instantiated twice in {where}.")
        by_id[instance.id] = instance
    return by_id


def check_custom_sets(
    input_study: SystemSchema,
    model_dict: Dict[str, Model],
    lib_dict: Dict[str, Library],
) -> None:
    """
    Cross-validates declared global/local custom sets against their
    instantiation in system.yml:
      - every global set actually used by some component's model (see
        `sets_used_by_model`) is instantiated at the system level;
      - every local set actually used by a component's model is instantiated
        by that component;
      - no set is instantiated twice at the same level;
      - every instantiated set's element list is duplicate-free (an empty
        list is a valid, if degenerate, set) and has no element containing
        '|';
      - every instantiated global set is declared by some library, and every
        locally instantiated set is a local set of the component's model.
    """
    # Unknown models are reported by check_component_models.
    used_sets = {
        model_id: sets_used_by_model(model_dict[model_id])
        for model_id in {c.model for c in input_study.components}
        if model_id in model_dict
    }

    used_global_sets: Set[str] = set()
    for model_id, sets in used_sets.items():
        used_global_sets |= sets - model_dict[model_id].local_sets

    instantiated_global = _instances_by_id(input_study.sets, "the system")
    missing_global = used_global_sets - instantiated_global.keys()
    if missing_global:
        raise ValueError(
            f"Global set(s) {sorted(missing_global)} are used "
            "by a component's model but not instantiated in system.yml's "
            "system-level 'sets:'."
        )
    declared_global = set().union(*(lib.sets for lib in lib_dict.values()))
    unknown_global = instantiated_global.keys() - declared_global
    if unknown_global:
        raise ValueError(
            f"System-level set(s) {sorted(unknown_global)} are instantiated in "
            "system.yml but not declared by any library."
        )
    for s in instantiated_global.values():
        _check_set_elements(s)

    for component in input_study.components:
        if component.model not in used_sets:
            continue
        component_model = model_dict[component.model]
        used_local_sets = used_sets[component.model] & component_model.local_sets
        instantiated_local = _instances_by_id(
            component.sets, f"component '{component.id}'"
        )
        unknown_local = instantiated_local.keys() - component_model.local_sets
        if unknown_local:
            raise ValueError(
                f"Component '{component.id}' instantiates set(s) "
                f"{sorted(unknown_local)} which are not local sets of its model."
            )
        missing_local = used_local_sets - instantiated_local.keys()
        if missing_local:
            raise ValueError(
                f"Component '{component.id}' is missing instantiation for local "
                f"set(s) {sorted(missing_local)} used by its model."
            )
        for s in instantiated_local.values():
            _check_set_elements(s)


def check_data_requirements(study: Study) -> None:
    """Validate that the database supplies data for every parameter of every
    component defined in the system.

    Raises
    ------
    ValueError
        If a required data entry is missing or its time/scenario structure
        does not match what the model parameter expects.
    """
    for component in study.system.components:
        for param in component.model.parameters.values():
            data_structure = study.database.get_data(component.id, param.name)

            if not data_structure.check_requirement(
                component.model.parameters[param.name].structure.time,
                component.model.parameters[param.name].structure.scenario,
            ):
                raise ValueError(
                    f"Data inconsistency for component: {component.id}, "
                    f"parameter: {param.name}. Requirement not met."
                )

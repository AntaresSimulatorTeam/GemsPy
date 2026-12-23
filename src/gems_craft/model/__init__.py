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

"""Deprecated: use :mod:`gems_craft.library`.

Every module of the former ``gems_craft.model`` package is still importable
under its old name and is the same module as its new one. Removed in a later
major release.
"""

import importlib
import warnings

# The submodules the former package loaded, so that they are attributes of the
# package after `import gems_craft.model`, as before. Loaded before the function
# ``model`` is bound below: loading a submodule sets the package attribute of
# the same name, so loading ``model`` later would replace the function by the
# module.
for _submodule in ("common", "constraint", "model", "parameter", "port", "variable"):
    importlib.import_module(f"gems_craft.model.{_submodule}")
del _submodule

from gems_craft.library import (  # noqa: E402
    Constraint,
    Model,
    ModelPort,
    Parameter,
    PortField,
    PortFieldDefinition,
    PortFieldId,
    PortType,
    ValueType,
    Variable,
    float_parameter,
    float_variable,
    int_parameter,
    int_variable,
    model,
)

__all__ = [
    "Constraint",
    "Model",
    "ModelPort",
    "Parameter",
    "PortField",
    "PortFieldDefinition",
    "PortFieldId",
    "PortType",
    "ValueType",
    "Variable",
    "float_parameter",
    "float_variable",
    "int_parameter",
    "int_variable",
    "model",
]

warnings.warn(
    "gems_craft.model is deprecated, use gems_craft.library "
    "(gems_craft.library.schema for parsing, taxonomy and validation)",
    DeprecationWarning,
    stacklevel=2,
)

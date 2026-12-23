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

"""GEMS model libraries: the objects a library YAML file declares.

- ``schema/``: pydantic mirrors of the YAML files (strings, no semantics),
  the taxonomy, and the checks run on them. Pydantic classes for library
  elements end in ``Schema``.
- ``resolve_library.py``: turns schemas into domain objects; the only module
  importing both.
- Every other module: resolved GEMS domain objects (``Library``, ``Model``,
  ``PortType``, ``Parameter``, ``Variable``, ``Constraint``).

``model_config``, ``model_validate`` and ``model_dump`` are pydantic API and
unrelated to GEMS models.
"""

from .common import ValueType
from .constraint import Constraint
from .model import Model, ModelPort, model
from .parameter import Parameter, float_parameter, int_parameter
from .port import PortField, PortFieldDefinition, PortFieldId, PortType
from .variable import Variable, float_variable, int_variable

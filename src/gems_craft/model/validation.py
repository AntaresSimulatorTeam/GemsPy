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

"""Deprecated: use :mod:`gems_craft.library.schema.validation`."""

import importlib
import sys

from gems_craft.library.schema.validation import *  # noqa: F401,F403

# The old name is the same module object as the new one, private names
# included.
sys.modules[__name__] = importlib.import_module("gems_craft.library.schema.validation")

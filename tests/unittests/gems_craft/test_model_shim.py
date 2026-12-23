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

import importlib
import sys
from types import ModuleType

import pytest

import gems_craft.library

OLD_TO_NEW = {
    "gems_craft.model.common": "gems_craft.library.common",
    "gems_craft.model.constraint": "gems_craft.library.constraint",
    "gems_craft.model.library": "gems_craft.library.library",
    "gems_craft.model.model": "gems_craft.library.model",
    "gems_craft.model.parameter": "gems_craft.library.parameter",
    "gems_craft.model.port": "gems_craft.library.port",
    "gems_craft.model.resolve_library": "gems_craft.library.resolve_library",
    "gems_craft.model.variable": "gems_craft.library.variable",
    "gems_craft.model.parsing": "gems_craft.library.schema.parsing",
    "gems_craft.model.taxonomy": "gems_craft.library.schema.taxonomy",
    "gems_craft.model.validation": "gems_craft.library.schema.validation",
}


@pytest.fixture
def fresh_import(monkeypatch: pytest.MonkeyPatch) -> None:
    """Forget the deprecated package, so that importing it runs it again."""
    for name in list(sys.modules):
        if name == "gems_craft.model" or name.startswith("gems_craft.model."):
            monkeypatch.delitem(sys.modules, name)


def _import_shim() -> ModuleType:
    with pytest.warns(DeprecationWarning, match="gems_craft.library"):
        return importlib.import_module("gems_craft.model")


@pytest.mark.usefixtures("fresh_import")
def test_importing_the_old_package_warns() -> None:
    _import_shim()


@pytest.mark.usefixtures("fresh_import")
def test_importing_an_old_submodule_warns() -> None:
    with pytest.warns(DeprecationWarning, match="gems_craft.library"):
        importlib.import_module("gems_craft.model.parsing")


@pytest.mark.usefixtures("fresh_import")
def test_old_package_names_are_the_new_objects() -> None:
    shim = _import_shim()

    for name in shim.__all__:
        assert getattr(shim, name) is getattr(gems_craft.library, name), name


@pytest.mark.usefixtures("fresh_import")
@pytest.mark.parametrize("old, new", OLD_TO_NEW.items())
def test_old_submodule_is_the_new_module(old: str, new: str) -> None:
    _import_shim()

    assert importlib.import_module(old) is importlib.import_module(new)


@pytest.mark.usefixtures("fresh_import")
@pytest.mark.parametrize(
    "name", ["common", "constraint", "parameter", "port", "variable"]
)
def test_old_package_import_gives_its_submodules_as_attributes(name: str) -> None:
    # `import gems_craft.model` made these reachable as attributes before.
    shim = _import_shim()

    assert getattr(shim, name) is importlib.import_module(f"gems_craft.library.{name}")


@pytest.mark.usefixtures("fresh_import")
def test_model_stays_the_function_after_importing_the_model_module() -> None:
    shim = _import_shim()
    importlib.import_module("gems_craft.model.model")

    from gems_craft.model import model  # type: ignore[attr-defined]

    assert model is gems_craft.library.model
    assert shim.model is gems_craft.library.model


@pytest.mark.usefixtures("fresh_import")
def test_downstream_imports_still_work() -> None:
    _import_shim()

    from gems_craft.library.schema.parsing import (
        parse_yaml_library as new_parse_yaml_library,
    )
    from gems_craft.library.schema.taxonomy import load_taxonomy as new_load_taxonomy
    from gems_craft.model.parsing import parse_yaml_library
    from gems_craft.model.taxonomy import load_taxonomy

    assert parse_yaml_library is new_parse_yaml_library
    assert load_taxonomy is new_load_taxonomy

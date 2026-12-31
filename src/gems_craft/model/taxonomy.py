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

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import List, Optional

from pydantic import ConfigDict, Field, ValidationError

from gems_craft.utils import ModifiedBaseModel
from gems_craft.yaml_loader import load_yaml_model


class TaxonomyItem(ModifiedBaseModel):
    id: str


class DisplayPriority(str, Enum):
    """UI-only hint on which inputs to show first; no effect on solving or validation."""

    HIGH = "high"
    NORMAL = "normal"


class TaxonomyInputItem(TaxonomyItem):
    """Component input data (parameter or property) with a display priority."""

    display_priority: DisplayPriority = DisplayPriority.NORMAL


class TaxonomyCategory(ModifiedBaseModel):
    id: str
    parent_category: Optional[str] = None
    variables: List[TaxonomyItem] = Field(default_factory=list)
    parameters: List[TaxonomyInputItem] = Field(default_factory=list)
    ports: List[TaxonomyItem] = Field(default_factory=list)
    port_field_definitions: List[TaxonomyItem] = Field(default_factory=list)
    constraints: List[TaxonomyItem] = Field(default_factory=list)
    binding_constraints: List[TaxonomyItem] = Field(default_factory=list)
    extra_outputs: List[TaxonomyItem] = Field(default_factory=list)
    properties: List[TaxonomyInputItem] = Field(default_factory=list)


class TaxonomySchema(ModifiedBaseModel):
    id: str
    description: str = ""
    categories: List[TaxonomyCategory] = Field(default_factory=list)


class TaxonomyFileSchema(ModifiedBaseModel):
    model_config = ConfigDict(extra="ignore")

    taxonomy: TaxonomySchema


@dataclass
class Taxonomy:
    id: str
    description: str = ""
    categories: List[TaxonomyCategory] = field(default_factory=list)


def load_taxonomy(taxonomy_file: Path) -> Taxonomy:
    with open(taxonomy_file, encoding="utf-8") as f:
        try:
            data = load_yaml_model(f, TaxonomyFileSchema).taxonomy
        except ValidationError as exc:
            if any(
                error["loc"] == ("taxonomy",) and error["type"] == "missing"
                for error in exc.errors()
            ):
                raise ValueError(
                    f"Missing 'taxonomy' key at root of {taxonomy_file}"
                ) from exc
            raise
    return Taxonomy(
        id=data.id, description=data.description, categories=data.categories
    )

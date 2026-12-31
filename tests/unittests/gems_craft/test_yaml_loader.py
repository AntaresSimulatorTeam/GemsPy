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

from enum import Enum
from io import StringIO
from typing import Annotated, List, Optional, Tuple, Union

import pytest
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from gems_craft import load_schema_yaml
from gems_craft.yaml_loader import YamlNumericText


class Choice(Enum):
    NO = "no"


class Nested(BaseModel):
    model_config = ConfigDict(
        alias_generator=lambda name: name.replace("_", "-"),
        populate_by_name=True,
        extra="forbid",
    )

    field_name: str
    values: List[str]
    optional: Optional[str] = None
    choice: Choice = Choice.NO
    flag: bool = False
    mixed: Union[float, str] = "default"


class Root(BaseModel):
    model_config = ConfigDict(extra="forbid")

    root: Nested


def load_nested(text: str) -> Nested:
    raw = load_schema_yaml(StringIO(text), Root)
    return Root.model_validate(raw).root


@pytest.mark.parametrize(
    "value",
    ["no", "yes", "on", "off", "true", "false", "YES", "001", "1e3", "2026-12-11"],
)
def test_string_scalars_preserve_text(value: str) -> None:
    result = load_nested(f"root:\n  field-name: {value}\n  values: [{value}]\n")
    assert result.field_name == value
    assert result.values == [value]


def test_optional_alias_enum_and_other_types() -> None:
    result = load_nested("""\
root:
  field_name: no
  values: [001, YES]
  optional: null
  choice: no
  flag: no
  mixed: 12.5
""")
    assert result.field_name == "no"
    assert result.values == ["001", "YES"]
    assert result.optional is None
    assert result.choice == Choice.NO
    assert result.flag is False
    assert result.mixed == 12.5
    assert isinstance(result.mixed, float)


@pytest.mark.parametrize("value", ["no", "yes", "on", "off", "true", "2026-12-11"])
def test_mixed_float_str_preserves_non_numeric_scalars_as_strings(value: str) -> None:
    result = load_nested(f"root:\n  field-name: a\n  values: []\n  mixed: {value}\n")
    assert result.mixed == value
    assert isinstance(result.mixed, str)


def test_mixed_unions_respect_accepted_scalar_types() -> None:
    class MixedModel(BaseModel):
        int_or_str: Union[int, str]
        bool_or_str: Union[bool, str]
        annotated_str: Annotated[str, Field(min_length=1)]

    raw = load_schema_yaml(
        "int_or_str: no\nbool_or_str: no\nannotated_str: 001\n", MixedModel
    )
    parsed = MixedModel.model_validate(raw)
    assert parsed.int_or_str == "no"
    assert parsed.bool_or_str is False
    assert parsed.annotated_str == "001"

    raw_num = load_schema_yaml(
        "int_or_str: 42\nbool_or_str: 001\nannotated_str: yes\n", MixedModel
    )
    parsed_num = MixedModel.model_validate(raw_num)
    assert parsed_num.int_or_str == 42
    assert isinstance(parsed_num.int_or_str, int)
    assert parsed_num.bool_or_str == "001"
    assert parsed_num.annotated_str == "yes"


def test_aliases_are_interpreted_in_each_field_context() -> None:
    result = load_nested("""\
root:
  field-name: &value no
  values: [*value]
  flag: *value
""")
    assert result.field_name == "no"
    assert result.values == ["no"]
    assert result.flag is False


def test_merge_keys_are_applied_with_schema_types() -> None:
    class RootWithDefaults(BaseModel):
        defaults: Optional[dict[str, object]] = None
        root: Nested

    raw = load_schema_yaml(
        StringIO("""\
defaults: &defaults
  field-name: no
  flag: yes
root:
  <<: *defaults
  values: [001]
  flag: no
"""),
        RootWithDefaults,
    )
    result = RootWithDefaults.model_validate(raw).root
    assert result.field_name == "no"
    assert result.values == ["001"]
    assert result.flag is False


def test_numeric_expression_aliases_are_interpreted_per_field() -> None:
    class Model(BaseModel):
        model_config = ConfigDict(coerce_numbers_to_str=True)
        id: str
        expression: Annotated[str, YamlNumericText()]
        optional: Optional[Annotated[str, YamlNumericText()]] = None

    raw = load_schema_yaml(
        "id: &value 010\nexpression: *value\noptional: *value\n", Model
    )
    assert Model.model_validate(raw) == Model(id="010", expression="8", optional="8")
    quoted = load_schema_yaml('id: x\nexpression: "010"\n', Model)
    assert Model.model_validate(quoted).expression == "010"


def test_schema_field_aliases_override_implicit_key_typing() -> None:
    class Model(BaseModel):
        enabled: str = Field(alias="on")
        version: str = Field(alias="001")

    assert Model.model_validate(load_schema_yaml("on: no\n001: yes", Model)) == Model(
        on="no", **{"001": "yes"}
    )


def test_schema_alias_still_validates_explicit_key_tag() -> None:
    class Model(BaseModel):
        field: str = Field(alias="on")

    with pytest.raises(ValueError):
        load_schema_yaml("!!int on: value", Model)


def test_mixed_union_distinguishes_quoted_and_unquoted_numbers() -> None:
    class Model(BaseModel):
        quoted: Union[float, str]
        numeric: Union[float, str]

    result = Model.model_validate(
        load_schema_yaml('quoted: "001"\nnumeric: 001\n', Model)
    )
    assert result.quoted == "001"
    assert result.numeric == 1.0


@pytest.mark.parametrize(
    "text",
    [
        "!unknown {root: {field-name: a, values: []}}",
        "root: !unknown {field-name: a, values: []}",
        "root: {field-name: a, values: !unknown []}",
        "root: {field-name: a, values: !!map []}",
        "root: !!seq {field-name: a, values: []}",
    ],
)
def test_unknown_and_incompatible_collection_tags_are_rejected(text: str) -> None:
    with pytest.raises(yaml.constructor.ConstructorError):
        load_schema_yaml(text, Root)


@pytest.mark.parametrize("value", ["null", "[no]", "{a: no}"])
def test_invalid_string_values_are_rejected(value: str) -> None:
    with pytest.raises(ValidationError):
        load_nested(f"root:\n  field-name: {value}\n  values: []\n")


def test_unknown_fields_and_syntax_errors_still_fail() -> None:
    with pytest.raises(ValidationError, match="extra"):
        load_nested("root: {field-name: no, values: [], unexpected: no}")
    with pytest.raises(yaml.YAMLError):
        load_nested("root: [")


def test_default_yaml_loader_is_unaffected() -> None:
    load_nested("root: {field-name: no, values: []}")
    assert yaml.safe_load("value: no") == {"value": False}


def test_nested_models_and_tuples() -> None:
    class Container(BaseModel):
        nested: Nested
        pair: Tuple[str, bool] = Field()
        variadic: Tuple[str, ...] = ()

    raw = load_schema_yaml(
        StringIO(
            "nested: {field-name: 001, values: [no]}\n"
            "pair: [no, no]\n"
            "variadic: [yes, 001]\n"
        ),
        Container,
    )
    result = Container.model_validate(raw)
    assert result.nested.field_name == "001"
    assert result.pair == ("no", False)
    assert result.variadic == ("yes", "001")


@pytest.mark.parametrize(
    "text",
    [
        "child: &a {child: *a}",
        "children: &a [{children: *a}]",
        "&a {<<: *a}",
    ],
)
def test_recursive_aliases_are_rejected(text: str) -> None:
    class Recursive(BaseModel):
        child: Optional["Recursive"] = None
        children: List["Recursive"] = []

    Recursive.model_rebuild()
    with pytest.raises(yaml.constructor.ConstructorError, match="recursive"):
        load_schema_yaml(StringIO(text), Recursive)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", None),
        ("null", None),
        ("[]", []),
        ("scalar", "scalar"),
    ],
)
def test_empty_and_non_mapping_documents_return_raw_value(
    text: str, expected: object
) -> None:
    assert load_schema_yaml(StringIO(text), Root) == expected

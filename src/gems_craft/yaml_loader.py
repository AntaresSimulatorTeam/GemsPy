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

"""Read YAML scalars according to the types declared by a Pydantic schema."""

import datetime
from dataclasses import dataclass
from enum import Enum
from types import UnionType
from typing import (
    IO,
    TYPE_CHECKING,
    Annotated,
    Any,
    Type,
    TypeVar,
    Union,
    get_args,
    get_origin,
)

import yaml
from pydantic import BaseModel
from yaml.nodes import MappingNode, Node, ScalarNode, SequenceNode
from yaml.resolver import BaseResolver

if TYPE_CHECKING:
    _BaseSafeLoader = yaml.SafeLoader
else:
    # libyaml-backed loader (~4x faster), falling back to pure Python if unavailable.
    _BaseSafeLoader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

_SCALAR_TAGS = {
    "tag:yaml.org,2002:str",
    "tag:yaml.org,2002:bool",
    "tag:yaml.org,2002:int",
    "tag:yaml.org,2002:float",
    "tag:yaml.org,2002:timestamp",
}
_NUMERIC_TAGS = {"tag:yaml.org,2002:int", "tag:yaml.org,2002:float"}


@dataclass(frozen=True)
class YamlNumericText:
    """Construct YAML numbers normally before validating a textual field."""


@dataclass(frozen=True)
class _FieldSpec:
    annotation: Any
    numeric_text: bool = False


class _SchemaLoader(_BaseSafeLoader):
    def __init__(self, stream: Union[str, IO[Any]]) -> None:
        super().__init__(stream)
        self.active_merges: set[Node] = set()
        self.field_specs: dict[Type[BaseModel], dict[str, _FieldSpec]] = {}

    def flatten_mapping(self, node: MappingNode) -> None:
        if node in self.active_merges:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                "found recursive merge",
                node.start_mark,
            )
        self.active_merges.add(node)
        try:
            super().flatten_mapping(node)
        finally:
            self.active_merges.remove(node)


def _unwrap_type(annotation: Any) -> Any:
    """Unwrap annotations and nullable types without choosing a mixed union branch."""
    while True:
        origin = get_origin(annotation)
        if origin is Annotated:
            annotation = get_args(annotation)[0]
        elif origin in (Union, UnionType):
            args = tuple(arg for arg in get_args(annotation) if arg is not type(None))
            if len(args) != 1:
                return annotation
            annotation = args[0]
        else:
            return annotation


def _unwrap_branches(annotation: Any) -> tuple[Any, ...]:
    """Return non-None union branches with Annotated wrappers stripped."""
    origin = get_origin(annotation)
    if origin is Annotated:
        return _unwrap_branches(get_args(annotation)[0])
    if origin in (Union, UnionType):
        branches: list[Any] = []
        for arg in get_args(annotation):
            if arg is type(None):
                continue
            branches.extend(_unwrap_branches(arg))
        return tuple(branches)
    return (annotation,)


def _is_string_type(annotation: Any) -> bool:
    if annotation is str:
        return True
    return (
        isinstance(annotation, type)
        and issubclass(annotation, Enum)
        and all(isinstance(member.value, str) for member in annotation)
    )


def _should_preserve_scalar_text(annotation: Any, tag: str) -> bool:
    """Return True if a YAML scalar should stay raw text for this annotation.

    For pure string types (``str``, ``Optional[str]``, string ``Enum``), every
    non-null scalar tag keeps its raw text. For mixed unions that accept ``str``
    alongside non-string types (e.g. ``Union[float, str]``), scalars whose YAML
    tag matches an accepted non-string type keep their native YAML value, while
    other scalar tags (such as YAML 1.1 booleans or dates) stay strings.
    """
    if tag not in _SCALAR_TAGS:
        return False
    branches = _unwrap_branches(annotation)
    if not any(_is_string_type(branch) for branch in branches):
        return False
    if tag == "tag:yaml.org,2002:str":
        return True
    if tag == "tag:yaml.org,2002:bool":
        return not any(branch is bool for branch in branches)
    if tag == "tag:yaml.org,2002:int":
        return not any(branch is int or branch is float for branch in branches)
    if tag == "tag:yaml.org,2002:float":
        return not any(branch is float for branch in branches)
    if tag == "tag:yaml.org,2002:timestamp":
        return not any(
            isinstance(branch, type) and issubclass(branch, datetime.date)
            for branch in branches
        )
    return False


def _has_numeric_text(annotation: Any) -> bool:
    origin = get_origin(annotation)
    if origin is Annotated:
        args = get_args(annotation)
        return any(isinstance(item, YamlNumericText) for item in args[1:]) or (
            _has_numeric_text(args[0])
        )
    if origin in (Union, UnionType):
        return any(_has_numeric_text(arg) for arg in get_args(annotation))
    return False


def _fields_by_key(model: Type[BaseModel]) -> dict[str, _FieldSpec]:
    fields: dict[str, _FieldSpec] = {}
    config = model.model_config
    for name, field in model.model_fields.items():
        alias = field.validation_alias or field.alias
        spec = _FieldSpec(
            field.annotation,
            any(isinstance(item, YamlNumericText) for item in field.metadata)
            or _has_numeric_text(field.annotation),
        )
        if (
            config.get("validate_by_name", config.get("populate_by_name", False))
            or alias is None
        ):
            fields[name] = spec
        if isinstance(alias, str) and config.get("validate_by_alias", True):
            fields[alias] = spec
    return fields


def _construct(
    loader: _SchemaLoader,
    node: Node,
    annotation: Any,
    active: set[Node],
    numeric_text: bool = False,
) -> Any:
    if node in active:
        raise yaml.constructor.ConstructorError(
            "while constructing a document",
            node.start_mark,
            "found recursive alias",
            node.start_mark,
        )
    active.add(node)
    try:
        return _construct_value(loader, node, annotation, active, numeric_text)
    finally:
        active.remove(node)


def _construct_value(
    loader: _SchemaLoader,
    node: Node,
    annotation: Any,
    active: set[Node],
    numeric_text: bool,
) -> Any:
    if (
        isinstance(node, ScalarNode)
        and not (
            (numeric_text or _has_numeric_text(annotation))
            and node.tag in _NUMERIC_TAGS
        )
        and _should_preserve_scalar_text(annotation, node.tag)
    ):
        return node.value

    unwrapped = _unwrap_type(annotation)
    if (
        isinstance(node, MappingNode)
        and node.tag == BaseResolver.DEFAULT_MAPPING_TAG
        and isinstance(unwrapped, type)
        and issubclass(unwrapped, BaseModel)
    ):
        if unwrapped not in loader.field_specs:
            loader.field_specs[unwrapped] = _fields_by_key(unwrapped)
        return _construct_mapping(loader, node, loader.field_specs[unwrapped], active)

    origin = get_origin(unwrapped)
    if (
        isinstance(node, SequenceNode)
        and node.tag == BaseResolver.DEFAULT_SEQUENCE_TAG
        and origin in (list, tuple)
    ):
        args = get_args(unwrapped)
        if origin is list or (len(args) == 2 and args[1] is Ellipsis):
            item_type = args[0] if args else Any
            return [_construct(loader, item, item_type, active) for item in node.value]
        return [
            _construct(loader, item, args[i] if i < len(args) else Any, active)
            for i, item in enumerate(node.value)
        ]

    return loader.construct_object(node, deep=True)  # type: ignore[no-untyped-call]


def _construct_mapping(
    loader: _SchemaLoader,
    node: MappingNode,
    fields: dict[str, _FieldSpec],
    active: set[Node],
) -> dict[Any, Any]:
    # Match SafeLoader's merge-key precedence before selecting field types. Do not
    # cache the values: an alias can be used in fields with different types.
    loader.flatten_mapping(node)
    result: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        if (
            isinstance(key_node, ScalarNode)
            and key_node.tag in _SCALAR_TAGS
            and key_node.value in fields
        ):
            # Validate the tag's payload even though the schema key uses its text.
            loader.construct_object(key_node, deep=True)  # type: ignore[no-untyped-call]
            key = key_node.value
        else:
            key = loader.construct_object(key_node, deep=True)  # type: ignore[no-untyped-call]
        try:
            hash(key)
        except TypeError as exc:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                "found unhashable key",
                key_node.start_mark,
            ) from exc
        spec = fields.get(key, _FieldSpec(Any))
        result[key] = _construct(
            loader, value_node, spec.annotation, active, spec.numeric_text
        )
    return result


def load_schema_yaml(stream: Union[str, IO[Any]], schema: Type[BaseModel]) -> Any:
    """Load a YAML document, preserving scalar text according to a Pydantic schema.

    For fields declared as ``str`` (or string ``Enum``, optionally nullable),
    unquoted YAML scalars such as ``no``, ``001``, or ``2026-12-11`` keep their
    original text instead of being coerced to booleans, numbers, or dates. For
    mixed unions combining ``str`` with numeric types (e.g. ``float | str``),
    numeric scalars stay numbers while other non-null scalars stay strings.

    Fields marked with ``YamlNumericText`` construct numbers normally, allowing
    Pydantic to normalize numeric expression text. Schema traversal supports
    nested models, lists, tuples, nullable types, and simple field aliases.
    Other annotations use ordinary SafeLoader construction. The result is raw
    data; callers must validate it using the supplied schema.
    """
    loader = _SchemaLoader(stream)
    try:
        node = loader.get_single_node()
        if node is None:
            return None
        return _construct(loader, node, schema, set())
    finally:
        loader.dispose()  # type: ignore[no-untyped-call]


_ModelT = TypeVar("_ModelT", bound=BaseModel)


def load_yaml_model(stream: Union[str, IO[Any]], schema: Type[_ModelT]) -> _ModelT:
    """Load and validate a YAML document using the same schema."""
    return schema.model_validate(load_schema_yaml(stream, schema))

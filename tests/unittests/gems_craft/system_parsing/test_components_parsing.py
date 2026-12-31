import io
from pathlib import Path

import numpy as np
import pytest
from yaml import dump, safe_load

from gems_craft.expression import literal, maximum, var
from gems_craft.expression.expression import port_field
from gems_craft.model import Constraint, ModelPort, PortType, model
from gems_craft.model.parsing import LibrarySchema, parse_yaml_library
from gems_craft.model.port import PortField, PortFieldDefinition, PortFieldId
from gems_craft.model.resolve_library import resolve_library
from gems_craft.model.variable import float_variable
from gems_craft.study import Component, PortRef, PortsConnection
from gems_craft.study.parsing import (
    ComponentSchema,
    SystemSchema,
    load_input_system,
    parse_yaml_system,
    write_yaml_system,
)
from gems_craft.study.resolve_components import build_data_base, resolve_system
from gems_craft.study.validation import check_component_models

COMPO_FILE = Path(__file__).parent / "systems/system.yml"


@pytest.fixture
def input_system() -> SystemSchema:
    with COMPO_FILE.open() as c:
        return parse_yaml_system(c)


@pytest.fixture
def input_library() -> LibrarySchema:
    library = Path(__file__).parent / "libs/lib_unittest.yml"

    with library.open() as lib:
        return parse_yaml_library(lib)


def test_parsing_components_ok(
    input_system: SystemSchema, input_library: LibrarySchema
) -> None:
    assert len(input_system.components) == 3
    assert input_system.connections is not None
    assert len(input_system.connections) == 2
    lib_dict = resolve_library([input_library])
    result = resolve_system(input_system, lib_dict)

    assert len(result.components) == 3
    assert len(result.connections) == 2


def test_check_component_models_ok(
    input_system: SystemSchema, input_library: LibrarySchema
) -> None:
    result_lib = resolve_library([input_library])
    result_system = resolve_system(input_system, result_lib)
    check_component_models(result_system, result_lib["basic"].models)


def test_load_input_system_ok(tmp_path: Path) -> None:
    data = safe_load(COMPO_FILE.read_text())
    system_only = data["system"]
    file_for_load = tmp_path / "system.yml"
    file_for_load.write_text(dump(system_only))

    result = load_input_system(file_for_load)

    assert isinstance(result, SystemSchema)
    assert len(result.components) == 3
    assert result.components[0].id == "N"
    assert result.components[1].id == "G"
    assert result.components[2].id == "D"
    assert result.connections is not None
    assert len(result.connections) == 2


def test_load_input_system_invalid_yaml_raises_value_error(tmp_path: Path) -> None:
    data = safe_load(COMPO_FILE.read_text())
    system_only = data["system"].copy()
    system_only["unknown_field"] = "not_allowed"
    bad_file = tmp_path / "system.yml"
    bad_file.write_text(dump(system_only))

    with pytest.raises(ValueError, match="An error occurred during parsing"):
        load_input_system(bad_file)


def test_load_input_system_missing_file_raises_error() -> None:
    missing = Path(__file__).parent / "systems/does_not_exist.yml"

    with pytest.raises(FileNotFoundError):
        load_input_system(missing)


def test_check_component_models_ko(
    input_system: SystemSchema, input_library: LibrarySchema
) -> None:
    result_lib = resolve_library([input_library])
    result_comp = resolve_system(input_system, result_lib)
    result_lib["basic"].models.pop("basic.generator")
    with pytest.raises(
        ValueError,
        match=r"Error: Component G has invalid model ID: basic.generator",
    ):
        check_component_models(result_comp, result_lib["basic"].models)


# ---------------------------------------------------------------------------
# sum_connections linearity checks
# ---------------------------------------------------------------------------

_MY_PORT_TYPE = PortType(id="my_port_type", fields=[PortField("flow")])

_NONLINEAR_GENERATOR = model(
    id="NONLINEAR_GEN",
    variables=[float_variable("x"), float_variable("y")],
    ports=[ModelPort(port_type=_MY_PORT_TYPE, port_name="my_port")],
    port_fields_definitions=[
        PortFieldDefinition(
            port_field=PortFieldId("my_port", "flow"),
            definition=maximum(var("x"), var("y")),
        )
    ],
)

_LINEAR_GENERATOR = model(
    id="LINEAR_GEN",
    variables=[float_variable("x")],
    ports=[ModelPort(port_type=_MY_PORT_TYPE, port_name="my_port")],
    port_fields_definitions=[
        PortFieldDefinition(
            port_field=PortFieldId("my_port", "flow"),
            definition=var("x"),
        )
    ],
)

_NODE_WITH_SUM_CONNECTIONS = model(
    id="NODE",
    ports=[ModelPort(port_type=_MY_PORT_TYPE, port_name="my_port")],
    binding_constraints=[
        Constraint(
            name="Balance",
            expression=port_field("my_port", "flow").sum_connections() == literal(0),
        )
    ],
)


def test_sum_connections_with_nonlinear_port_field_raises() -> None:
    gen = Component(id="G", model=_NONLINEAR_GENERATOR)
    node = Component(id="N", model=_NODE_WITH_SUM_CONNECTIONS)
    with pytest.raises(ValueError, match="non-linear"):
        PortsConnection(PortRef(gen, "my_port"), PortRef(node, "my_port"))


def test_sum_connections_with_linear_port_field_ok() -> None:
    gen = Component(id="G", model=_LINEAR_GENERATOR)
    node = Component(id="N", model=_NODE_WITH_SUM_CONNECTIONS)
    PortsConnection(PortRef(gen, "my_port"), PortRef(node, "my_port"))


# ---------------------------------------------------------------------------
# model / system properties compatibility checks
# ---------------------------------------------------------------------------

_SYSTEM_WITH_COMPONENT_PROPERTIES = """\
system:
  id: basic_example
  components:
    - id: load
      model: basic.demand
      parameters:
        - id: demand
          time-dependent: true
          scenario-dependent: true
          value: load_data
    - id: nuclear_1
      model: basic.generator
      parameters:
        - id: cost
          value: 30
        - id: p_max
          value: 100
      properties:
        - id: technology
          value: nuclear
        - id: company
          value: rhonepower
"""


def test_parse_yaml_system_properties_optional_and_normalized() -> None:
    system = parse_yaml_system(io.StringIO(_SYSTEM_WITH_COMPONENT_PROPERTIES))
    props_by_id = {c.id: c.properties for c in system.components}
    assert props_by_id["load"] is None
    raw = props_by_id["nuclear_1"]
    assert isinstance(raw, list) and len(raw) == 2
    assert [p.model_dump() for p in raw] == [
        {"id": "technology", "value": "nuclear"},
        {"id": "company", "value": "rhonepower"},
    ]


def test_resolve_system_normalizes_list_properties_to_dict(
    input_library: LibrarySchema,
) -> None:
    system = parse_yaml_system(io.StringIO(_SYSTEM_WITH_COMPONENT_PROPERTIES))
    lib_dict = resolve_library([input_library])
    resolved = resolve_system(system, lib_dict)
    assert resolved.get_component("nuclear_1").properties == {
        "technology": "nuclear",
        "company": "rhonepower",
    }


_SYSTEM_WITH_DUPLICATE_COMPONENT_IDS = """\
system:
  components:
    - id: generator
      model: basic.generator
    - id: node
      model: basic.node
    - id: generator
      model: basic.demand
"""


def test_parse_yaml_system_duplicate_component_ids_raises() -> None:
    with pytest.raises(
        ValueError, match="Duplicate component id in system: 'generator'"
    ):
        parse_yaml_system(io.StringIO(_SYSTEM_WITH_DUPLICATE_COMPONENT_IDS))


def test_write_yaml_system_duplicate_component_ids_raises(tmp_path: Path) -> None:
    system = SystemSchema(
        components=[
            ComponentSchema(id="generator", model="basic.generator"),
            ComponentSchema(id="generator", model="basic.demand"),
        ]
    )
    with pytest.raises(
        ValueError, match="Duplicate component id in system: 'generator'"
    ):
        write_yaml_system(system, tmp_path / "system.yml")
    assert not (tmp_path / "system.yml").exists()


_SYSTEM_WITH_PROPERTIES_MISSING_KEY = """\
system:
  components:
    - id: A
      model: basic.area
      properties:
        - value: nuclear
"""


def test_parse_yaml_system_properties_missing_key_raises() -> None:
    with pytest.raises(ValueError):
        parse_yaml_system(io.StringIO(_SYSTEM_WITH_PROPERTIES_MISSING_KEY))


_SYSTEM_WITH_PROPERTIES_DUPLICATE_KEYS = """\
system:
  components:
    - id: A
      model: basic.node
      properties:
        - id: technology
          value: nuclear
        - id: technology
          value: gas
"""


def test_resolve_component_properties_duplicate_keys_raises(
    input_library: LibrarySchema,
) -> None:
    system = parse_yaml_system(io.StringIO(_SYSTEM_WITH_PROPERTIES_DUPLICATE_KEYS))
    lib_dict = resolve_library([input_library])
    with pytest.raises(ValueError, match="duplicate properties id"):
        resolve_system(system, lib_dict)


_SYSTEM_WITH_SYSTEM_LEVEL_PROPERTIES = """\
system:
  properties:
    technology: nuclear
  components:
    - id: A
      model: basic.area
"""


def test_parse_yaml_system_system_level_properties_rejected() -> None:
    with pytest.raises(ValueError):
        parse_yaml_system(io.StringIO(_SYSTEM_WITH_SYSTEM_LEVEL_PROPERTIES))


# --- model-declared properties ---

_LIB_WITH_MODEL_PROPERTIES = """\
library:
  id: basic
  models:
    - id: generator
      properties:
        - id: technology
"""


def test_resolve_component_with_declared_property_ok() -> None:
    lib = parse_yaml_library(io.StringIO(_LIB_WITH_MODEL_PROPERTIES))
    system = parse_yaml_system(io.StringIO("""\
system:
  components:
    - id: G
      model: basic.generator
      properties:
        - id: technology
          value: nuclear
"""))
    resolved = resolve_system(system, resolve_library([lib]))
    assert resolved.get_component("G").properties == {"technology": "nuclear"}


def test_resolve_component_missing_declared_property_raises() -> None:
    lib = parse_yaml_library(io.StringIO(_LIB_WITH_MODEL_PROPERTIES))
    system = parse_yaml_system(io.StringIO("""\
system:
  components:
    - id: G
      model: basic.generator
"""))
    with pytest.raises(ValueError, match="technology"):
        resolve_system(system, resolve_library([lib]))


# --- model-declared parameters ---

_LIB_WITH_MODEL_PARAMETERS = """\
library:
  id: basic
  models:
    - id: generator
      parameters:
        - id: cost
          time-dependent: false
          scenario-dependent: false
        - id: p_max
          time-dependent: false
          scenario-dependent: false
"""


def test_resolve_component_with_declared_parameters_ok() -> None:
    lib = parse_yaml_library(io.StringIO(_LIB_WITH_MODEL_PARAMETERS))
    system = parse_yaml_system(io.StringIO("""\
system:
  components:
    - id: G
      model: basic.generator
      parameters:
        - id: cost
          value: 30
        - id: p_max
          value: 100
"""))
    resolved = resolve_system(system, resolve_library([lib]))
    assert resolved.get_component("G") is not None


def test_resolve_component_missing_declared_parameter_raises() -> None:
    lib = parse_yaml_library(io.StringIO(_LIB_WITH_MODEL_PARAMETERS))
    system = parse_yaml_system(io.StringIO("""\
system:
  components:
    - id: G
      model: basic.generator
      parameters:
        - id: cost
          value: 30
"""))
    with pytest.raises(ValueError, match="p_max"):
        resolve_system(system, resolve_library([lib]))


def test_resolve_component_extra_undeclared_property_allowed() -> None:
    lib = parse_yaml_library(io.StringIO(_LIB_WITH_MODEL_PROPERTIES))
    system = parse_yaml_system(io.StringIO("""\
system:
  components:
    - id: G
      model: basic.generator
      properties:
        - id: technology
          value: nuclear
        - id: company
          value: rhonepower
"""))
    resolved = resolve_system(system, resolve_library([lib]))
    assert resolved.get_component("G").properties == {
        "technology": "nuclear",
        "company": "rhonepower",
    }


def test_parse_yaml_system_rejects_key_outside_system() -> None:
    system = """
system:
  id: s
  components: []
connections:
  - component1: a
    port1: p
    component2: b
    port2: p
"""
    with pytest.raises(
        ValueError, match=r"connections\n\s+Extra inputs are not permitted"
    ):
        parse_yaml_system(io.StringIO(system))


def test_parse_yaml_system_lists_all_keys_outside_system() -> None:
    system = "system:\n  id: s\nconnections: []\nmodel-libraries: lib\n"

    with pytest.raises(ValueError) as error:
        parse_yaml_system(io.StringIO(system))
    message = str(error.value)
    assert "2 validation errors" in message
    assert "\nconnections\n" in message
    assert "\nmodel-libraries\n" in message


def test_parse_yaml_system_without_system_key_raises() -> None:
    system = "id: s\ncomponents: []\n"

    with pytest.raises(ValueError, match=r"system\n\s+Field required"):
        parse_yaml_system(io.StringIO(system))


def test_parse_yaml_empty_system_file_raises() -> None:
    with pytest.raises(
        ValueError,
        match="Input should be a valid dictionary or instance of SystemFileSchema",
    ):
        parse_yaml_system(io.StringIO(""))


@pytest.mark.parametrize("system", ["system:\n", "system: [1, 2]\n"])
def test_parse_yaml_system_with_empty_section_raises(system: str) -> None:
    with pytest.raises(
        ValueError,
        match="Input should be a valid dictionary or instance of SystemSchema",
    ):
        parse_yaml_system(io.StringIO(system))


def test_parse_yaml_system_error_names_the_file(tmp_path: Path) -> None:
    system_file = tmp_path / "system.yml"
    system_file.write_text("system:\n  id: s\nconnections: []\n")

    with system_file.open() as f:
        with pytest.raises(ValueError) as error:
            parse_yaml_system(f)
    assert f"Invalid system file {system_file}:" in str(error.value)


def test_parse_yaml_system_preserves_strings_and_numeric_or_boolean_types() -> None:
    system = parse_yaml_system(io.StringIO("""\
system:
  id: no
  components:
    - id: 001
      model: lib.model
      properties:
        - id: district
          value: no
      parameters:
        - id: no
          value: 12.5
          time-dependent: no
        - id: series_param
          value: no
          time-dependent: yes
"""))
    assert system.id == "no"
    component = system.components[0]
    assert component.id == "001"
    assert component.properties is not None
    assert component.properties[0].id == "district"
    assert component.properties[0].value == "no"
    assert component.parameters is not None
    num_param, str_param = component.parameters
    assert num_param.id == "no"
    assert num_param.value == 12.5
    assert isinstance(num_param.value, float)
    assert num_param.time_dependent is False
    assert str_param.value == "no"
    assert isinstance(str_param.value, str)
    assert str_param.time_dependent is True


def test_load_input_system_preserves_string_scalars(tmp_path: Path) -> None:
    system_file = tmp_path / "system.yml"
    system_file.write_text("""\
id: no
components:
  - id: 001
    model: lib.model
    properties:
      - id: district
        value: no
""")
    system = load_input_system(system_file)
    assert system.id == "no"
    assert system.components[0].id == "001"
    assert system.components[0].properties is not None
    assert system.components[0].properties[0].value == "no"


@pytest.mark.parametrize("series", ["no", "yes", "true"])
def test_ambiguous_series_name_loads_into_database(tmp_path: Path, series: str) -> None:
    (tmp_path / f"{series}.txt").write_text("2.5\n3.5\n")
    system = parse_yaml_system(io.StringIO(f"""\
system:
  id: no
  components:
    - id: 001
      model: lib.generator
      parameters:
        - id: availability
          value: {series}
          time-dependent: true
        - id: capacity
          value: 100
"""))
    database = build_data_base(system, tmp_path)
    assert system.id == "no"
    np.testing.assert_array_equal(
        database.get_values("001", "availability", [0, 1], None), [2.5, 3.5]
    )
    assert database.get_values("001", "capacity", None, None) == 100


def test_boolean_like_constant_reports_numeric_requirement(tmp_path: Path) -> None:
    system = parse_yaml_system(io.StringIO("""\
system:
  components:
    - id: c
      model: lib.m
      parameters:
        - id: p
          value: true
"""))
    with pytest.raises(ValueError, match="float value is expected.*true"):
        build_data_base(system, tmp_path)


def test_system_round_trip_preserves_ambiguous_strings(tmp_path: Path) -> None:
    system = parse_yaml_system(io.StringIO("""\
system:
  id: no
  components:
    - id: 001
      model: lib.model
      parameters:
        - id: yes
          value: no
          time-dependent: true
      properties:
        - id: 010
          value: 001
"""))
    path = tmp_path / "system.yml"
    write_yaml_system(system, path)
    with path.open() as stream:
        assert parse_yaml_system(stream) == system

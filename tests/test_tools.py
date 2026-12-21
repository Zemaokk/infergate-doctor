"""注册表里每个工具的结构检查：schema 由 input_schema 生成，函数签名统一为 (params, context)。"""

import inspect

import pytest

import infergate_doctor.tools

TOOLS = list(infergate_doctor.tools.REGISTRY.values())


@pytest.mark.parametrize("tool", TOOLS, ids=[t.name for t in TOOLS])
def test_schema_matches_input_schema(tool):
    fn_schema = tool.schema["function"]
    assert fn_schema["name"] == tool.name
    assert set(fn_schema["parameters"]["properties"]) == set(
        tool.input_schema.model_fields
    )


@pytest.mark.parametrize("tool", TOOLS, ids=[t.name for t in TOOLS])
def test_fn_takes_params_and_context(tool):
    assert list(inspect.signature(tool.fn).parameters) == ["params", "context"]


def test_registry_keys_match_tool_names():
    for name, tool in infergate_doctor.tools.REGISTRY.items():
        assert name == tool.name

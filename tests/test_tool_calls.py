"""run_tool_call 的确定性测试：不调用模型，手工构造 tool_call。

约定：tool_call 是真实的 SDK 对象，function.arguments 是 JSON **字符串**（模型生成的原始文本），不是 dict。
"""

import json

import pytest
from openai.types.chat import ChatCompletionMessageFunctionToolCall
from pydantic import BaseModel

import infergate_doctor.tools
from infergate_doctor.tools.base import Tool
from infergate_doctor.tools.run_tool_call import run_tool_call
from infergate_doctor.tools.tool_use_context import ToolUseContext


CTX = ToolUseContext()  # 计算器和时间工具不需要外部依赖


def make_call(
    name: str, arguments: str, call_id: str = "call_test"
) -> ChatCompletionMessageFunctionToolCall:
    """构造一个真实的 SDK tool_call。arguments 必须是字符串。"""
    return ChatCompletionMessageFunctionToolCall.model_validate(
        {
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": arguments},
        }
    )


def assert_is_tool_message(msg: dict, call_id: str) -> None:
    """无论成功失败，返回值都必须是一条能直接追加进 messages 的 tool 消息。"""
    assert msg["role"] == "tool"
    assert msg["tool_call_id"] == call_id
    assert isinstance(msg["content"], str)
    json.dumps(msg)  # 必须可序列化


# ---------- 成功路径 ----------


def test_normal_tool_call():
    tool_result = run_tool_call(
        make_call("calculator", '{"expression": "1+2"}', "call_ok"),
        registry=infergate_doctor.tools.REGISTRY,
        context=CTX,
    )
    assert_is_tool_message(tool_result.message, "call_ok")
    assert tool_result.message["content"] == "result is 3"
    assert tool_result.is_error is False
    assert tool_result.error is None


def test_real_sdk_shape():
    """用真实的 SDK 对象生成输入，防止测试数据和线上数据形状不一致。"""
    sdk_call = ChatCompletionMessageFunctionToolCall.model_validate(
        {
            "id": "call_sdk",
            "type": "function",
            "function": {"name": "calculator", "arguments": '{"expression": "6 / 4"}'},
        }
    )
    tool_result = run_tool_call(
        sdk_call,
        registry=infergate_doctor.tools.REGISTRY,
        context=CTX,
    )
    assert_is_tool_message(tool_result.message, "call_sdk")
    assert tool_result.message["content"] == "result is 1.5"
    assert tool_result.is_error is False
    assert tool_result.error is None


def test_negative_number_supported():
    tool_result = run_tool_call(
        make_call("calculator", '{"expression": "-3 * 2"}'),
        registry=infergate_doctor.tools.REGISTRY,
        context=CTX,
    )
    assert tool_result.message["content"] == "result is -6"
    assert tool_result.is_error is False
    assert tool_result.error is None


# ---------- 错误路径：都应返回 error 文本，而不是抛异常 ----------


@pytest.mark.parametrize(
    "name, arguments",
    [
        pytest.param("unknown_tool", '{"expression": "1+2"}', id="unknown-tool"),
        pytest.param("calculator", '{"expression": "1+', id="invalid-json"),
        pytest.param("calculator", '{"expr": "1+2"}', id="wrong-arg-name"),
        pytest.param("calculator", "{}", id="missing-arg"),
        pytest.param("calculator", '"1+2"', id="arguments-not-object"),
        pytest.param(
            "calculator", '{"expression": "2 ** 10"}', id="unsupported-operator"
        ),
        pytest.param(
            "get_current_time", '{"time_zone": "Mars/Base"}', id="bad-timezone"
        ),
    ],
)
def test_error_paths_return_error_message(name, arguments):
    tool_result = run_tool_call(
        make_call(name, arguments, "call_err"),
        registry=infergate_doctor.tools.REGISTRY,
        context=CTX,
    )
    assert_is_tool_message(tool_result.message, "call_err")
    assert tool_result.message["content"].startswith("error")
    assert tool_result.error is not None
    assert tool_result.is_error is True


def test_unknown_tool_names_the_tool():
    tool_result = run_tool_call(
        make_call("unknown_tool", "{}"),
        registry=infergate_doctor.tools.REGISTRY,
        context=CTX,
    )
    assert "unknown_tool" in tool_result.message["content"]
    assert tool_result.error is not None
    assert tool_result.is_error is True


class EmptyInput(BaseModel):
    pass


def test_tool_exception_is_caught_with_injected_registry():
    """利用 registry 参数注入一个必然失败的假工具。"""

    def boom(params: EmptyInput, context: ToolUseContext) -> str:
        raise RuntimeError("disk on fire")

    tool_result = run_tool_call(
        make_call("boom", "{}"),
        registry={
            "boom": Tool(
                name="boom",
                description="boom_description",
                input_schema=EmptyInput,
                fn=boom,
            )
        },
        context=CTX,
    )
    assert_is_tool_message(tool_result.message, "call_test")
    assert "disk on fire" in tool_result.message["content"]
    assert tool_result.is_error is True
    assert "RuntimeError" in tool_result.error


def test_non_str_return_is_error():
    """工具返回非字符串（例如 bytes）时不能原样发给 API，要作为工具错误。"""

    def returns_bytes(params: EmptyInput, context: ToolUseContext) -> str:
        return b"raw"

    tool_result = run_tool_call(
        make_call("raw", "{}"),
        registry={
            "raw": Tool(
                name="raw", description="d", input_schema=EmptyInput, fn=returns_bytes
            )
        },
        context=CTX,
    )
    assert tool_result.is_error is True
    assert "TypeError" in tool_result.error


def test_validation_error_names_the_field_without_doc_url():
    """参数错误时，模型应看到是哪个字段出了问题，而不是一段文档链接。"""
    tool_result = run_tool_call(
        make_call("calculator", '{"expr": "1+2"}'),
        registry=infergate_doctor.tools.REGISTRY,
        context=CTX,
    )
    content = tool_result.message["content"]
    assert tool_result.is_error is True
    assert tool_result.error.startswith("ValidationError")
    assert "expression" in content  # 缺少的必填字段
    assert "expr" in content  # 不允许的多余字段
    assert "errors.pydantic.dev" not in content

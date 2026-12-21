from dataclasses import dataclass

from openai.types.chat import ChatCompletionMessageFunctionToolCall as ToolCall
from pydantic import BaseModel, ValidationError

from infergate_doctor.tools.base import Tool
from infergate_doctor.tools.tool_use_context import ToolUseContext


@dataclass(frozen=True)
class ToolResult:
    message: dict  # 发给模型的 tool 消息
    is_error: bool  # 给 harness / trace 的机器可读标志
    error: str | None  # 原始错误类型与信息，成功时为 None
    params: BaseModel | None = (
        None  # 校验通过的参数；终止工具的参数就是 Agent 的最终结果
    )


def _tool_message(tool_call: ToolCall, content: str) -> dict:
    """生成 ToolMessage 的辅助函数: success"""
    return {"role": "tool", "tool_call_id": tool_call.id, "content": content}


# 生成 ToolMessage 的辅助函数：error
def _failed(tool_call: ToolCall, content: str, error: str) -> ToolResult:
    """生成 ToolMessage 的辅助函数: error"""
    return ToolResult(
        message=_tool_message(tool_call, content), is_error=True, error=error
    )


def _describe_validation_error(e: ValidationError) -> str:
    """把 pydantic 的校验错误压成一行给模型看: 去掉文档链接，只留字段和原因。"""
    parts = []
    for err in e.errors(include_url=False):
        loc = ".".join(str(x) for x in err["loc"]) or "(arguments)"
        parts.append(f"{loc}: {err['msg']}")
    return "; ".join(parts)


def run_tool_call(
    tool_call: ToolCall, registry: dict[str, Tool], context: ToolUseContext
) -> ToolResult:
    tool_name = tool_call.function.name
    tool = registry.get(tool_name)
    if tool is None:
        return _failed(
            tool_call,
            f"error: unknown tool {tool_name}",
            f"UnknownTool: unknown tool {tool_name}",
        )

    # 参数解析与校验：在 harness 里统一做一次，工具拿到的一定是校验过的对象
    try:
        params = tool.input_schema.model_validate_json(tool_call.function.arguments)
    except ValidationError as e:
        detail = _describe_validation_error(e)
        return _failed(
            tool_call,
            f"error: invalid arguments: {detail}",
            f"ValidationError: {detail}",
        )

    # 执行工具：任何异常都转成 tool 消息交给模型，不让 Agent 崩溃
    try:
        content = tool.fn(params, context)
        if not isinstance(content, str):  # 这里防御一下，防止工具返回非 str 格式
            raise TypeError(f"tool returned {type(content).__name__}, expected str")
    except Exception as e:
        return _failed(
            tool_call,
            f"error: {e}",
            f"{type(e).__name__}: {e}",
        )

    return ToolResult(
        message=_tool_message(tool_call, content),
        is_error=False,
        error=None,
        params=params,
    )

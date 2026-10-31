import json
from dataclasses import dataclass


@dataclass(frozen=True)
class ToolResult:
    message: dict  # 发给模型的消息
    is_error: bool
    error: str | None


def run_tool_call(tool_call: dict, registry: dict) -> ToolResult:
    tool_name = tool_call["function"]["name"]
    if tool_name in registry:
        try:
            # 执行工具：返回的参数值是一个 json str，需要先转换为字典再解包
            res = registry[tool_name].fn(
                **json.loads(tool_call["function"]["arguments"])
            )
            return ToolResult(
                message={
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "content": res,
                },
                is_error=False,
                error=None,
            )
        except Exception as e:
            return ToolResult(
                message={
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "content": f"error: {e}",
                },
                is_error=True,
                error=f"{type(e).__name__}: {e}",
            )
    # 处理找不到工具的情况
    else:
        return ToolResult(
            message={
                "role": "tool",
                "tool_call_id": tool_call["id"],
                "content": f"error: unknown tool {tool_name}",
            },
            is_error=True,
            error=f"UnknownTool: unknown tool {tool_name}",
        )

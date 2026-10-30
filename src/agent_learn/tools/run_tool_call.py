import json


def run_tool_call(tool_call: dict, registry: dict) -> dict:
    tool_name = tool_call["function"]["name"]
    if tool_name in registry:
        try:
            # 执行工具：返回的参数值是一个 json str，需要先转换为字典再解包
            res = registry[tool_name].fn(
                **json.loads(tool_call["function"]["arguments"])
            )
        except Exception as e:
            res = f"error: {e}"
        return {"role": "tool", "tool_call_id": tool_call["id"], "content": res}
    # 处理找不到工具的情况
    else:
        return {
            "role": "tool",
            "tool_call_id": tool_call["id"],
            "content": f"error: unknown tool {tool_name}",
        }

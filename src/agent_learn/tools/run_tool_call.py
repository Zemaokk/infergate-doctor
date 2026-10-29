import json

from agent_learn.tools.calculator import calculator as calculator_fn
from agent_learn.tools.get_current_time import get_current_time as get_current_time_fn

fn_dict = {"get_current_time": get_current_time_fn, "calculator": calculator_fn}


def run_tool_call(tool_call: dict, fn_dict: dict = fn_dict) -> dict:
    tool_name = tool_call["function"]["name"]
    if tool_name in fn_dict:
        try:
            # 执行工具：返回的参数值是一个 json str，需要先转换为字典再解包
            res = fn_dict[tool_name](**json.loads(tool_call["function"]["arguments"]))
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

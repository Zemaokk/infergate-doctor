import json
import os

import rich
from dotenv import load_dotenv
from openai import OpenAI

from agent_learn.tools.calculator import calculator as calculator_fn
from agent_learn.tools.get_current_time import get_current_time as get_current_time_fn

load_dotenv()
api_key = os.getenv("APIKEY")

MAX_STEPS = 1

client = OpenAI(base_url="https://api.waytocc.com/v1", api_key=api_key)

get_current_time = {
    "type": "function",
    "function": {
        "name": "get_current_time",
        "description": "查询当前时间",
        "parameters": {
            "type": "object",
            "properties": {
                "time_zone": {
                    "type": "string",
                    "description": "IANA 时区名，如 Asia/Shanghai",
                }
            },
            "required": ["time_zone"],
        },
    },
}

calculator = {
    "type": "function",
    "function": {
        "name": "calculator",
        "description": "精确计算四则运算表达式，凡涉及数值计算都应调用，不要心算。支持加法、减法、乘法、除法，除此之外的所有运算均不支持，支持括号、小数、负数",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "数学运算表达式，可以使用 + - * /、括号、整数、小数、负号，例如 (24 - 19) * 60",
                }
            },
            "required": ["expression"],
        },
    },
}

messages = [{"role": "user", "content": "离北京时间今天午夜还有多久？"}]

fn_dict = {"get_current_time": get_current_time_fn, "calculator": calculator_fn}

count = 1
while count <= MAX_STEPS:
    count += 1

    response = client.chat.completions.create(
        model="gpt-6-luna",
        messages=messages,
        tools=[get_current_time, calculator],
    )

    rich.print(response)

    # 处理异常情况
    if response.choices[0].finish_reason not in ("tool_calls", "stop"):
        print(f"error: finish_reason is {response.choices[0].finish_reason}")
        break

    messages.append(
        {
            "role": response.choices[0].message.role,
            "content": response.choices[0].message.content,
            "tool_calls": [
                tool_call.model_dump()
                for tool_call in response.choices[0].message.tool_calls
            ]
            if response.choices[0].message.tool_calls is not None
            else None,
        }
    )

    if response.choices[0].message.tool_calls is None:
        print(f"{response.choices[0].message.content}")
        break

    for tool_call in response.choices[0].message.tool_calls:
        if tool_call.function.name in fn_dict:
            try:
                # 执行工具
                res = fn_dict[tool_call.function.name](
                    **json.loads(tool_call.function.arguments)
                )
            except Exception as e:
                res = f"error: {e}"
            messages.append(
                {"role": "tool", "tool_call_id": tool_call.id, "content": res}
            )
        # 处理找不到工具的情况
        else:
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": f"error: unknown tool {tool_call.function.name}",
                }
            )
else:
    print(f"error: Hit max_steps = {MAX_STEPS}")

print(json.dumps(messages, ensure_ascii=False, indent=2))

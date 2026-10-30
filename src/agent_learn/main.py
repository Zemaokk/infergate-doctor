import json
import os

import rich
from dotenv import load_dotenv
from openai import OpenAI

import agent_learn.tools
from agent_learn.tools.run_tool_call import run_tool_call

load_dotenv()
api_key = os.getenv("APIKEY")

MAX_STEPS = 5

client = OpenAI(base_url="https://api.waytocc.com/v1", api_key=api_key)

messages = [{"role": "user", "content": "离北京时间今天午夜还有多久？"}]

count = 1
while count <= MAX_STEPS:
    count += 1

    response = client.chat.completions.create(
        model="gpt-6-luna",
        messages=messages,
        tools=[tool.schema for tool in agent_learn.tools.REGISTRY.values()],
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
        messages.append(
            run_tool_call(
                tool_call=tool_call.model_dump(), registry=agent_learn.tools.REGISTRY
            )
        )
else:
    print(f"error: Hit max_steps = {MAX_STEPS}")

print(json.dumps(messages, ensure_ascii=False, indent=2))

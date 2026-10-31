import os
import sys
from dataclasses import dataclass
from typing import Literal

from dotenv import load_dotenv
from openai import APIError, OpenAI

import agent_learn.tools
from agent_learn.tools.run_tool_call import run_tool_call


@dataclass(frozen=True)
class AgentResult:
    content: str | None
    status: Literal["completed", "max_steps", "abnormal_finish"]
    messages: list[dict]
    api_finish_reason: str | None


def run_agent(
    question: str, *, client, model: str, registry: dict, max_steps: int = 5
) -> AgentResult:
    messages = [{"role": "user", "content": question}]
    count = 1
    while count <= max_steps:
        count += 1

        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=[tool.schema for tool in registry.values()],
        )

        # 拼装 assistant message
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

        # 处理异常 finish_reason
        if response.choices[0].finish_reason not in ("tool_calls", "stop"):
            return AgentResult(
                content=None,
                status="abnormal_finish",
                messages=messages,
                api_finish_reason=response.choices[0].finish_reason,
            )

        # 如果 tool_calls 为空，agentic loop 结束返回
        if response.choices[0].message.tool_calls is None:
            return AgentResult(
                content=response.choices[0].message.content,
                status="completed",
                messages=messages,
                api_finish_reason=response.choices[0].finish_reason,
            )

        # 执行工具，并组装上下文
        for tool_call in response.choices[0].message.tool_calls:
            messages.append(
                run_tool_call(
                    tool_call=tool_call.model_dump(),
                    registry=registry,
                ).message
            )

    return AgentResult(
        content=None,
        status="max_steps",
        messages=messages,
        api_finish_reason=response.choices[0].finish_reason,
    )


def main():
    load_dotenv()
    api_key = os.getenv("APIKEY")
    base_url = os.getenv("BASEURL")
    model = os.getenv("MODEL")

    client = OpenAI(base_url=base_url, api_key=api_key, max_retries=5)
    max_steps = 5
    try:
        res = run_agent(
            question="距离北京时间今天午夜还有多久？",
            client=client,
            model=model,
            registry=agent_learn.tools.REGISTRY,
            max_steps=max_steps,
        )
    # 异常，捕获 api 错误
    except APIError as e:
        print(f"error: {e}")
        sys.exit(1)

    # 成功路径
    if res.status == "completed":
        print(res.content)
        sys.exit(0)

    # 异常，api 非正常结束
    elif res.status == "abnormal_finish":
        print(res.messages)
        print(f"error: abnormal_finish by {res.api_finish_reason}")
        sys.exit(1)

    # 异常，达到最大步数
    elif res.status == "max_steps":
        print(res.messages)
        print(f"error: Agent hit max_step = {max_steps}")
        sys.exit(1)

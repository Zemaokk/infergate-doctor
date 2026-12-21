import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

import httpx2
from dotenv import load_dotenv
from openai import APIError, OpenAI
from pydantic import BaseModel

import infergate_doctor.tools
from infergate_doctor.prompts import SYSTEM_PROMPT
from infergate_doctor.tools.run_tool_call import run_tool_call
from infergate_doctor.tools.tool_use_context import ToolUseContext
from infergate_doctor.tracing import Tracer, trace_filename


@dataclass(frozen=True)
class AgentResult:
    content: str | None
    status: Literal["completed", "max_steps", "abnormal_finish"]
    messages: list[dict]
    api_finish_reason: str | None
    # 终止工具（如 submit_verdict）校验通过的参数；没有调用过终止工具时为 None
    submission: BaseModel | None = None


TRACE_RESULT_LIMIT = 4000  # trace 里每个工具结果最多保留的字符数


def _truncate(text: str, limit: int = TRACE_RESULT_LIMIT) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"...(truncated, {len(text) - limit} more chars)"


SUBMISSION_REMINDER = "你还没有调用 submit_verdict。请调用它提交这次诊断的结论；报告已经写好的话，直接提交即可。"


def run_agent(
    question: str,
    *,
    client,
    model: str,
    registry: dict,
    tracer: Tracer,
    context: ToolUseContext,
    max_steps: int = 5,
    system_prompt: str | None = None,
    require_submission: bool = False,
) -> AgentResult:
    """require_submission=True 时（评估用），模型没调用终止工具就想结束，框架提醒它一次交卷；
    提醒后仍不交卷才真正结束。这是接口约定的执行，对所有配置相同，不是诊断方法。"""
    messages = [{"role": "user", "content": question}]
    reminded = False
    if system_prompt is not None:
        messages.insert(0, {"role": "system", "content": system_prompt})
    count = 0

    with tracer.span(
        name="agent.run",
        attributes={
            "model": model,
            "maxsteps": max_steps,
        },
    ) as span_agent_run:
        while count < max_steps:
            count += 1

            with tracer.span(
                name="step", parent=span_agent_run, attributes={"index": count}
            ) as span_step:
                with tracer.span(
                    name="llm.chat", parent=span_step, attributes={"model": model}
                ) as span_llm_chat:
                    response = client.chat.completions.create(
                        model=model,
                        messages=messages,
                        tools=[tool.schema for tool in registry.values()],
                    )

                    # 更新 llm.chat 的 span 参数
                    span_llm_chat.attributes.update(
                        {
                            "finish_reason": response.choices[0].finish_reason,
                            # 中转站背后的模型可能变化：记录 API 实际返回的名字
                            "response_model": response.model,
                            "prompt_tokens": response.usage.prompt_tokens,
                            "completion_tokens": response.usage.completion_tokens,
                            "tool_calls_num": len(
                                response.choices[0].message.tool_calls
                            )
                            if response.choices[0].message.tool_calls is not None
                            else 0,
                        }
                    )

                    # 拼装 assistant message 到 messages 里面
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
                        span_llm_chat.status = "ERROR"  # 记录 llm.chat 的错误
                        span_step.status = "ERROR"
                        span_agent_run.status = "ERROR"
                        span_agent_run.attributes.update(
                            {
                                "result_status": "abnormal_finish",
                                "actual_step_count": count,
                            }
                        )
                        return AgentResult(
                            content=None,
                            status="abnormal_finish",
                            messages=messages,
                            api_finish_reason=response.choices[0].finish_reason,
                        )

                # 如果 tool_calls 为空，agentic loop 结束返回
                if response.choices[0].message.tool_calls is None:
                    if require_submission and not reminded:
                        reminded = True
                        messages.append(
                            {"role": "user", "content": SUBMISSION_REMINDER}
                        )
                        continue
                    span_agent_run.attributes.update(
                        {
                            "result_status": "completed",
                            "actual_step_count": count,
                            "submission_reminded": reminded,
                        }
                    )
                    return AgentResult(
                        content=response.choices[0].message.content,
                        status="completed",
                        messages=messages,
                        api_finish_reason=response.choices[0].finish_reason,
                    )

                # 执行工具，并组装上下文。
                # 同一条消息里的工具全部执行完（每个 tool_call id 都要有回应），再看有没有成功的终止工具
                submission = None
                for tool_call in response.choices[0].message.tool_calls:
                    with tracer.span(
                        name=f"tool.{tool_call.function.name}", parent=span_step
                    ) as span_tool_call:
                        span_tool_call.attributes.update(
                            {
                                "tool_call_id": tool_call.id,
                                "arguments": tool_call.function.arguments,
                            }
                        )
                        tool_result = run_tool_call(
                            tool_call=tool_call,
                            registry=registry,
                            context=context,
                        )
                        messages.append(tool_result.message)

                        # 更新 tool.<name> 参数
                        span_tool_call.attributes.update(
                            {
                                "is_error": tool_result.is_error,
                                # 记录模型看到的工具结果，失败分析时才能区分"数据就是这样"和"读错了"
                                "result": _truncate(tool_result.message["content"]),
                            }
                        )
                        if tool_result.is_error:
                            span_tool_call.status = "ERROR"
                            span_tool_call.attributes.update(
                                {"error": tool_result.error}
                            )
                        elif registry[tool_call.function.name].terminal:
                            submission = tool_result.params

                # 终止工具调用成功：结束循环。
                # 校验失败时 submission 仍为 None，错误已作为 tool 消息回送，模型可以修正后重新提交
                if submission is not None:
                    span_agent_run.attributes.update(
                        {
                            "result_status": "completed",
                            "actual_step_count": count,
                            "submission_reminded": reminded,
                            # 写进 trace，评分时可以只看 trace 文件
                            "submission": submission.model_dump(),
                        }
                    )
                    return AgentResult(
                        content=response.choices[0].message.content,
                        status="completed",
                        messages=messages,
                        api_finish_reason=response.choices[0].finish_reason,
                        submission=submission,
                    )

        # 处理达到 max_steps 的情况
        span_agent_run.status = "ERROR"
        span_agent_run.attributes.update(
            {"result_status": "max_steps", "actual_step_count": count}
        )
        return AgentResult(
            content=None,
            status="max_steps",
            messages=messages,
            api_finish_reason=response.choices[0].finish_reason,
        )


def require_http_url(env_name: str) -> str:
    """读取一个必须是 http(s)://host:port 形式的环境变量，不合法就退出。"""
    value = os.getenv(env_name)
    parsed = urlparse(value or "")
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        print(f"error: {env_name} must look like http://host:port, got {value!r}")
        sys.exit(1)
    return value.rstrip("/")


@dataclass(frozen=True)
class Runtime:
    """运行 Agent 需要的外部依赖，由 .env 构造；main() 和评估运行器共用。"""

    client: OpenAI
    model: str
    context: ToolUseContext
    http_client: httpx2.Client  # 用完要 close


def build_runtime() -> Runtime:
    load_dotenv()
    api_key = os.getenv("APIKEY")
    base_url = os.getenv("BASEURL")
    model = os.getenv("MODEL")

    # 配置错误在启动时就失败，不交给模型处理
    prom_url = require_http_url("PROM_QL_URL")
    jaeger_url = require_http_url("JAEGER_URL")
    loki_url = require_http_url("LOKI_URL")

    client = OpenAI(base_url=base_url, api_key=api_key, max_retries=5)
    http_client = httpx2.Client(timeout=10.0)
    context = ToolUseContext(
        http_client=http_client,
        prometheus_url=prom_url,
        jaeger_url=jaeger_url,
        loki_url=loki_url,
    )
    return Runtime(client=client, model=model, context=context, http_client=http_client)


def main():
    rt = build_runtime()
    client, model, context, http_client = (
        rt.client,
        rt.model,
        rt.context,
        rt.http_client,
    )

    tracer = Tracer()
    max_steps = 10
    try:
        res = run_agent(
            question="现在 InferGate 健康吗？依据是什么？",
            client=client,
            model=model,
            registry=infergate_doctor.tools.REGISTRY,
            tracer=tracer,
            context=context,
            max_steps=max_steps,
            system_prompt=SYSTEM_PROMPT,
        )
    # 异常，捕获 api 错误
    except APIError as e:
        print(f"error: {e}")
        sys.exit(1)
    finally:
        http_client.close()
        output_path = Path(f"traces/{trace_filename(tracer)}.json")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(tracer.to_json())

    # 成功路径
    if res.status == "completed":
        print(res.content)
        if res.submission is not None:
            print(f"\nsubmission: {res.submission.model_dump_json()}")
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

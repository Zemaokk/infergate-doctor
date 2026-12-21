import copy
import json
import types

from openai.types.chat import ChatCompletion

import infergate_doctor.tools
from infergate_doctor.main import run_agent
from infergate_doctor.tools.tool_use_context import ToolUseContext
from infergate_doctor.tracing import Span, Tracer


def tool_call_response(name: str, arguments: dict, call_id: str) -> ChatCompletion:
    args_str = json.dumps(arguments)
    return ChatCompletion.model_validate(
        {
            "id": "chatcmpl-abc123",
            "object": "chat.completion",
            "created": 1699896916,
            "model": "gpt-6-astra",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": call_id,
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": args_str,
                                },
                            }
                        ],
                    },
                    "logprobs": None,
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {
                "prompt_tokens": 82,
                "completion_tokens": 17,
                "total_tokens": 99,
                "completion_tokens_details": {
                    "reasoning_tokens": 0,
                    "accepted_prediction_tokens": 0,
                    "rejected_prediction_tokens": 0,
                },
            },
        }
    )


def text_response(content: str, finish_reason: str = "stop") -> ChatCompletion:
    return ChatCompletion.model_validate(
        {
            "id": "chatcmpl-B9MBs8CjcvOU2jLn4n570S5qMJKcT",
            "object": "chat.completion",
            "created": 1741569952,
            "model": "gpt-6-astra",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": content,
                        "refusal": None,
                        "annotations": [],
                    },
                    "logprobs": None,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": 19,
                "completion_tokens": 10,
                "total_tokens": 29,
                "prompt_tokens_details": {"cached_tokens": 0, "audio_tokens": 0},
                "completion_tokens_details": {
                    "reasoning_tokens": 0,
                    "audio_tokens": 0,
                    "accepted_prediction_tokens": 0,
                    "rejected_prediction_tokens": 0,
                },
            },
            "service_tier": "default",
        }
    )


def spans_named(spans: list[Span], name: str) -> list[Span]:
    return [s for s in spans if s.name == name]


class FakeCompletions:
    def __init__(self, responses: list[ChatCompletion]):
        self.responses = responses
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        return self.responses.pop(0)


# 正常完成：调用计算器 1+2 → 文本"答案是 3"
def test_normal_path():
    fake = FakeCompletions(
        responses=[
            tool_call_response(
                name="calculator",
                arguments={"expression": "1+2"},
                call_id="call_calculator_abc",
            ),
            text_response(
                content="答案是 3",
            ),
        ]
    )
    client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=fake))
    t = Tracer()
    result = run_agent(
        question="1+2等于几",
        client=client,
        model="gpt-6-astra",
        registry=infergate_doctor.tools.REGISTRY,
        tracer=t,
        context=ToolUseContext(),
    )

    # 检查 agent result
    assert result.status == "completed"
    assert result.content == "答案是 3"
    assert result.submission is None  # 没有调用终止工具

    # 检查 harness 添加的 tool_result message
    assert fake.calls[1]["messages"][2]["role"] == "tool"
    assert fake.calls[1]["messages"][2]["tool_call_id"] == "call_calculator_abc"

    # 检查 span 父子关系
    for s in spans_named(t.spans, name="step"):
        assert s.parent_id == t.spans[0].span_id
    assert (
        spans_named(t.spans, name="llm.chat")[0].parent_id
        == spans_named(t.spans, name="tool.calculator")[0].parent_id
        == spans_named(t.spans, name="step")[0].span_id
    )
    assert (
        spans_named(t.spans, name="llm.chat")[1].parent_id
        == spans_named(t.spans, name="step")[1].span_id
    )

    # 检查 span_step 的 index
    for i in range(2):
        assert spans_named(t.spans, name="step")[i].attributes["index"] == i + 1


# 错误：达到 step 上限
def test_max_step():
    fake = FakeCompletions(
        responses=[
            tool_call_response(
                name="calculator",
                arguments={"expression": "1+2"},
                call_id="call_calculator_abc",
            ),
        ]
        * 2
    )
    client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=fake))
    t = Tracer()
    result = run_agent(
        question="1+2等于几",
        client=client,
        model="gpt-6-astra",
        registry=infergate_doctor.tools.REGISTRY,
        tracer=t,
        context=ToolUseContext(),
        max_steps=2,
    )

    # 检查 agent result
    assert result.status == "max_steps"

    # 检查 span
    assert len(spans_named(t.spans, name="step")) == 2
    assert t.spans[0].status == "ERROR"


# 错误：被截断
def test_api_length():
    fake = FakeCompletions(
        responses=[
            text_response(
                content="被截断文本",
                finish_reason="length",
            )
        ]
    )
    client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=fake))
    t = Tracer()
    result = run_agent(
        question="1+2等于几",
        client=client,
        model="gpt-6-astra",
        registry=infergate_doctor.tools.REGISTRY,
        tracer=t,
        context=ToolUseContext(),
    )

    # 检查 agent result
    assert result.status == "abnormal_finish"
    assert result.messages[1]["content"] == "被截断文本"

    # 检查 span status
    assert len(t.spans) == 3
    for i in range(3):
        assert t.spans[i].status == "ERROR"


# 工具出错：调用不存在的工具 → 文本。工具失败不等于 Agent 失败
def test_tool_error_does_not_fail_agent():
    fake = FakeCompletions(
        responses=[
            tool_call_response(
                name="unknown_tool",
                arguments={"x": 1},
                call_id="call_unknown_abc",
            ),
            text_response(content="抱歉，没有这个工具"),
        ]
    )
    client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=fake))
    t = Tracer()
    result = run_agent(
        question="用一个不存在的工具",
        client=client,
        model="gpt-6-astra",
        registry=infergate_doctor.tools.REGISTRY,
        tracer=t,
        context=ToolUseContext(),
    )

    # Agent 本身正常完成
    assert result.status == "completed"
    assert result.content == "抱歉，没有这个工具"

    # 错误作为 tool 消息回送给了模型，而且 id 配对
    tool_msg = fake.calls[1]["messages"][2]
    assert tool_msg["role"] == "tool"
    assert tool_msg["tool_call_id"] == "call_unknown_abc"
    assert "unknown_tool" in tool_msg["content"]

    # 只有工具 span 是 ERROR，错误没有向上蔓延
    tool_spans = spans_named(t.spans, name="tool.unknown_tool")
    assert len(tool_spans) == 1
    assert tool_spans[0].status == "ERROR"
    assert tool_spans[0].attributes["is_error"] is True
    assert tool_spans[0].attributes["error"].startswith("UnknownTool")
    assert tool_spans[0].attributes["tool_call_id"] == "call_unknown_abc"

    assert spans_named(t.spans, name="agent.run")[0].status != "ERROR"
    for name in ("step", "llm.chat"):
        for s in spans_named(t.spans, name=name):
            assert s.status != "ERROR"


VERDICT = {
    "verdict": "degraded",
    "status": "ongoing",
    "fault_type": "backend_down",
    "components": ["backend-b"],
    "cause": "backend-b container_running=0",
}


def run_with(responses: list[ChatCompletion]):
    fake = FakeCompletions(responses=responses)
    client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=fake))
    t = Tracer()
    result = run_agent(
        question="InferGate 健康吗",
        client=client,
        model="gpt-6-astra",
        registry=infergate_doctor.tools.REGISTRY,
        tracer=t,
        context=ToolUseContext(),
    )
    return result, fake, t


# 终止工具：提交成功后立即结束，不再调用模型
def test_submit_verdict_ends_loop():
    result, fake, t = run_with(
        [tool_call_response("submit_verdict", VERDICT, "call_submit_1")]
    )

    assert result.status == "completed"
    assert len(fake.calls) == 1  # 交卷后没有第二次模型调用
    assert result.submission.verdict == "degraded"
    assert result.submission.components == ["backend-b"]
    # tool_call id 仍然有回应，messages 可以原样续写
    assert result.messages[-1]["role"] == "tool"
    assert result.messages[-1]["tool_call_id"] == "call_submit_1"
    assert t.spans[0].attributes["result_status"] == "completed"
    assert t.spans[0].attributes["submission"]["fault_type"] == "backend_down"


# 校验失败：错误回送给模型，循环继续，修正后的提交才算数
def test_invalid_submission_lets_model_retry():
    bad = VERDICT | {"verdict": "broken"}
    result, fake, _ = run_with(
        [
            tool_call_response("submit_verdict", bad, "call_submit_bad"),
            tool_call_response("submit_verdict", VERDICT, "call_submit_ok"),
        ]
    )

    assert len(fake.calls) == 2
    retry_msg = fake.calls[1]["messages"][2]
    assert retry_msg["tool_call_id"] == "call_submit_bad"
    assert retry_msg["content"].startswith("error: invalid arguments: verdict")
    assert result.submission.verdict == "degraded"


# 步数用完都没交卷：submission 为 None，状态是 max_steps
def test_no_submission_before_max_steps():
    query = tool_call_response("calculator", {"expression": "1+1"}, "call_calc")
    fake = FakeCompletions(responses=[query, query])
    client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=fake))
    result = run_agent(
        question="InferGate 健康吗",
        client=client,
        model="gpt-6-astra",
        registry=infergate_doctor.tools.REGISTRY,
        tracer=Tracer(),
        context=ToolUseContext(),
        max_steps=2,
    )

    assert result.status == "max_steps"
    assert result.submission is None


# system prompt 放在最前面；不传时只有 user 消息（旧行为不变）
def test_system_prompt_goes_first():
    fake = FakeCompletions(responses=[text_response("ok")])
    client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=fake))
    run_agent(
        question="q",
        client=client,
        model="gpt-6-astra",
        registry=infergate_doctor.tools.REGISTRY,
        tracer=Tracer(),
        context=ToolUseContext(),
        system_prompt="sys",
    )
    sent = fake.calls[0]["messages"]
    assert sent[0] == {"role": "system", "content": "sys"}
    assert sent[1] == {"role": "user", "content": "q"}


def run_requiring_submission(responses: list[ChatCompletion]):
    fake = FakeCompletions(responses=responses)
    client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=fake))
    t = Tracer()
    result = run_agent(
        question="InferGate 健康吗",
        client=client,
        model="gpt-6-astra",
        registry=infergate_doctor.tools.REGISTRY,
        tracer=t,
        context=ToolUseContext(),
        require_submission=True,
    )
    return result, fake, t


# 只写了报告没交卷：框架提醒一次，模型随后交卷
def test_reminder_gets_the_submission():
    result, fake, t = run_requiring_submission(
        [
            text_response("报告：backend-b 停了"),
            tool_call_response("submit_verdict", VERDICT, "call_submit_after"),
        ]
    )
    assert len(fake.calls) == 2
    reminder = fake.calls[1]["messages"][-1]
    assert reminder["role"] == "user"
    assert "submit_verdict" in reminder["content"]
    assert result.submission.verdict == "degraded"
    assert t.spans[0].attributes["submission_reminded"] is True


# 提醒之后仍不交卷：只提醒一次，然后结束，submission 为 None
def test_reminder_is_sent_only_once():
    result, fake, t = run_requiring_submission(
        [text_response("报告一"), text_response("报告二")]
    )
    assert len(fake.calls) == 2
    assert result.status == "completed"
    assert result.submission is None
    assert t.spans[0].attributes["submission_reminded"] is True


# 默认不要求交卷：文字回答直接结束（查询类问题的出口不变）
def test_text_answer_ends_without_reminder_by_default():
    _, fake, t = run_with([text_response("最近没有失败的请求")])
    assert len(fake.calls) == 1
    assert t.spans[0].attributes["submission_reminded"] is False


# trace 记录工具返回给模型的结果
def test_tool_result_is_recorded_in_trace():
    _, _, t = run_with(
        [
            tool_call_response("calculator", {"expression": "1+2"}, "call_calc"),
            text_response("3"),
        ]
    )
    span = spans_named(t.spans, name="tool.calculator")[0]
    assert "3" in span.attributes["result"]


def test_long_tool_result_is_truncated():
    from infergate_doctor.main import TRACE_RESULT_LIMIT, _truncate

    out = _truncate("x" * (TRACE_RESULT_LIMIT + 10))
    assert out.startswith("x" * TRACE_RESULT_LIMIT)
    assert out.endswith("(truncated, 10 more chars)")

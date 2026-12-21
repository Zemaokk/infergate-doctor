"""query_trace 的测试：schema 校验 + format_trace 纯函数。测试数据是真实的 Jaeger 响应。"""

import copy
import json
from pathlib import Path

import httpx2
import pytest
from openai.types.chat import ChatCompletionMessageFunctionToolCall
from pydantic import ValidationError

from infergate_doctor.tools.query_trace import QUERY_TRACE, TraceQueryInput, format_trace
from infergate_doctor.tools.run_tool_call import run_tool_call
from infergate_doctor.tools.tool_use_context import ToolUseContext

FIXTURE = Path(__file__).parent / "fixtures" / "jaeger_trace.json"
TRACE = json.loads(FIXTURE.read_text())["data"][
    0
]  # 1 个请求 span + 1 个 backend_attempt


def trace() -> dict:
    return copy.deepcopy(TRACE)


def span_named(data: dict, name: str) -> dict:
    return next(s for s in data["spans"] if s["operationName"] == name)


# ---------- 输入校验 ----------


def test_valid_trace_id():
    assert TraceQueryInput(trace_id=TRACE["traceID"]).trace_id == TRACE["traceID"]


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param(TRACE["traceID"][:-1], id="31-chars"),  # 模型抄漏一位
        pytest.param(TRACE["traceID"].upper(), id="uppercase"),
        pytest.param("not-a-trace-id-not-a-trace-id-xx", id="not-hex"),
    ],
)
def test_malformed_trace_id_is_rejected(bad):
    with pytest.raises(ValidationError):
        TraceQueryInput(trace_id=bad)


# ---------- 格式化 ----------


def test_header_summarizes_trace():
    header = format_trace(trace()).splitlines()[0]
    assert header.startswith(f"trace {TRACE['traceID']} (service infergate), 2 spans")
    assert "total 11.2 ms" in header  # 11238 µs


def test_root_first_even_though_child_is_listed_first():
    """真实响应里子 span 排在父 span 前面，输出必须按父子关系重新组织。"""
    assert TRACE["spans"][0]["operationName"] == "backend_attempt"  # 前提
    lines = format_trace(trace()).splitlines()
    assert lines[2].startswith("POST /v1/chat/completions  +0 ms  11.2 ms")
    assert lines[3].startswith("└─ backend_attempt  +2.5 ms  8.4 ms")


def test_tags_are_filtered_and_renamed():
    out = format_trace(trace())
    child_line = out.splitlines()[3]
    assert "backend_id=backend-a" in child_line
    assert "outcome=completed" in child_line
    assert "status=OK" in child_line  # 状态类 tag 必须保留
    for noise in (
        "otel.scope.name",
        "span.kind",
        "request_id",
        "duration_sec",
        "infergate.",
    ):
        assert noise not in out


def test_error_status_is_visible():
    data = trace()
    child = span_named(data, "backend_attempt")
    for tag in child["tags"]:
        if tag["key"] == "otel.status_code":
            tag["value"] = "ERROR"
    child["tags"].append(
        {"key": "otel.status_description", "type": "string", "value": "ReadTimeout"}
    )
    child_line = format_trace(data).splitlines()[3]
    assert "status=ERROR" in child_line
    assert "status_description=ReadTimeout" in child_line


def test_fallback_attempts_are_siblings_sorted_by_start():
    """fallback：第二次尝试和第一次是兄弟节点，都挂在请求 span 下，按开始时间排列。"""
    data = trace()
    first = span_named(data, "backend_attempt")
    second = copy.deepcopy(first)
    second["spanID"] = "1111111111111111"
    second["startTime"] = first["startTime"] + 1000
    second["tags"] = [
        {"key": "infergate.backend_id", "type": "string", "value": "backend-b"}
    ]
    data["spans"].insert(0, second)  # 故意放在最前面
    lines = format_trace(data).splitlines()
    assert lines[3].startswith("└─ backend_attempt  +2.5 ms")
    assert "backend_id=backend-a" in lines[3]
    assert lines[4].startswith("└─ backend_attempt  +3.5 ms")
    assert "backend_id=backend-b" in lines[4]


def test_orphan_span_is_shown_as_root():
    """父 span 不在这个 trace 里（例如还没导出完）时，不能把子 span 丢掉。"""
    data = trace()
    data["spans"] = [span_named(data, "backend_attempt")]
    lines = format_trace(data).splitlines()
    assert lines[2].startswith("backend_attempt  +0 ms")


def test_events_are_listed_under_span():
    data = trace()
    span_named(data, "backend_attempt")["logs"] = [
        {
            "timestamp": TRACE["spans"][0]["startTime"],
            "fields": [
                {"key": "event", "type": "string", "value": "exception"},
                {"key": "exception.type", "type": "string", "value": "ReadTimeout"},
            ],
        }
    ]
    out = format_trace(data)
    assert "· event event=exception exception.type=ReadTimeout" in out


def test_truncates_beyond_max_spans():
    out = format_trace(trace(), max_spans=1)
    lines = out.splitlines()
    assert "backend_attempt" not in out
    assert lines[-1] == "... and 1 more spans"


def test_returns_str():
    assert isinstance(format_trace(trace()), str)


# ---------- 工具层：通过 run_tool_call 调用，用假的 HTTP client ----------

JAEGER_URL = "http://jaeger.test:16686"
REG = {"query_trace": QUERY_TRACE}
TID = TRACE["traceID"]


class FakeResponse:
    def __init__(self, status_code: int, body):
        self.status_code, self._body = status_code, body

    def json(self):
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


class FakeHTTP:
    """只实现工具用到的 get；记录请求的 URL。"""

    def __init__(self, status_code: int = 200, body=None, exc: Exception | None = None):
        self.status_code, self.body, self.exc = status_code, body, exc
        self.urls: list[str] = []

    def get(self, url):
        self.urls.append(url)
        if self.exc is not None:
            raise self.exc
        return FakeResponse(self.status_code, self.body)


def call_tool(http, trace_id: str = TID, url: str | None = JAEGER_URL):
    tool_call = ChatCompletionMessageFunctionToolCall.model_validate(
        {
            "id": "call_trace",
            "type": "function",
            "function": {
                "name": "query_trace",
                "arguments": json.dumps({"trace_id": trace_id}),
            },
        }
    )
    context = ToolUseContext(http_client=http, jaeger_url=url)
    return run_tool_call(tool_call, registry=REG, context=context)


def test_tool_success_and_request_url():
    http = FakeHTTP(body={"data": [trace()], "errors": None})
    res = call_tool(http)
    assert res.is_error is False
    assert "└─ backend_attempt" in res.message["content"]
    assert http.urls == [f"{JAEGER_URL}/api/traces/{TID}"]


@pytest.mark.parametrize(
    "status, body",
    [
        pytest.param(
            404,
            {"data": None, "errors": [{"code": 404, "msg": "trace not found"}]},
            id="http-404",  # 真实的 Jaeger 2.21 响应
        ),
        pytest.param(200, {"data": [], "errors": None}, id="empty-data"),
    ],
)
def test_tool_not_found_is_not_error_but_lists_causes(status, body):
    res = call_tool(FakeHTTP(status_code=status, body=body))
    content = res.message["content"]
    assert res.is_error is False
    assert content.startswith(f"trace {TID} not found")
    assert "copied incorrectly" in content  # 抄错 id
    assert "retry shortly" in content  # 还没导出完
    assert "says nothing about whether the request itself succeeded" in content


def test_tool_malformed_id_is_rejected_before_any_request():
    http = FakeHTTP(body={"data": [trace()]})
    res = call_tool(http, trace_id=TID[:-1])
    assert res.is_error is True
    assert res.error.startswith("ValidationError")
    assert "trace_id" in res.message["content"]
    assert http.urls == []  # 参数不合法，根本没有发请求


def test_tool_connection_failure_says_backend_unavailable():
    res = call_tool(FakeHTTP(exc=httpx2.ConnectError("[Errno 61] Connection refused")))
    content = res.message["content"]
    assert res.is_error is True
    assert "tracing backend is unavailable" in content
    assert JAEGER_URL in content


def test_tool_other_transport_error_is_not_called_unavailable():
    exc = httpx2.UnsupportedProtocol(
        "Request URL is missing an 'http://' or 'https://' protocol."
    )
    content = call_tool(FakeHTTP(exc=exc)).message["content"]
    assert "unavailable" not in content
    assert "UnsupportedProtocol" in content


def test_tool_unexpected_status_does_not_parse_body():
    res = call_tool(FakeHTTP(status_code=500, body=ValueError("not json")))
    assert res.is_error is True
    assert "unexpected HTTP 500" in res.message["content"]


@pytest.mark.parametrize(
    "http, url",
    [
        pytest.param(None, JAEGER_URL, id="no-client"),
        pytest.param(FakeHTTP(), None, id="no-url"),
    ],
)
def test_tool_not_configured(http, url):
    res = call_tool(http, url=url)
    assert res.is_error is True
    assert "not configured" in res.message["content"]

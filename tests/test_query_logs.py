"""query_logs 的测试：输入校验、两种结果格式、工具层错误处理。数据来自真实的 Loki 3.7 响应。"""

import copy
import json
from pathlib import Path

import httpx2
import pytest
from openai.types.chat import ChatCompletionMessageFunctionToolCall
from pydantic import ValidationError

from infergate_doctor.tools.query_logs import (
    QUERY_LOGS,
    LogQueryInput,
    format_log_metrics,
    format_streams,
)
from infergate_doctor.tools.run_tool_call import run_tool_call
from infergate_doctor.tools.tool_use_context import ToolUseContext

FIXTURES = Path(__file__).parent / "fixtures"
STREAMS_BODY = json.loads((FIXTURES / "loki_streams.json").read_text())
MATRIX_BODY = json.loads((FIXTURES / "loki_matrix.json").read_text())
STREAMS = STREAMS_BODY["data"]["result"]  # 1 个流，3 行完成记录（1 次成功、2 次 429）
MATRIX = MATRIX_BODY["data"]["result"]  # outcome=completed / rejected 两条序列


# ---------- 输入校验 ----------


def test_since_defaults_to_15m():
    assert LogQueryInput(query='{service="gateway"}').since == "15m"


@pytest.mark.parametrize("since", ["5m", "90s", "6h"])
def test_since_accepted(since):
    assert LogQueryInput(query="{}", since=since).since == since


@pytest.mark.parametrize(
    "since",
    [
        pytest.param("7h", id="over-6h"),
        pytest.param("999h", id="way-over"),
        pytest.param("15 min", id="bad-format"),
        pytest.param("1d", id="days-unit"),
    ],
)
def test_since_rejected(since):
    with pytest.raises(ValidationError):
        LogQueryInput(query="{}", since=since)


# ---------- 日志行格式化 ----------


def test_streams_newest_first_and_compacted():
    out = format_streams(copy.deepcopy(STREAMS), "15m")
    lines = out.splitlines()
    assert lines[0].startswith("3 log lines from the last 15m, newest first")
    assert lines[2] == "stream: service=gateway"  # 只有一个流时，标签只写一次
    body = lines[3:]
    assert len(body) == 3
    # 从新到旧：时间戳单调递减（字符串比较对同一天的 MM-DD HH:MM:SS.mmm 有效）
    stamps = [b.split("  ", 1)[0] for b in body]
    assert stamps == sorted(stamps, reverse=True)
    # 压缩：去掉 null 字段和重复的 id，trace_id 保留
    for noise in ('"request_id"', '"span_id"', ":null", "compose_project"):
        assert noise not in out
    assert '"trace_id":"' in out
    assert '"reason":"rate_limit_exceeded"' in out


def test_streams_numbers_are_kept_exact():
    """数值是诊断证据，压缩 JSON 时只删字段，不改数字。"""
    out = format_streams(copy.deepcopy(STREAMS), "15m")
    assert '"duration_sec":0.005223749962169677' in out


def test_streams_multiple_streams_prefix_labels():
    data = copy.deepcopy(STREAMS)
    other = copy.deepcopy(data[0])
    other["stream"]["service"] = "backend-a"
    other["values"] = [
        [str(int(data[0]["values"][0][0]) + 1), 'INFO: "GET /health HTTP/1.1" 200 OK']
    ]
    out = format_streams(data + [other], "15m")
    assert "[service=backend-a] INFO" in out
    assert "[service=gateway] {" in out
    assert "stream:" not in out


def test_streams_limit_note():
    out = format_streams(copy.deepcopy(STREAMS), "15m", limit=2)
    lines = out.splitlines()
    assert len(lines) == 3 + 2 + 1  # 3 行头部 + 2 行日志 + 截断提示
    assert lines[-1].startswith("... limit of 2 lines reached")


def test_long_line_truncated():
    data = copy.deepcopy(STREAMS)
    data[0]["values"] = [[data[0]["values"][0][0], "x" * 2000]]
    out = format_streams(data, "15m")
    assert "...(truncated)" in out
    assert "x" * 600 not in out


# ---------- 统计类结果 ----------


def test_log_metrics_shows_series_by_label():
    out = format_log_metrics(copy.deepcopy(MATRIX), "15m")
    lines = out.splitlines()
    assert lines[0].startswith("2 series from the last 15m")
    assert lines[1].startswith("outcome=completed ")
    assert lines[2].startswith("outcome=rejected ")
    assert lines[1].endswith("=4")  # 最后一个点


def test_log_metrics_keeps_only_last_points():
    data = copy.deepcopy(MATRIX)
    out = format_log_metrics(data, "15m", max_points=2)
    assert out.splitlines()[1].count("=") == 1 + 2  # 1 个标签 + 2 个点


# ---------- 工具层：用假的 HTTP client ----------

LOKI_URL = "http://loki.test:3100"
REG = {"query_logs": QUERY_LOGS}


class FakeResponse:
    def __init__(self, status_code: int, body=None, text: str = ""):
        self.status_code, self._body, self.text = status_code, body, text

    def json(self):
        if self._body is None:
            raise ValueError("not json")
        return self._body


class FakeHTTP:
    def __init__(
        self, response: FakeResponse | None = None, exc: Exception | None = None
    ):
        self.response, self.exc = response, exc
        self.calls: list[dict] = []

    def get(self, url, params=None):
        self.calls.append({"url": url, "params": params})
        if self.exc is not None:
            raise self.exc
        return self.response


def call_tool(
    http, query='{service="gateway"}', since="15m", url: str | None = LOKI_URL
):
    args = {"query": query, "since": since}
    tool_call = ChatCompletionMessageFunctionToolCall.model_validate(
        {
            "id": "call_logs",
            "type": "function",
            "function": {"name": "query_logs", "arguments": json.dumps(args)},
        }
    )
    context = ToolUseContext(http_client=http, loki_url=url)
    return run_tool_call(tool_call, registry=REG, context=context)


def test_tool_streams_success_and_request_params():
    http = FakeHTTP(FakeResponse(200, copy.deepcopy(STREAMS_BODY)))
    res = call_tool(http, query='{service="gateway"} |= "request_finished"', since="5m")
    assert res.is_error is False
    assert "3 log lines" in res.message["content"]
    call = http.calls[0]
    assert call["url"] == f"{LOKI_URL}/loki/api/v1/query_range"
    assert call["params"]["query"] == '{service="gateway"} |= "request_finished"'
    assert call["params"]["since"] == "5m"
    assert call["params"]["limit"] == 50  # 由 harness 固定，不由模型决定
    assert call["params"]["direction"] == "backward"


def test_tool_matrix_success():
    res = call_tool(FakeHTTP(FakeResponse(200, copy.deepcopy(MATRIX_BODY))))
    assert res.is_error is False
    assert "outcome=rejected" in res.message["content"]


def test_tool_empty_result_suggests_cross_check():
    body = {"status": "success", "data": {"resultType": "streams", "result": []}}
    res = call_tool(FakeHTTP(FakeResponse(200, body)))
    content = res.message["content"]
    assert res.is_error is False
    assert content.startswith("0 results in the last 15m")
    assert "log pipeline" in content
    assert "query_prometheus" in content


def test_tool_logql_syntax_error_reads_plain_text_body():
    """Loki 的 400 返回体是纯文本（真实响应），不能当 JSON 解析。"""
    text = "parse error at line 1, col 19: syntax error: unexpected $end, expecting } or ,\n"
    res = call_tool(FakeHTTP(FakeResponse(400, None, text)), query='{service="gateway"')
    assert res.is_error is True
    assert "LogQL error: parse error at line 1, col 19" in res.message["content"]


def test_tool_since_over_limit_rejected_before_request():
    http = FakeHTTP(FakeResponse(200, copy.deepcopy(STREAMS_BODY)))
    res = call_tool(http, since="24h")
    assert res.is_error is True
    assert "6h" in res.message["content"]
    assert http.calls == []


def test_tool_connection_failure_says_backend_unavailable():
    res = call_tool(FakeHTTP(exc=httpx2.ConnectError("[Errno 61] Connection refused")))
    assert res.is_error is True
    assert "log backend is unavailable" in res.message["content"]


def test_tool_unexpected_status():
    res = call_tool(FakeHTTP(FakeResponse(503, None, "<html>bad gateway</html>")))
    assert res.is_error is True
    assert "unexpected HTTP 503" in res.message["content"]


@pytest.mark.parametrize(
    "http, url",
    [
        pytest.param(None, LOKI_URL, id="no-client"),
        pytest.param(FakeHTTP(), None, id="no-url"),
    ],
)
def test_tool_not_configured(http, url):
    res = call_tool(http, url=url)
    assert res.is_error is True
    assert "not configured" in res.message["content"]

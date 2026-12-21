"""query_prometheus 的测试：格式化纯函数 + 用假 HTTP client 跑通整个工具，都不需要 Prometheus 在运行。

测试数据取自真实的 /api/v1/query 响应（infergate_backend_healthy）。
"""

import copy
import re

import httpx2
import pytest
from openai.types.chat import ChatCompletionMessageFunctionToolCall

from infergate_doctor.tools.query_prometheus import (
    QUERY_PROMETHEUS,
    format_matrix,
    format_scalar,
    format_vector,
)
from infergate_doctor.tools.run_tool_call import run_tool_call
from infergate_doctor.tools.tool_use_context import ToolUseContext

TS = 1793845755.171


def series(backend: str, value: str, name: str = "infergate_backend_healthy") -> dict:
    """构造一条和真实响应同形状的序列。"""
    return {
        "metric": {
            "__name__": name,
            "backend": backend,
            "instance": "host.docker.internal:8000",
            "job": "infergate",
        },
        "value": [TS, value],
    }


REAL_RESULT = [series("backend-a", "1"), series("backend-b", "1")]


def test_returns_str_with_local_time_header():
    out = format_vector(copy.deepcopy(REAL_RESULT))
    lines = out.splitlines()
    assert isinstance(out, str)
    # 时区随运行机器变化，只检查格式：以本地时间开头，带 ±HHMM 偏移
    assert lines[0].startswith("evaluated at: ")
    assert re.search(r"[+-]\d{4}$", lines[0])
    assert lines[1] == "2 series:"


def test_drops_labels_identical_across_series():
    out = format_vector(copy.deepcopy(REAL_RESULT))
    lines = out.splitlines()
    assert lines[2] == "backend=backend-a 1"
    assert lines[3] == "backend=backend-b 1"
    for label in ("__name__", "job", "instance"):
        assert label not in out


def test_single_series_keeps_all_labels():
    """只有一条序列时不能把标签全删掉，否则模型不知道这个值属于谁。"""
    out = format_vector([series("backend-b", "0")])
    lines = out.splitlines()
    assert lines[1] == "1 series:"
    assert "backend=backend-b" in lines[2]
    assert "__name__=infergate_backend_healthy" in lines[2]
    assert lines[2].endswith(" 0")


def test_series_without_labels_shows_braces():
    """sum(...) 这类聚合结果没有任何标签。"""
    out = format_vector([{"metric": {}, "value": [TS, "0.5"]}])
    assert out.splitlines()[2] == "{} 0.5"


def test_nan_does_not_raise():
    out = format_vector([series("backend-a", "NaN"), series("backend-b", "1")])
    assert out.splitlines()[2] == "backend=backend-a NaN"


def test_small_value_is_not_rounded_to_zero():
    """0.00002 次/秒不能显示成 0：模型会误以为没有流量。"""
    out = format_vector([series("backend-a", "0.00002"), series("backend-b", "1")])
    assert out.splitlines()[2] == "backend=backend-a 0.00002"


def test_large_values_are_not_truncated():
    """按有效数字取整会把 150825 变成 1.508e+05、时间戳变成 1.763e+09，所以原样输出。"""
    out = format_vector(
        [series("backend-a", "150825"), series("backend-b", "1763000000.123")]
    )
    assert out.splitlines()[2] == "backend=backend-a 150825"
    assert out.splitlines()[3] == "backend=backend-b 1763000000.123"


def test_truncates_beyond_max_series():
    result = [series(b, "1") for b in ("backend-a", "backend-b", "backend-c")]
    out = format_vector(result, max_series=2)
    lines = out.splitlines()
    assert lines[1] == "3 series:"  # 总数仍是真实数量
    assert len(lines) == 5  # 头两行 + 2 条序列 + 截断提示
    assert lines[-1] == "... and 1 more series"
    assert "backend-c" not in out


@pytest.mark.xfail(
    strict=True,
    reason="已知限制：只有部分序列带某个标签时，该标签会被当成'相同'而删掉",
)
def test_label_present_on_some_series_is_kept():
    """例如 `a or b` 拼接出的结果，一条有 backend 标签，一条没有。修好后去掉 xfail。"""
    result = [
        {"metric": {"backend": "backend-a"}, "value": [TS, "1"]},
        {"metric": {}, "value": [TS, "2"]},
    ]
    lines = format_vector(result).splitlines()
    assert lines[2] != lines[3].replace("2", "1")  # 两行必须能区分开
    assert "backend=backend-a" in lines[2]


def test_scalar():
    out = format_scalar([TS, "2"])
    assert out.splitlines()[1] == "scalar_value = 2"


def test_matrix_keeps_only_last_points_and_warns_about_raw_samples():
    """模型忘了套 rate() 时：只给最后几个原始样本，并提醒 counter 要用 rate()。"""
    result = [
        {
            "metric": {"backend": b},
            "values": [[TS + 5 * k, str(100 + k)] for k in range(12)],
        }
        for b in ("backend-a", "backend-b")
    ]
    out = format_matrix(result, max_points=5)
    lines = out.splitlines()
    assert "rate()" in lines[0]
    assert "last 5 of up to 12" in lines[2]
    row = lines[3]
    assert row.startswith("backend=backend-a ")
    assert row.count("=") == 1 + 5  # 1 个标签 + 5 个样本
    assert row.endswith("=111")  # 最后一个样本
    assert "=106" not in row  # 更早的样本被截掉


# ---------- 工具层：通过 run_tool_call 调用，用假的 HTTP client ----------

PROM_URL = "http://prom.test:9090"
REG = {"query_prometheus": QUERY_PROMETHEUS}


class FakeResponse:
    def __init__(self, status_code: int, body):
        self.status_code = status_code
        self._body = body

    def json(self):
        if isinstance(self._body, Exception):
            raise self._body  # 模拟返回体不是 JSON（例如代理返回的 HTML 错误页）
        return self._body


class FakeHTTP:
    """只实现工具用到的 post；记录每次调用，便于断言请求参数。"""

    def __init__(self, status_code: int = 200, body=None, exc: Exception | None = None):
        self.status_code, self.body, self.exc = status_code, body, exc
        self.calls: list[dict] = []

    def post(self, url, data):
        self.calls.append({"url": url, "data": data})
        if self.exc is not None:
            raise self.exc
        return FakeResponse(self.status_code, self.body)


def call_tool(
    http, query: str = "infergate_backend_healthy", url: str | None = PROM_URL
):
    tool_call = ChatCompletionMessageFunctionToolCall.model_validate(
        {
            "id": "call_prom",
            "type": "function",
            "function": {
                "name": "query_prometheus",
                "arguments": f'{{"query": "{query}"}}',
            },
        }
    )
    context = ToolUseContext(http_client=http, prometheus_url=url)
    return run_tool_call(tool_call, registry=REG, context=context)


def ok_body(result_type: str, result) -> dict:
    return {"status": "success", "data": {"resultType": result_type, "result": result}}


def test_tool_vector_success_and_request_shape():
    http = FakeHTTP(body=ok_body("vector", copy.deepcopy(REAL_RESULT)))
    res = call_tool(http)
    assert res.is_error is False
    assert isinstance(res.message["content"], str)
    assert "backend=backend-a 1" in res.message["content"]
    # 请求发到了正确的接口，查询原样传给 Prometheus
    assert http.calls == [
        {
            "url": f"{PROM_URL}/api/v1/query",
            "data": {"query": "infergate_backend_healthy"},
        }
    ]


def test_tool_empty_result_is_not_error_but_warns():
    res = call_tool(FakeHTTP(body=ok_body("vector", [])))
    content = res.message["content"]
    assert res.is_error is False
    assert content.startswith("0 series matched")
    # 关键提醒：空结果既不说明健康也不说明不健康，要换一条查询确认
    assert "no evidence either way" in content


def test_tool_promql_syntax_error_returns_prometheus_reason():
    body = {
        "status": "error",
        "errorType": "bad_data",
        "error": 'invalid parameter "query": 1:34: parse error: unclosed left parenthesis',
    }
    res = call_tool(FakeHTTP(status_code=400, body=body))
    assert res.is_error is True
    assert "unclosed left parenthesis" in res.message["content"]
    assert res.error.startswith("PrometheusError")


def test_tool_connection_failure_says_monitoring_outage():
    res = call_tool(FakeHTTP(exc=httpx2.ConnectError("[Errno 61] Connection refused")))
    content = res.message["content"]
    assert res.is_error is True
    assert "monitoring outage" in content
    assert PROM_URL in content  # 指明是哪个依赖不可用
    assert "Connection refused" in content  # 保留底层原因


def test_tool_unexpected_http_status_does_not_parse_body():
    """代理返回 502 HTML 页时，不应抛出难懂的 JSON 解析错误。"""
    http = FakeHTTP(status_code=502, body=ValueError("not json"))
    res = call_tool(http)
    assert res.is_error is True
    assert "unexpected HTTP 502" in res.message["content"]


def test_tool_unsupported_result_type():
    res = call_tool(FakeHTTP(body=ok_body("string", [TS, "hello"])))
    assert res.is_error is True
    assert "unsupported resultType: string" in res.message["content"]


def test_tool_matrix_is_formatted_with_rate_hint():
    result = [{"metric": {}, "values": [[TS + 5 * k, str(k)] for k in range(3)]}]
    res = call_tool(FakeHTTP(body=ok_body("matrix", result)))
    assert res.is_error is False
    assert "rate()" in res.message["content"]


@pytest.mark.parametrize(
    "http, url",
    [
        pytest.param(None, PROM_URL, id="no-client"),
        pytest.param(FakeHTTP(), None, id="no-url"),
    ],
)
def test_tool_not_configured(http, url):
    res = call_tool(http, url=url)
    assert res.is_error is True
    assert "not configured" in res.message["content"]


def test_tool_timeout_says_monitoring_outage():
    res = call_tool(FakeHTTP(exc=httpx2.ReadTimeout("timed out")))
    assert res.is_error is True
    assert "monitoring outage" in res.message["content"]


def test_tool_other_transport_error_is_not_called_outage():
    """URL 缺少 http:// 这类错误是配置问题，不能被说成监控宕机。"""
    exc = httpx2.UnsupportedProtocol(
        "Request URL is missing an 'http://' or 'https://' protocol."
    )
    res = call_tool(FakeHTTP(exc=exc))
    content = res.message["content"]
    assert res.is_error is True
    assert "monitoring outage" not in content
    assert "UnsupportedProtocol" in content
    assert "missing an 'http://'" in content

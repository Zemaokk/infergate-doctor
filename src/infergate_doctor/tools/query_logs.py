import datetime
import json

import httpx2
from pydantic import BaseModel, ConfigDict, Field, field_validator

from infergate_doctor.tools.base import Tool
from infergate_doctor.tools.query_prometheus import _label_prefixes
from infergate_doctor.tools.tool_use_context import ToolUseContext

MAX_LINES = 50  # 返回多少行由 harness 决定，不交给模型
MAX_SINCE_SECONDS = 6 * 3600
MAX_LINE_CHARS = 500
MAX_POINTS = 6

# 所有流都一样、对诊断没有信息量的标签
HIDDEN_STREAM_LABELS = {"compose_project", "service_name", "detected_level", "stream"}
# JSON 完成记录里压缩掉的字段：和 trace_id 重复的 id
HIDDEN_JSON_KEYS = {"request_id", "span_id"}


class LogError(Exception): ...


class LogQueryInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        description="一条 LogQL 查询：日志类（返回日志行）或统计类（返回数字序列）",
        examples=[
            '{service="gateway"} |= "request_finished" | json | outcome!="completed"'
        ],
    )
    since: str = Field(
        default="15m",
        pattern=r"^\d+[smh]$",
        description="查询最近多长时间，例如 5m、1h，最多 6h",
        examples=["15m"],
    )

    @field_validator("since")
    @classmethod
    def _within_limit(cls, v: str) -> str:
        seconds = int(v[:-1]) * {"s": 1, "m": 60, "h": 3600}[v[-1]]
        if seconds > MAX_SINCE_SECONDS:
            raise ValueError("since must be at most 6h; narrow the time range")
        return v


def _local(ts_seconds: float) -> datetime.datetime:
    return datetime.datetime.fromtimestamp(ts_seconds).astimezone()


def _strip_keys(obj):
    """递归去掉 null 字段和与 trace_id 重复的 id，让 JSON 日志更短。数值保持原样：它们是诊断证据。"""
    if isinstance(obj, dict):
        return {
            k: _strip_keys(v)
            for k, v in obj.items()
            if v is not None and k not in HIDDEN_JSON_KEYS
        }
    if isinstance(obj, list):
        return [_strip_keys(x) for x in obj]
    return obj


def _compact_line(line: str) -> str:
    try:
        parsed = json.loads(line)
    except ValueError:
        text = line.rstrip()
    else:
        text = json.dumps(
            _strip_keys(parsed), ensure_ascii=False, separators=(",", ":")
        )
    return (
        text
        if len(text) <= MAX_LINE_CHARS
        else text[:MAX_LINE_CHARS] + "...(truncated)"
    )


def _stream_label_text(stream: dict) -> str:
    kept = {k: v for k, v in stream.items() if k not in HIDDEN_STREAM_LABELS}
    return " ".join(f"{k}={v}" for k, v in sorted(kept.items())) or "{}"


def format_streams(result: list[dict], since: str, limit: int = MAX_LINES) -> str:
    """日志类查询的结果：把所有流的日志行合并，按时间从新到旧排列。"""
    rows = [
        (int(ts), _stream_label_text(s["stream"]), line)
        for s in result
        for ts, line in s["values"]
    ]
    rows.sort(key=lambda r: r[0], reverse=True)
    single_stream = len({r[1] for r in rows}) == 1
    tz = _local(rows[0][0] / 1e9).strftime("%z")

    lines = [
        f"{len(rows)} log lines from the last {since}, newest first; times are local ({tz}).",
        "JSON lines are compacted: null fields and request/span ids removed.",
    ]
    if single_stream:
        lines.append(f"stream: {rows[0][1]}")
    for ts, labels, line in rows[:limit]:
        t = _local(ts / 1e9)
        stamp = t.strftime("%m-%d %H:%M:%S.") + f"{t.microsecond // 1000:03d}"
        prefix = "" if single_stream else f"[{labels}] "
        lines.append(f"{stamp}  {prefix}{_compact_line(line)}")
    if len(rows) >= limit:
        lines.append(
            f"... limit of {limit} lines reached; older lines may exist. "
            "Narrow the query (e.g. add |= or | json filters) or shorten since."
        )
    return "\n".join(lines) + "\n"


def format_log_metrics(
    result: list[dict], since: str, max_points: int = MAX_POINTS
) -> str:
    """统计类查询（count_over_time、rate 等）的结果：每条序列给最后几个点。"""
    longest = max(len(s["values"]) for s in result)
    lines = [
        (
            f"{len(result)} series from the last {since}, showing at most the last "
            f"{max_points} of up to {longest} points each (local time=value):"
        )
    ]
    for prefix, series in zip(_label_prefixes(result), result):
        points = "  ".join(
            f"{_local(float(ts)).strftime('%H:%M:%S')}={v}"
            for ts, v in series["values"][-max_points:]
        )
        lines.append(f"{prefix}{points}")
    return "\n".join(lines) + "\n"


def _empty(since: str) -> str:
    return (
        f"0 results in the last {since}. Possible causes: wrong label/field name or value, "
        "no traffic in this period, or the log pipeline (Alloy -> Loki) is not delivering. "
        "An empty result is no evidence either way; cross-check traffic with "
        "query_prometheus, e.g. sum(rate(infergate_requests_total[5m]))."
    )


def query_logs(params: LogQueryInput, context: ToolUseContext) -> str:
    if context.http_client is None or context.loki_url is None:
        raise LogError("loki is not configured for this agent")

    try:
        r = context.http_client.get(
            f"{context.loki_url}/loki/api/v1/query_range",
            params={
                "query": params.query,
                "since": params.since,
                "limit": MAX_LINES,
                "direction": "backward",
            },
        )
    except (httpx2.ConnectError, httpx2.TimeoutException) as e:
        raise LogError(
            f"cannot reach Loki at {context.loki_url}: {e}. "
            "The log backend is unavailable; rewriting the query will not help."
        ) from e
    except httpx2.TransportError as e:
        raise LogError(
            f"request to Loki at {context.loki_url} failed: {type(e).__name__}: {e}"
        ) from e

    # Loki 的语法错误返回纯文本，不是 JSON
    if r.status_code == 400:
        raise LogError(f"LogQL error: {r.text.strip()}")
    if r.status_code != 200:
        raise LogError(f"unexpected HTTP {r.status_code} from Loki")

    body = r.json()
    if body.get("status") != "success":
        raise LogError(f"Loki returned status {body.get('status')!r}")
    data = body["data"]
    result = data.get("result") or []
    if not result or not any(s.get("values") for s in result):
        return _empty(params.since)

    if data["resultType"] == "streams":
        return format_streams(result, params.since)
    if data["resultType"] == "matrix":
        return format_log_metrics(result, params.since)
    raise LogError(f"unsupported resultType: {data['resultType']}")


DESCRIPTION = """用 LogQL 查询 InferGate 应用容器的日志（来自 Loki），用于找出具体是哪些请求失败了、拿到它们的 trace_id、统计各类结果的次数。只读。
时间范围用 since 参数指定（默认 15m，最多 6h），不要写进查询里。日志类查询最多返回最近 50 行。

日志流标签
- service：gateway、backend-a、backend-b

日志内容
- gateway 的 JSON 完成记录：每个业务请求结束时一行，含 "event":"request_finished"。字段：route、trace_id、status_code、outcome、reason、duration_sec、attempt_count、backend_attempts（每次尝试的 backend_id、outcome、duration_sec）
  outcome 取值与指标相同：completed、rejected、transport_error、backend_http_error、stream_error、cancelled
- gateway 的访问日志：如 "GET /metrics HTTP/1.1" 200 OK。来源 127.0.0.1 的 /metrics 是 Docker 健康检查，不是业务请求
- backend 的访问日志：如 "GET /health"，是 gateway 的健康探测

写法建议
- 先用 |= "request_finished" 粗筛，再 | json 按字段过滤，例如：
  {service="gateway"} |= "request_finished" | json | outcome!="completed"
- 统计用 count_over_time 或 rate，例如：
  sum by (outcome) (count_over_time({service="gateway"} |= "request_finished" | json [5m]))
- 拿到 trace_id 后可以用 query_trace 查看那次请求的详细耗时

返回格式：日志行从新到旧，带本地时间；JSON 行会压缩（去掉 null 字段和 request_id、span_id），数值保持原样。统计类查询每条序列给最后几个点。
结果为空不说明系统正常，也可能是日志采集链路中断；要用 query_prometheus 交叉确认这段时间是否有流量。"""

QUERY_LOGS = Tool(
    name="query_logs",
    description=DESCRIPTION,
    input_schema=LogQueryInput,
    fn=query_logs,
)

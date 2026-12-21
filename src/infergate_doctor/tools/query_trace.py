import datetime
import json

import httpx2
from pydantic import BaseModel, ConfigDict, Field

from infergate_doctor.tools.base import Tool
from infergate_doctor.tools.tool_use_context import ToolUseContext


class TraceError(Exception): ...


class TraceQueryInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trace_id: str = Field(
        pattern=r"^[0-9a-f]{32}$",
        description="32 位小写十六进制的 trace_id，从 InferGate 完成日志里原样复制",
        examples=["7ca28677cac6d66e65087e1fcedf93c4"],
    )


# 黑名单：只去掉噪音。状态类 tag（otel.status_code / otel.status_description / error）不能放进来
HIDDEN_TAGS = {
    "otel.scope.name",  # 永远是 infergate
    "span.kind",  # 名字已能区分；backend 接入 tracing 后再放出来
    "infergate.request_id",  # 和 trace_id 重复，日志靠 trace_id 对照即可
    "infergate.duration_sec",  # 和 span 自身耗时重复，两个数字会让模型困惑
}

# 展示时去掉的前缀，让标签名和指标标签一致（outcome、backend_id）
RENAMES = {
    "otel.status_code": "status",
    "otel.status_description": "status_description",
}
STRIP_PREFIX = "infergate."


def _fmt_ms(us: float) -> str:
    """微秒 → 毫秒文本：大数取整，小数保留足够位数。"""
    ms = us / 1000
    if ms == 0:
        return "0"
    if ms >= 100:
        return f"{ms:.0f}"
    if ms >= 1:
        return f"{ms:.1f}"
    return f"{ms:.3f}"


def _fmt_value(v) -> str:
    return v if isinstance(v, str) else json.dumps(v)


def _tag_text(tags: list[dict]) -> str:
    parts = []
    for tag in tags:
        key = tag["key"]
        if key in HIDDEN_TAGS:
            continue
        key = RENAMES.get(key, key.removeprefix(STRIP_PREFIX))
        parts.append(f"{key}={_fmt_value(tag['value'])}")
    return f"[{' '.join(parts)}]" if parts else ""


def _event_lines(span: dict, indent: str) -> list[str]:
    """span 上的事件（OTel events，例如记录下来的异常）每个一行。"""
    lines = []
    for log in span.get("logs") or []:
        fields = " ".join(
            f"{f['key']}={_fmt_value(f['value'])}" for f in log.get("fields", [])
        )
        lines.append(f"{indent}   · event {fields[:300]}")
    return lines


def format_trace(data: dict, max_spans: int = 50) -> str:
    """把 Jaeger /api/traces/<id> 返回的 data[0] 整理成带缩进的树。

    偏移量统一相对整个 trace 的开始时间，和 Jaeger 瀑布图的横轴一致；单位换算成 ms。
    """
    # 建立索引: spanID -> span
    spans = {s["spanID"]: s for s in data["spans"]}

    # 父子关系：取 CHILD_OF 引用；父 span 不在这个 trace 里的也当作根（孤儿 span）
    # parentID -> list[子 span]（存的是 span 字典本身，不是 id）
    children: dict[str, list[dict]] = {sid: [] for sid in spans}
    roots = []
    for s in spans.values():
        parent = next(
            (
                r["spanID"]
                for r in s.get("references", [])
                if r["refType"] == "CHILD_OF"
            ),
            None,
        )
        if parent in spans:
            children[parent].append(s)
        else:
            roots.append(
                s
            )  # 没有 CHILD_OF（真正的根），或父 span 不在本 trace 里（孤儿）

    t0 = min(s["startTime"] for s in spans.values())  # traceStartTime
    t1 = max(s["startTime"] + s["duration"] for s in spans.values())  # traceEndTime
    services = sorted(
        {p["serviceName"] for p in data.get("processes", {}).values()}
    )  # sorted service name
    started = datetime.datetime.fromtimestamp(t0 / 1e6).astimezone()

    lines = [
        (
            f"trace {data['traceID']} (service {', '.join(services)}), {len(spans)} spans, "
            f"total {_fmt_ms(t1 - t0)} ms, started {started.strftime('%Y-%m-%d %H:%M:%S %z')}"
        ),  # example trace 7ca28677cac6d66e65087e1fcedf93c4 (service infergate), 2 spans, total 11.2 ms, started 2026-11-06 14:53:47 +0800
        "each line: name  +start offset from trace start  duration  [tags]",
    ]
    for w in data.get("warnings") or []:
        lines.append(f"warning: {w}")

    shown = 0

    def walk(span: dict, depth: int) -> None:
        nonlocal shown
        # 这里限制一下不要打印无限多
        if shown >= max_spans:
            return
        shown += 1

        # root 深度设置为 0
        indent = "   " * (depth - 1) + "└─ " if depth > 0 else ""
        text = (
            f"{indent}{span['operationName']}  +{_fmt_ms(span['startTime'] - t0)} ms  "
            f"{_fmt_ms(span['duration'])} ms  {_tag_text(span['tags'])}"
        ).rstrip()
        lines.append(text)
        for w in span.get("warnings") or []:
            lines.append(f"{'   ' * depth}   · warning {w}")
        lines.extend(_event_lines(span, "   " * depth))
        for child in sorted(children[span["spanID"]], key=lambda s: s["startTime"]):
            walk(child, depth + 1)

    for root in sorted(roots, key=lambda s: s["startTime"]):
        walk(root, 0)

    if shown < len(spans):
        lines.append(f"... and {len(spans) - shown} more spans")
    return "\n".join(lines) + "\n"


def _not_found(trace_id: str) -> str:
    # 不算工具错误：查询本身没问题，只是这条 trace 不存在。原因比"空结果"更具体，逐条列出
    return (
        f"trace {trace_id} not found in Jaeger. Possible causes: "
        "(1) the trace_id was copied incorrectly - copy it exactly from the gateway completion log; "
        "(2) the request finished only moments ago and its spans are still being exported "
        "(InferGate exports in batches about every second) - retry shortly; "
        "(3) Jaeger was restarted - it keeps traces in memory only, so older traces are gone; "
        "(4) the gateway's trace export is not configured. "
        'To tell (3) and (4) apart, use query_prometheus: otelcol_process_uptime{job="jaeger"} '
        "(seconds since Jaeger started) and "
        'increase(otelcol_receiver_accepted_spans{job="jaeger",transport="http"}[5m]) '
        "(spans received from the gateway). "
        "If Jaeger's uptime is shorter than the time elapsed since the request "
        "(from its log timestamp), the request predates the restart and (3) is confirmed. "
        "Not finding a trace says nothing about whether the request itself succeeded."
    )


def query_trace(params: TraceQueryInput, context: ToolUseContext) -> str:
    if context.http_client is None or context.jaeger_url is None:
        raise TraceError("jaeger is not configured for this agent")

    # Jaeger 的 UI API（/api/traces）随版本变化，InferGate 的 verify_m3.py 用的也是它
    url = f"{context.jaeger_url}/api/traces/{params.trace_id}"
    try:
        r = context.http_client.get(url)
    except (httpx2.ConnectError, httpx2.TimeoutException) as e:
        raise TraceError(
            f"cannot reach Jaeger at {context.jaeger_url}: {e}. "
            "The tracing backend is unavailable; trying another trace_id will not help."
        ) from e
    except httpx2.TransportError as e:
        raise TraceError(
            f"request to Jaeger at {context.jaeger_url} failed: {type(e).__name__}: {e}"
        ) from e

    if r.status_code == 404:
        return _not_found(params.trace_id)
    if r.status_code != 200:
        raise TraceError(f"unexpected HTTP {r.status_code} from Jaeger")

    traces = r.json().get("data") or []
    if not traces:
        return _not_found(params.trace_id)
    return format_trace(traces[0])


DESCRIPTION = """按 trace_id 查询 InferGate 一次请求的完整 trace（来自 Jaeger），用于查看这次请求的耗时花在哪里、尝试了哪些 backend、哪一步出错。只读。
trace_id 是 32 位小写十六进制，出现在 gateway 的 JSON 完成日志里；必须原样复制，写错一位就查不到。

trace 结构
- 根 span：POST /v1/chat/completions 或 POST /v1/responses，表示网关处理这次请求的全过程
- 子 span：backend_attempt，每次向 backend 发起的尝试一个。fallback 时会有多个，它们是兄弟节点，按开始时间排列
- mock backend 没有接入 tracing，所以看不到 backend 内部的 span

输出格式：第一行是汇总（span 数、总耗时、开始时间），之后每行一个 span，子 span 缩进：
  名字  +相对 trace 开始的偏移 ms  耗时 ms  [标签]
用偏移和耗时可以算出间隙，例如 backend_attempt 开始前的时间是网关自身的准入与路由开销。

常见标签
- outcome：completed、rejected、transport_error、backend_http_error、stream_error、cancelled（与指标中的取值相同）
- backend_id、attempt_index：这次尝试发给了哪个 backend、是第几次
- status：OK / ERROR；status_description 是出错原因
- http.status_code：返回给客户端的状态码；流式请求可能是 200 但 outcome 不是 completed

找不到 trace 不算出错，结果会列出可能的原因；它不说明请求本身成功与否。"""

QUERY_TRACE = Tool(
    name="query_trace",
    description=DESCRIPTION,
    input_schema=TraceQueryInput,
    fn=query_trace,
)

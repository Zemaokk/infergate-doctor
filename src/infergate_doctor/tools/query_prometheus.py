import datetime
from collections import defaultdict
from typing import Any, Literal

import httpx2
from pydantic import BaseModel, ConfigDict, Field

from infergate_doctor.tools.base import Tool
from infergate_doctor.tools.tool_use_context import ToolUseContext

# 未加入 REGISTRY。

# TODO(logs tool): 日志输出长且无结构，考虑用小模型按问题筛选（类似 WebFetch）。
# 指标结果已结构化，保持确定性格式化：数字是诊断证据，不能经过模型改写。


class PrometheusError(Exception): ...


class QueryData(BaseModel):
    resultType: Literal["matrix", "vector", "scalar", "string"]
    result: list[Any] = []


class InstantQueryResponse(BaseModel):
    status: Literal["success", "error"]
    data: QueryData | None = None
    error: str | None = None

    @property
    def is_success(self) -> bool:
        return self.status == "success"

    @property
    def is_empty(self) -> bool:
        return not self.data or len(self.data.result) == 0


class PrometheusQueryInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        description="一条 PromQL instant query",
        examples=["sum by (backend) (rate(infergate_backend_attempts_total[1m]))"],
    )


TIME_FMT = "%Y-%m-%d %H:%M:%S %z"


def _local_time(ts: float) -> datetime.datetime:
    return datetime.datetime.fromtimestamp(ts).astimezone()


def _label_prefixes(result: list[dict]) -> list[str]:
    """每条序列的标签前缀，如 "backend=backend-a "；所有序列都相同的标签省略。

    只有一条序列时保留全部标签，否则模型不知道这个值属于谁。
    """
    values_by_label = defaultdict(set)
    for series in result:
        for k, val in series.get("metric", {}).items():
            values_by_label[k].add(val)
    if len(result) > 1:
        keep = {k for k, vals in values_by_label.items() if len(vals) > 1}
    else:
        keep = set(values_by_label)

    prefixes = []
    for series in result:
        metric = series.get("metric", {})
        parts = [f"{k}={metric[k]} " for k in metric if k in keep]
        prefixes.append("".join(parts) or "{} ")
    return prefixes


def _truncation_note(total: int, shown: int) -> list[str]:
    return [f"... and {total - shown} more series\n"] if total > shown else []


def format_scalar(result: list) -> str:
    return (
        f"evaluated at: {_local_time(result[0]).strftime(TIME_FMT)}\n"
        f"scalar_value = {result[1]}\n"
    )


def format_vector(result: list[dict], max_series: int = 20) -> str:
    msg = [
        f"evaluated at: {_local_time(result[0]['value'][0]).strftime(TIME_FMT)}\n",
        f"{len(result)} series:\n",
    ]
    for prefix, series in zip(_label_prefixes(result)[:max_series], result):
        msg.append(f"{prefix}{series['value'][1]}\n")
    msg += _truncation_note(len(result), min(len(result), max_series))
    return "".join(msg)


def format_matrix(result: list[dict], max_series: int = 20, max_points: int = 5) -> str:
    """range vector（如 x[1m]）：每条序列只显示最后 max_points 个原始样本。

    开头提醒模型：counter 的原始样本是累计值，看速率要用 rate()/increase()。
    """
    all_ts = [ts for series in result for ts, _ in series["values"]]
    start, end = _local_time(min(all_ts)), _local_time(max(all_ts))
    longest = max(len(series["values"]) for series in result)
    msg = [
        (
            "range vector: raw samples, not rates. For counters these are cumulative "
            "totals; use rate()/increase() to get change over time.\n"
        ),
        f"samples from {start.strftime(TIME_FMT)} to {end.strftime('%H:%M:%S')}\n",
        (
            f"{len(result)} series, showing at most the last {max_points} of up to "
            f"{longest} samples each (time=value):\n"
        ),
    ]
    for prefix, series in zip(_label_prefixes(result)[:max_series], result):
        points = series["values"][-max_points:]
        samples = "  ".join(
            f"{_local_time(ts).strftime('%H:%M:%S')}={v}" for ts, v in points
        )
        msg.append(f"{prefix}{samples}\n")
    msg += _truncation_note(len(result), min(len(result), max_series))
    return "".join(msg)


def query_prometheus(params: PrometheusQueryInput, context: ToolUseContext) -> str:
    if context.http_client is None or context.prometheus_url is None:
        raise PrometheusError("prometheus is not configured for this agent")

    # 超时、连不上会抛异常，由 run_tool_call 转成 tool 消息
    try:
        r = context.http_client.post(
            url=f"{context.prometheus_url}/api/v1/query", data={"query": params.query}
        )
    except (httpx2.ConnectError, httpx2.TimeoutException) as e:
        # 真正连不上或超时：监控系统不可用，改写查询没有用
        raise PrometheusError(
            f"cannot reach Prometheus at {context.prometheus_url}: {e}. "
            "This is a monitoring outage; rewriting the query will not help."
        ) from e
    except httpx2.TransportError as e:
        # 其他传输层错误（如 URL 缺少协议）：不臆断原因，原样给出
        raise PrometheusError(
            f"request to Prometheus at {context.prometheus_url} failed: "
            f"{type(e).__name__}: {e}"
        ) from e
    if r.status_code not in (200, 400):
        raise PrometheusError(f"unexpected HTTP {r.status_code} from Prometheus")

    content = InstantQueryResponse.model_validate(r.json())

    # 查询不成功，需要报错
    if not content.is_success:
        raise PrometheusError(content.error or "query failed")

    # 查询成功，结果为空，这里不报错
    if content.is_empty:
        return (
            "0 series matched. Possible causes: wrong metric/label name or value, "
            "or no traffic observed yet. An empty result is no evidence either way "
            "about health; check with another query (e.g. up, or a broader selector)."
        )

    if content.data.resultType == "vector":
        return format_vector(content.data.result)
    elif content.data.resultType == "scalar":
        return format_scalar(content.data.result)
    elif content.data.resultType == "matrix":
        return format_matrix(content.data.result)
    else:
        # string 及未来新增的类型：明确报错，不让函数悄悄返回 None
        raise PrometheusError(f"unsupported resultType: {content.data.resultType}")


DESCRIPTION = """查询 InferGate 网关及其观测组件的 Prometheus 指标（PromQL instant query，取当前时刻的值）。
需要判断网关健康、流量、错误率、延迟、后端状态、容器是否在运行，或观测链路本身是否正常时使用。只读，不会改变任何系统状态。

可用指标（类型）{标签}：含义
- up (gauge) {job, instance}：Prometheus 上次抓取该 job 是否成功，1=成功。为 0 时该 job 的其他指标都是旧数据，先排查它。job="infergate" 只是网关本身（后端不被抓取）；其余 job：jaeger、loki、alloy、prometheus、grafana、container-exporter
- infergate_requests_total (counter) {route, status, outcome, reason}：已结束的业务请求数
- infergate_request_duration_seconds (histogram) {route, outcome}：请求总耗时
- infergate_request_first_byte_seconds (histogram) {route, outcome}：从收到请求到后端流式首个数据块的时间，仅流式请求有样本
- infergate_backend_attempts_total (counter) {backend, outcome}：向后端的每次尝试，含 fallback 中失败的尝试
- infergate_backend_attempt_duration_seconds (histogram) {backend, outcome}：每次后端尝试的耗时
- infergate_backend_healthy (gauge) {backend}：1=健康，0=不健康或尚未探测
- infergate_active_requests (gauge)：当前占用的并发名额

标签取值
- route：/v1/chat/completions、/v1/responses
- status：HTTP 状态码字符串，如 "200"、"429"、"502"；"none" 表示响应头未发出
- outcome：completed、rejected、transport_error、backend_http_error、stream_error、cancelled
- reason（requests_total）：none、rate_limit_exceeded、concurrency_limit_exceeded、invalid_infergate_key、invalid_request_body、no_backend_available、backend_transport_failure
- backend：backend-a、backend-b
流式请求可能 status="200" 但 outcome="stream_error"，判断成败要看 outcome。

注意
- counter 是进程启动以来的累计值，进程重启会清零；看当前速率用 rate(x[1m])
- histogram 查询要用 x_bucket 序列，分位数用 histogram_quantile，sum by 中必须保留 le。桶从 0.01s 开始，结果落在第一个桶内时只说明"不超过 10ms"
- 序列只在首次被观测后才出现；结果为空表示没有匹配的序列（可能是标签写错或尚无流量），不代表系统正常
- 新序列出现之前的增长不计入 increase/rate：例如此前从未有过的 429 在一次抓取间隔（5s）内突发 6 次，序列第一次被抓到时已是 6，increase 和 rate 都是 0。突发或首次出现的事件请用 query_logs 统计，指标与日志对不上时优先怀疑这一点

容器状态（job="container-exporter"，每次抓取时实时读取 Docker）{project, service}
project：infergate-app（gateway、backend-a、backend-b）、infergate-observability（各观测组件）
- container_running (gauge)：1=进程在运行。判断"现在是否挂了"以它为准；infergate_backend_healthy 依赖网关的周期探测，会滞后几到十几秒，短暂不一致是正常的。若 running=1 但 healthy=0 持续数十秒以上，说明进程活着但不响应（卡住）
- container_health (gauge) {status=healthy|unhealthy|starting|none}：当前状态的那条序列为 1。只在 running=1 时有意义；已停止或未配置 healthcheck 的容器为 none
- container_last_exit_code (gauge)：上次退出的退出码，只在 running=0 时有意义。143=收到 SIGTERM（正常停止，如 docker stop），137=被 SIGKILL（OOM 或强制终止），0=正常退出。容器再次启动后 Docker 会把它重置为 0，要回看已恢复容器的退出原因用 max_over_time(container_last_exit_code[1h])
- container_oom_killed (gauge)：上次退出是否因内存不足被杀，同样会在再次启动时重置，回看同上用 max_over_time
- container_restarts_total (counter)：只统计 Docker 重启策略自动发起的重启，手动 docker restart、stop 后 start 都不计入；判断某段时间内启动过几次用 changes(container_started_at_seconds[1h])
- container_started_at_seconds (gauge)：最近一次启动的 Unix 时间戳；要知道启动了多久用 time() - container_started_at_seconds（单位秒），不要自己换算时间戳
容器被删除（如 docker compose down）后它的序列会消失，查询结果为空而不是 0

日志链路（job="alloy" 采集应用容器日志并推送，job="loki" 存储）
- loki_write_sent_entries_total (counter, alloy)：成功送达 Loki 的日志行数。网关有请求而它不增长，说明日志链路断了
- loki_write_dropped_entries_total (counter, alloy) {reason}：Alloy 放弃发送的行数；ingester_error 表示被 Loki 拒收且不再重试
- loki_discarded_samples_total (counter, loki) {reason}：Loki 拒收的行数及原因。too_far_behind=比该日志流已有的最新一行早 1 小时以上；greater_than_max_sample_age=早于 7 天前；rate_limited=瞬时写入过多（Alloy 会重试，重试的同一批会被重复计数）
- 已知现象：Alloy 重读历史日志时，dropped{reason="ingester_error"} 和 discarded{too_far_behind / greater_than_max_sample_age} 会出现一次性的大台阶（瞬时重发量大，同时还会出现 rate_limited）。重读只发生在 Alloy 首次发现某容器、Alloy 容器被重建或重启（如改配置）、或 Alloy 重启时某应用容器正处于停止状态；应用容器自身的重启不会触发。用 changes(container_started_at_seconds{service="alloy"}[..]) 看 Alloy 是否在台阶出现时启动过。被拒的是早已写入过的旧日志，没有日志丢失，日志查询不受影响。只有 dropped 持续增长，或 sent 不增长而网关有请求，才说明日志真的在丢
- 两边计数器的起点不同（各自进程启动以来），只比较同一时间窗口内的增量，不要比较绝对值

Trace 链路（job="jaeger"）。这些计数器名没有 _total 后缀
- otelcol_receiver_accepted_spans (counter) {transport}：Jaeger 收下的 span 数。只有 transport="http" 是网关发来的；transport="grpc" 是 Jaeger 追踪它自己（包括 query_trace 的每一次查询），不能用来判断网关链路
- otelcol_receiver_refused_spans、otelcol_receiver_failed_spans (counter) {transport}：被拒收、内部处理失败的 span，增长说明 Jaeger 本身有问题
- otelcol_exporter_sent_spans (counter)：写入存储的 span 数，稳定时与 accepted 相等；长时间明显少于 accepted 说明写存储失败
- otelcol_process_uptime：Jaeger 进程已运行的秒数。trace 只存在内存里，重启前的 trace 全部丢失；query_trace 查不到时先看它
判断网关的 span 是否到达 Jaeger：increase(otelcol_receiver_accepted_spans{transport="http"}[5m])。结果为空表示 Jaeger 启动以来没收到过，为 0 表示这段时间没收到；两种情况都要对照同期 increase(infergate_requests_total[5m])，网关有请求而 Jaeger 没收到才说明链路断了。Jaeger 重启后的几分钟内，窗口里还混有重启前的样本

返回格式：查询时刻（本地时间）加每行一条序列。所有序列都相同的标签会被省略，数值是 Prometheus 返回的原值（不做四舍五入），超过上限的序列会被截断并注明剩余数量。"""

QUERY_PROMETHEUS = Tool(
    name="query_prometheus",
    description=DESCRIPTION,
    input_schema=PrometheusQueryInput,
    fn=query_prometheus,
)

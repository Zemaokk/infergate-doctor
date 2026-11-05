from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from agent_learn.tools.base import Tool
from agent_learn.tools.tool_use_context import ToolUseContext

# 尚未完成：输出格式化、空结果提示、连接失败的错误信息。未加入 REGISTRY。


class PrometheusError(Exception): ...


class QueryData(BaseModel):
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


def query_prometheus(params: PrometheusQueryInput, context: ToolUseContext) -> str:
    if context.http_client is None or context.prometheus_url is None:
        raise PrometheusError("prometheus is not configured for this agent")

    # 超时、连不上会抛异常，由 run_tool_call 转成 tool 消息
    r = context.http_client.post(
        url=f"{context.prometheus_url}/api/v1/query", data={"query": params.query}
    )
    content = InstantQueryResponse.model_validate(r.json())

    if not content.is_success:
        raise PrometheusError(content.error or "query failed")

    if content.is_empty:
        return "result is empty"

    return str(content.model_dump())  # TODO: 按约定格式化


DESCRIPTION = """查询 InferGate 网关的 Prometheus 指标（PromQL instant query，取当前时刻的值）。
需要判断网关健康、流量、错误率、延迟或后端状态时使用。只读，不会改变任何系统状态。

可用指标（类型）{标签}：含义
- up (gauge) {job, instance}：Prometheus 上次抓取 InferGate 是否成功，1=成功。为 0 时其他指标都是旧数据，先排查它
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

返回格式：查询时刻（本地时间）加每行一条序列。所有序列都相同的标签会被省略，数值四舍五入，超过上限的序列会被截断并注明剩余数量。"""

QUERY_PROMETHEUS = Tool(
    name="query_prometheus",
    description=DESCRIPTION,
    input_schema=PrometheusQueryInput,
    fn=query_prometheus,
)

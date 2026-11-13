from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from agent_learn.tools.base import Tool
from agent_learn.tools.tool_use_context import ToolUseContext

# 每个枚举值都要对应一个能实际注入的评估场景；没有场景的值（如网络层故障）先不加，
# 否则永远测不到，还多给模型一个选错的机会。

Verdict = Literal["healthy", "degraded", "unhealthy", "unknown"]

FaultType = Literal[
    "none",
    "gateway_down",
    "backend_down",
    "backend_unresponsive",
    "overloaded",
    "observability_down",
    "observability_data_loss",
    "unknown",
]

Component = Literal[
    "gateway",
    "backend-a",
    "backend-b",
    "prometheus",
    "loki",
    "alloy",
    "jaeger",
    "grafana",
    "container-exporter",
]


class SubmitVerdictInput(BaseModel):
    """诊断的结构化结论（答题卡）。没有默认值：严格模式要求每个字段都填写。"""

    model_config = ConfigDict(extra="forbid")

    verdict: Verdict = Field(
        description=(
            "InferGate 服务本身的状态，从用户角度判断。"
            "healthy=请求正常处理且无需任何人处理；"
            "degraded=仍能服务但用户受影响或失去冗余（如一台后端不可用、限流拒绝大量请求）；"
            "unhealthy=无法正常服务（如网关挂了、两台后端都不可用）；"
            "unknown=证据不足以判断（如没有流量、或 Prometheus 不可用导致业务指标缺失）。"
            "只有观测组件出问题、但剩下的证据仍足以判断服务时，按服务本身的状态填写"
        )
    )
    fault_type: FaultType = Field(
        description=(
            "最主要的故障类型。"
            "none=没有发现故障；"
            "gateway_down=网关进程不在运行；"
            "backend_down=后端进程不在运行（一台或两台）；"
            "backend_unresponsive=后端进程在运行但不响应请求（连接后无回应、请求超时）；"
            "overloaded=流量超出配置的容量，请求被限流或并发上限拒绝，组件本身正常；"
            "observability_down=某个观测组件不在运行或停止工作；"
            "observability_data_loss=观测数据缺失（如 Jaeger 重启后旧 trace 丢失、日志未送达 Loki）；"
            "unknown=发现了异常但无法确定类型"
        )
    )
    components: list[Component] = Field(
        description=(
            "出问题的组件，按 compose service 名填写；没有具体组件出问题时（如 overloaded、none）填空列表"
        )
    )
    cause: str = Field(
        description="一两句话说明原因和关键证据（指标值、日志、trace），供人阅读"
    )


def submit_verdict(params: SubmitVerdictInput, context: ToolUseContext) -> str:
    # 只确认收到，不透露对错；参数由 run_agent 从 ToolResult.params 取走
    return "verdict recorded; the diagnosis is finished."


DESCRIPTION = """提交本次诊断的结构化结论，调用后诊断立即结束，之后不能再查询或修改。
先完成调查、在同一条消息里写好给人看的报告，最后调用一次本工具。
参数校验失败时会收到错误，修正后重新提交即可。"""

SUBMIT_VERDICT = Tool(
    name="submit_verdict",
    description=DESCRIPTION,
    input_schema=SubmitVerdictInput,
    fn=submit_verdict,
    terminal=True,
)

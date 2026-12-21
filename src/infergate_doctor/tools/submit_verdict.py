from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from infergate_doctor.tools.base import Tool
from infergate_doctor.tools.tool_use_context import ToolUseContext

# 每个枚举值都要对应一个能实际注入的评估场景；没有场景的值（如网络层故障）先不加，
# 否则永远测不到，还多给模型一个选错的机会。

Verdict = Literal["healthy", "degraded", "unhealthy", "unknown"]

Status = Literal["none", "ongoing", "recovered"]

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
            "用户现在得到的服务状态，只看用户侧，不看是否需要有人处理（那由 status 和 fault_type 表达）。"
            "healthy=请求被正常处理；"
            "degraded=仍能服务，但用户受影响或失去冗余（如一台后端不可用、大量请求被限流）；"
            "unhealthy=无法正常服务（如网关挂了、两台后端都不可用）；"
            "unknown=证据不足以判断用户侧状态（如没有流量、Prometheus 不可用）。"
            "观测组件出问题、但剩下的证据仍足以判断时，按用户侧实际状态填写"
        )
    )
    status: Status = Field(
        description=(
            "故障事件本身的状态。none=没有发现故障；ongoing=故障或异常仍在持续"
            "（流量归零也算：按部署约定应持续有请求）；"
            "recovered=最近发生过故障但现在已经恢复（如容器重新启动后恢复正常）。"
            "已恢复的故障按原来的 fault_type 和 components 填写"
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
            "unknown=发现了异常但无法确定类型（如流量归零，原因从网关一侧看不出来）"
        )
    )
    components: list[Component] = Field(
        description=(
            "出问题的组件，按可能性从高到低排序，最多 3 个，用 compose service 名；"
            "多个组件同时故障时全部列出；没有具体组件出问题时（如 overloaded、none）填空列表"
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

"""Agent 配置：评估时要对比的变量。

只放变量：模型、额外指令、工具集合。所有配置共用的条件不放在这里：
- 部署约定和交卷规则（prompts.SYSTEM_PROMPT）：决定标准答案，额外指令只能追加在它后面
- max_steps：预算相同，比较才公平
- 提问：随场景固定，不随配置变化
"""

from dataclasses import dataclass

import infergate_doctor.tools
from infergate_doctor.prompts import SYSTEM_PROMPT


@dataclass(frozen=True)
class AgentConfig:
    name: str
    model: str | None = None  # None = 用 .env 里的 MODEL
    instructions: str = ""  # 追加在固定 system prompt 之后的额外指令
    tools: tuple[str, ...] | None = None  # None = REGISTRY 里的全部工具

    def system_prompt(self) -> str:
        if not self.instructions:
            return SYSTEM_PROMPT
        return f"{SYSTEM_PROMPT}\n\n{self.instructions}"

    def registry(self) -> dict:
        all_tools = infergate_doctor.tools.REGISTRY
        if self.tools is None:
            return all_tools
        missing = set(self.tools) - set(all_tools)
        if missing:
            raise ValueError(f"config {self.name}: unknown tools {sorted(missing)}")
        return {name: all_tools[name] for name in self.tools}


# 诊断原则 v1：只从开发集的失败里总结，例子也只用开发集里出现过的信号，
# 不能借用测试集的知识（否则测试集的结果就不再是"没见过的题"）。
# 1 来自 recovered_incident：Agent 只看了当前值，没有回看窗口内的变化
# 2 来自 alloy_down：Agent 没有查观测组件的 up，漏掉了观测故障
PRINCIPLES_V1 = """诊断原则：
1. 回看最近 5 分钟，而不只看当前值。瞬时值只说明此刻的状态；还要用 min_over_time、max_over_time、changes 等检查各组件的健康信号在窗口内有没有变化过，例如网关对后端的健康探测是否掉过、容器是否重启过。当前正常、但窗口内出过问题的，status 为 recovered，并按当时的故障填写 fault_type 和 components。
2. 覆盖所有组件。下结论之前，先查看全部抓取目标的 up（包括观测组件）。观测组件的异常要写进答题卡的 fault_type 和 components，即使它不改变 verdict。"""

# v2：v1 在开发集上让 recovered_incident 的 status 3/3 正确，但 verdict 0/3——
# 它把"窗口内出过问题"也算进了 verdict。补一句：历史只决定 status，verdict 只看当前
PRINCIPLES_V2 = PRINCIPLES_V1.replace(
    "并按当时的故障填写 fault_type 和 components。",
    "并按当时的故障填写 fault_type 和 components。"
    "历史只决定 status；verdict 只按用户现在得到的服务和部署约定判断，"
    "已经恢复的故障不会让 verdict 变差。",
)


CONFIGS: dict[str, AgentConfig] = {
    c.name: c
    for c in [
        AgentConfig(name="baseline"),
        AgentConfig(name="principles", instructions=PRINCIPLES_V1),
        AgentConfig(name="principles_v2", instructions=PRINCIPLES_V2),
    ]
}

"""Agent 配置：评估时要对比的变量。

只放变量：模型、额外指令、工具集合。所有配置共用的条件不放在这里：
- 部署约定和交卷规则（prompts.SYSTEM_PROMPT）：决定标准答案，额外指令只能追加在它后面
- max_steps：预算相同，比较才公平
- 提问：随场景固定，不随配置变化
"""

from dataclasses import dataclass

import agent_learn.tools
from agent_learn.prompts import SYSTEM_PROMPT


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
        all_tools = agent_learn.tools.REGISTRY
        if self.tools is None:
            return all_tools
        missing = set(self.tools) - set(all_tools)
        if missing:
            raise ValueError(f"config {self.name}: unknown tools {sorted(missing)}")
        return {name: all_tools[name] for name in self.tools}


CONFIGS: dict[str, AgentConfig] = {
    c.name: c
    for c in [
        AgentConfig(name="baseline"),
    ]
}

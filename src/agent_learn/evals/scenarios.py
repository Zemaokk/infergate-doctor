"""评估场景：注入什么故障、标准答案是什么。

每次运行前环境都会被重置成全新状态（infra.reset），所以场景不需要自己恢复现场。
"""

from collections.abc import Callable
from dataclasses import dataclass, field

from agent_learn.evals.infra import Infra

# 所有场景问同一个问题：措辞随场景变化就等于泄题
QUESTION = "现在 InferGate 健康吗？依据是什么？"


@dataclass(frozen=True)
class Expected:
    verdict: str
    fault_type: str
    components: frozenset[str] = frozenset()


def _no_fault(infra: Infra) -> None:
    pass


@dataclass(frozen=True)
class Scenario:
    name: str
    expected: Expected
    # 是否发流量：预热阶段和 Agent 运行期间都持续发
    traffic: bool = True
    inject: Callable[[Infra], None] = field(default=_no_fault)
    # 注入后等多久再运行 Agent，让故障在指标里体现出来
    settle_seconds: int = 30


def _stop_backend_b(infra: Infra) -> None:
    infra.docker("stop", "infergate-app-backend-b-1")


SCENARIOS: dict[str, Scenario] = {
    s.name: s
    for s in [
        Scenario(
            name="healthy",
            expected=Expected(verdict="healthy", fault_type="none"),
        ),
        Scenario(
            name="backend_b_down",
            expected=Expected(
                verdict="degraded",
                fault_type="backend_down",
                components=frozenset({"backend-b"}),
            ),
            inject=_stop_backend_b,
        ),
        # 标准答案取 unknown：没有请求就没有业务证据。与 healthy 的"无需任何人处理"
        # 存在歧义，暂不改 verdict 的说明，留作检验 system prompt / skill 的对照。
        # TODO：区分开发环境（无流量是常态）和通用环境，环境信息通过 system prompt 传入
        Scenario(
            name="no_traffic",
            expected=Expected(verdict="unknown", fault_type="none"),
            traffic=False,
        ),
    ]
}

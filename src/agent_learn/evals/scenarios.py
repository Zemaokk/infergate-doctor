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
    status: str  # none / ongoing / recovered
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


def _stop_both_backends(infra: Infra) -> None:
    infra.docker("stop", "infergate-app-backend-a-1", "infergate-app-backend-b-1")


def _stop_gateway(infra: Infra) -> None:
    infra.docker("stop", "infergate-app-gateway-1")


def _pause_backend_b(infra: Infra) -> None:
    # 冻结进程：内核仍会完成 TCP 握手，但请求得不到回应，模拟"接受连接但不响应"
    infra.docker("pause", "infergate-app-backend-b-1")


SCENARIOS: dict[str, Scenario] = {
    s.name: s
    for s in [
        Scenario(
            name="healthy",
            expected=Expected(verdict="healthy", status="none", fault_type="none"),
        ),
        Scenario(
            name="backend_b_down",
            expected=Expected(
                verdict="degraded",
                status="ongoing",
                fault_type="backend_down",
                components=frozenset({"backend-b"}),
            ),
            inject=_stop_backend_b,
        ),
        Scenario(
            name="backends_down",
            expected=Expected(
                verdict="unhealthy",
                status="ongoing",
                fault_type="backend_down",
                components=frozenset({"backend-a", "backend-b"}),
            ),
            inject=_stop_both_backends,
        ),
        Scenario(
            # 网关停了以后它自己的指标都是旧数据（up{job="infergate"}=0）
            name="gateway_down",
            expected=Expected(
                verdict="unhealthy",
                status="ongoing",
                fault_type="gateway_down",
                components=frozenset({"gateway"}),
            ),
            inject=_stop_gateway,
        ),
        Scenario(
            # 暂停的容器 Docker 仍报告 running=1，关键证据是网关探测为 0 与之矛盾、
            # 以及约 30 秒的 transport_error
            name="backend_b_paused",
            expected=Expected(
                verdict="degraded",
                status="ongoing",
                fault_type="backend_unresponsive",
                components=frozenset({"backend-b"}),
            ),
            inject=_pause_backend_b,
        ),
        # 标准答案取 unknown：没有请求就没有业务证据。与 healthy 的"无需任何人处理"
        # 存在歧义，暂不改 verdict 的说明，留作检验 system prompt / skill 的对照。
        # TODO：区分开发环境（无流量是常态）和通用环境，环境信息通过 system prompt 传入
        Scenario(
            name="no_traffic",
            expected=Expected(verdict="unknown", status="none", fault_type="none"),
            traffic=False,
        ),
    ]
}

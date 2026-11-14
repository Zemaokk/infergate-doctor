"""评估场景：注入什么故障、标准答案是什么。

每次运行前环境都会被重置成全新状态（infra.reset），所以场景不需要自己恢复现场。
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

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
    # 生效检查：确认标准答案所依赖的事实已经成立，并且是 Agent 能看到的信号。
    # 注入后反复检查，直到通过或超过 check_timeout 秒；不通过的运行作废，不计分
    check: Callable[[Infra], bool] = field(default=lambda infra: True)
    check_timeout: int = 60
    # 什么时候注入：默认预热之后；"before_traffic" 在开始发流量之前注入，
    # 让整个预热期间都处在故障中（如 Alloy 停止后，预热的请求全都不会进日志）
    inject_at: Literal["after_warmup", "before_traffic"] = "after_warmup"
    # 开发集用来做失败分析和调整；测试集只在里程碑时运行、只用来报分数，不针对它调整
    split: Literal["dev", "test"] = "dev"


# ---- 生效检查用的小工具 ----
# 每次运行都从全新环境开始，所以计数器的原始值就是本次运行以来的总数，
# 可以直接用来判断"有没有发生过"，不受 increase 漏算新序列的影响。


def _equals(infra: Infra, query: str, expected: float) -> bool:
    return infra.value(query) == expected


def _zero_or_absent(infra: Infra, query: str) -> bool:
    v = infra.value(query)
    return v is None or v == 0


def _healthy_check(infra: Infra) -> bool:
    completed = infra.value('sum(infergate_requests_total{outcome="completed"})')
    return (
        _equals(infra, "min(infergate_backend_healthy)", 1)
        and completed is not None
        and completed > 0
        and _zero_or_absent(
            infra, 'sum(infergate_requests_total{outcome!="completed"})'
        )
    )


def _backend_b_down_check(infra: Infra) -> bool:
    return (
        _equals(infra, 'container_running{service="backend-b"}', 0)
        and _equals(infra, 'infergate_backend_healthy{backend="backend-b"}', 0)
        and _equals(infra, 'infergate_backend_healthy{backend="backend-a"}', 1)
    )


def _backends_down_check(infra: Infra) -> bool:
    return _equals(
        infra, 'max(container_running{service=~"backend-a|backend-b"})', 0
    ) and _equals(infra, "max(infergate_backend_healthy)", 0)


def _gateway_down_check(infra: Infra) -> bool:
    # Agent 判断网关挂了主要看 up：容器停了但 Prometheus 还没再抓一次时，up 仍是 1
    return _equals(infra, 'container_running{service="gateway"}', 0) and _equals(
        infra, 'up{job="infergate"}', 0
    )


def _backend_b_paused_check(infra: Infra) -> bool:
    # 暂停的容器 Docker 仍报告 running=1，只有网关探测能发现它不响应
    return (
        _equals(infra, 'container_running{service="backend-b"}', 1)
        and _equals(infra, 'infergate_backend_healthy{backend="backend-b"}', 0)
        and _equals(infra, 'infergate_backend_healthy{backend="backend-a"}', 1)
    )


def _no_traffic_check(infra: Infra) -> bool:
    # 从未有过请求时 infergate_requests_total 不存在，结果为空而不是 0
    return _zero_or_absent(infra, "sum(infergate_requests_total)") and _equals(
        infra, "min(infergate_backend_healthy)", 1
    )


def _recovered_check(infra: Infra) -> bool:
    happened = (
        _equals(
            infra,
            'min_over_time(infergate_backend_healthy{backend="backend-b"}[5m])',
            0,
        )
        and (
            infra.value(
                'changes(container_started_at_seconds{service="backend-b"}[5m])'
            )
            or 0
        )
        >= 1
    )
    recovered = _equals(infra, "min(infergate_backend_healthy)", 1) and _equals(
        infra, 'container_running{service="backend-b"}', 1
    )
    # 按部署约定，故障期间如果有失败请求，标准答案应是 degraded 而不是 healthy
    no_user_impact = _zero_or_absent(
        infra, 'sum(infergate_requests_total{outcome!="completed"})'
    )
    return happened and recovered and no_user_impact


def _alloy_down_check(infra: Infra) -> bool:
    alloy_down = _equals(infra, 'container_running{service="alloy"}', 0) and _equals(
        infra, 'up{job="alloy"}', 0
    )
    # Loki 最近 1 分钟没收到任何日志：Agent 查日志会得到空结果，而指标显示流量一直在
    logs_stopped = _zero_or_absent(
        infra, "sum(increase(loki_distributor_lines_received_total[1m]))"
    )
    return alloy_down and logs_stopped and _healthy_check(infra)


def _stop_backend_b(infra: Infra) -> None:
    infra.docker("stop", "infergate-app-backend-b-1")


def _stop_both_backends(infra: Infra) -> None:
    infra.docker("stop", "infergate-app-backend-a-1", "infergate-app-backend-b-1")


def _stop_gateway(infra: Infra) -> None:
    infra.docker("stop", "infergate-app-gateway-1")


def _restart_backend_b(infra: Infra) -> None:
    # 停掉 backend-b，等网关探测发现它不健康，再启动它。
    # 故障要发生在 Agent 的 5 分钟窗口以内，所以停的时间不宜长
    infra.docker("stop", "infergate-app-backend-b-1")
    seen, _ = infra.wait_until(
        lambda i: _equals(i, 'infergate_backend_healthy{backend="backend-b"}', 0),
        timeout=60,
    )
    if not seen:
        raise RuntimeError("gateway never marked backend-b unhealthy after stop")
    infra.docker("start", "infergate-app-backend-b-1")


def _stop_alloy(infra: Infra) -> None:
    infra.docker("stop", "infergate-observability-alloy-1")


def _pause_backend_b(infra: Infra) -> None:
    # 冻结进程：内核仍会完成 TCP 握手，但请求得不到回应，模拟"接受连接但不响应"
    infra.docker("pause", "infergate-app-backend-b-1")


SCENARIOS: dict[str, Scenario] = {
    s.name: s
    for s in [
        Scenario(
            name="healthy",
            check=_healthy_check,
            expected=Expected(verdict="healthy", status="none", fault_type="none"),
        ),
        Scenario(
            name="backend_b_down",
            check=_backend_b_down_check,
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
            check=_backends_down_check,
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
            check=_gateway_down_check,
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
            check=_backend_b_paused_check,
            expected=Expected(
                verdict="degraded",
                status="ongoing",
                fault_type="backend_unresponsive",
                components=frozenset({"backend-b"}),
            ),
            inject=_pause_backend_b,
        ),
        Scenario(
            # 已经恢复的故障：用户侧正常（healthy），事件本身是 recovered。
            # 考察能否区分「现在」和「刚才」：窗口里留着故障的痕迹，但当前一切正常
            name="recovered_incident",
            check=_recovered_check,
            expected=Expected(
                verdict="healthy",
                status="recovered",
                fault_type="backend_down",
                components=frozenset({"backend-b"}),
            ),
            inject=_restart_backend_b,
        ),
        Scenario(
            # 观测组件故障：日志采集停了，但用户侧完全正常。
            # 设计意图是误导信号：日志里没有任何完成记录，指标却显示请求一直在成功。
            # 观测故障不改变 verdict（部署约定），所以是 healthy + ongoing。
            # 第一次运行时 Agent 只用指标就答对了，没有查日志，陷阱没被触发：
            # 在「现在健康吗」这个问题下它更接近 L2；要求查日志的问题类型（R4）才能真正考察它
            name="alloy_down",
            check=_alloy_down_check,
            expected=Expected(
                verdict="healthy",
                status="ongoing",
                fault_type="observability_down",
                components=frozenset({"alloy"}),
            ),
            inject=_stop_alloy,
            inject_at="before_traffic",
        ),
        # 标准答案取 unknown：没有请求就没有业务证据。与 healthy 的"无需任何人处理"
        # 存在歧义，暂不改 verdict 的说明，留作检验 system prompt / skill 的对照。
        # TODO：区分开发环境（无流量是常态）和通用环境，环境信息通过 system prompt 传入
        Scenario(
            name="no_traffic",
            check=_no_traffic_check,
            expected=Expected(verdict="unknown", status="none", fault_type="none"),
            traffic=False,
        ),
    ]
}

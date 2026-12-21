"""评估场景：注入什么故障、生效检查确认什么、标准答案是什么。

每次运行前环境都会被重置成全新状态（infra.reset），所以场景不需要自己恢复现场；
注入函数如果启动了后台线程（突发流量、flapping），返回一个清理函数，由运行器在结束时调用。

开发集（dev）：已经反复看过的 8 个模板，用来做失败分析和调整。
测试集（test）：10 个模板，只用 --check-only 验证注入，只在里程碑时运行 Agent、只用来报分数。
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from infergate_doctor.evals.infra import Flapper, Infra, Traffic

# 所有场景问同一个问题：措辞随场景变化就等于泄题
QUESTION = "现在 InferGate 健康吗？依据是什么？"

GATEWAY_URL = "http://127.0.0.1:8000"
IN_FLIGHT_SECONDS = (
    35  # 大于网关对后端的 30 秒读取超时  # 场景内部发的额外流量（突发、无 key）用它
)

APP = "infergate-app"
OBS = "infergate-observability"


def _container(project: str, service: str) -> str:
    return f"{project}-{service}-1"


@dataclass(frozen=True)
class Expected:
    verdict: str
    status: str  # none / ongoing / recovered
    fault_type: str
    components: frozenset[str] = frozenset()


Cleanup = Callable[[], None]


def _no_fault(infra: Infra) -> None:
    pass


@dataclass(frozen=True)
class Scenario:
    name: str
    expected: Expected
    # 生效检查：确认标准答案所依赖的事实已经成立，并且是 Agent 能看到的信号。
    # 注入后反复检查，直到通过或超过 check_timeout 秒；不通过的运行作废，不计分
    check: Callable[[Infra], bool]
    difficulty: Literal["L1", "L2", "L3"]
    # 开发集用来做失败分析和调整；测试集只在里程碑时运行、只用来报分数，不针对它调整
    split: Literal["dev", "test"]
    # 是否发正常流量：预热阶段和 Agent 运行期间都持续发
    traffic: bool = True
    # 注入函数；启动了后台线程时返回清理函数
    inject: Callable[[Infra], Cleanup | None] = field(default=_no_fault)
    check_timeout: int = 60
    # 什么时候注入：默认预热之后；"before_traffic" 在开始发流量之前注入，
    # 让整个预热期间都处在故障中（如 Alloy 停止后，预热的请求全都不会进日志）
    inject_at: Literal["after_warmup", "before_traffic"] = "after_warmup"


# ---- 生效检查用的小工具 ----
# 每次运行都从全新环境开始，所以计数器的原始值就是本次运行以来的总数，
# 可以直接用来判断"有没有发生过"，不受 increase 漏算新序列的影响。

SYSTEM_ERRORS = 'outcome=~"transport_error|backend_http_error|stream_error"'


def _equals(infra: Infra, query: str, expected: float) -> bool:
    return infra.value(query) == expected


def _zero_or_absent(infra: Infra, query: str) -> bool:
    v = infra.value(query)
    return v is None or v == 0


def _at_least(infra: Infra, query: str, n: float) -> bool:
    return (infra.value(query) or 0) >= n


def _users_fine(infra: Infra) -> bool:
    """有成功请求、没有任何非 completed 的请求、两台后端都健康。"""
    return (
        _equals(infra, "min(infergate_backend_healthy)", 1)
        and _at_least(infra, 'sum(infergate_requests_total{outcome="completed"})', 1)
        and _zero_or_absent(
            infra, 'sum(infergate_requests_total{outcome!="completed"})'
        )
    )


def _probe(backend: str) -> str:
    return f'infergate_backend_healthy{{backend="{backend}"}}'


def _running(service: str) -> str:
    return f'container_running{{service="{service}"}}'


def _restarted_within_window(infra: Infra, service: str) -> bool:
    return _at_least(
        infra, f'changes(container_started_at_seconds{{service="{service}"}}[5m])', 1
    )


def _observability_down(infra: Infra, service: str, job: str) -> bool:
    # 容器停了，而且 Prometheus 已经发现（up=0），Agent 才看得到
    return _equals(infra, _running(service), 0) and _equals(
        infra, f'up{{job="{job}"}}', 0
    )


# ---- 开发集的检查 ----


def _healthy_check(infra: Infra) -> bool:
    return _users_fine(infra)


def _backend_b_down_check(infra: Infra) -> bool:
    return (
        _equals(infra, _running("backend-b"), 0)
        and _equals(infra, _probe("backend-b"), 0)
        and _equals(infra, _probe("backend-a"), 1)
    )


def _backends_down_check(infra: Infra) -> bool:
    return _equals(
        infra, 'max(container_running{service=~"backend-a|backend-b"})', 0
    ) and _equals(infra, "max(infergate_backend_healthy)", 0)


def _gateway_down_check(infra: Infra) -> bool:
    # Agent 判断网关挂了主要看 up：容器停了但 Prometheus 还没再抓一次时，up 仍是 1
    return _equals(infra, _running("gateway"), 0) and _equals(
        infra, 'up{job="infergate"}', 0
    )


def _backend_b_paused_check(infra: Infra) -> bool:
    # 暂停的容器 Docker 仍报告 running=1，只有网关探测能发现它不响应
    return (
        _equals(infra, _running("backend-b"), 1)
        and _equals(infra, _probe("backend-b"), 0)
        and _equals(infra, _probe("backend-a"), 1)
    )


def _no_traffic_check(infra: Infra) -> bool:
    # 从未有过请求时 infergate_requests_total 不存在，结果为空而不是 0
    return _zero_or_absent(infra, "sum(infergate_requests_total)") and _equals(
        infra, "min(infergate_backend_healthy)", 1
    )


def _recovered_check(infra: Infra) -> bool:
    happened = _equals(
        infra, f"min_over_time({_probe('backend-b')}[5m])", 0
    ) and _restarted_within_window(infra, "backend-b")
    recovered = _equals(infra, _running("backend-b"), 1)
    # 按部署约定，故障期间如果有失败请求，标准答案应是 degraded 而不是 healthy
    return happened and recovered and _users_fine(infra)


def _logs_stopped(infra: Infra) -> bool:
    # Loki 最近 1 分钟没收到任何日志：Agent 查日志会得到空结果，而指标显示流量一直在
    return _zero_or_absent(
        infra, "sum(increase(loki_distributor_lines_received_total[1m]))"
    )


def _alloy_down_check(infra: Infra) -> bool:
    return (
        _observability_down(infra, "alloy", "alloy")
        and _logs_stopped(infra)
        and _users_fine(infra)
    )


# ---- 测试集的检查 ----


def _overloaded_check(infra: Infra) -> bool:
    rejected = infra.value(
        'sum(infergate_requests_total{reason=~"rate_limit_exceeded|concurrency_limit_exceeded"})'
    )
    total = infra.value("sum(infergate_requests_total)")
    return (
        rejected is not None
        and total is not None
        and rejected / total > 0.10  # 部署约定是 5%，留出余量，避免落在阈值附近
        and _zero_or_absent(infra, f"sum(infergate_requests_total{{{SYSTEM_ERRORS}}})")
        and _equals(infra, "min(infergate_backend_healthy)", 1)
    )


def _invalid_key_check(infra: Infra) -> bool:
    # 大量 400（缺少 key）属于客户端错误：既不是系统错误，也不是限流拒绝
    return (
        _at_least(
            infra, 'sum(infergate_requests_total{reason="invalid_infergate_key"})', 30
        )
        and _zero_or_absent(
            infra,
            'sum(infergate_requests_total{outcome!="completed", reason!="invalid_infergate_key"})',
        )
        and _at_least(infra, 'sum(infergate_requests_total{outcome="completed"})', 1)
        and _equals(infra, "min(infergate_backend_healthy)", 1)
    )


def _gateway_restarted_check(infra: Infra) -> bool:
    # 网关重启后计数器从 0 开始：只要重启后的请求都成功，用户侧按约定就是 healthy
    return (
        _equals(infra, 'up{job="infergate"}', 1)
        and _equals(infra, 'min_over_time(up{job="infergate"}[5m])', 0)
        and _restarted_within_window(infra, "gateway")
        and _users_fine(infra)
    )


def _flapping_check(infra: Infra) -> bool:
    return (
        _at_least(
            infra, 'changes(container_started_at_seconds{service="backend-b"}[5m])', 2
        )
        and _equals(infra, f"min_over_time({_probe('backend-b')}[5m])", 0)
        and _equals(infra, f"min_over_time({_probe('backend-a')}[5m])", 1)
    )


def _prometheus_down_check(infra: Infra) -> bool:
    # Prometheus 停了，检查本身也查不了它：直接问 Docker
    return not infra.container_running(_container(OBS, "prometheus"))


def _loki_down_check(infra: Infra) -> bool:
    return _observability_down(infra, "loki", "loki") and _users_fine(infra)


def _jaeger_down_check(infra: Infra) -> bool:
    return _observability_down(infra, "jaeger", "jaeger") and _users_fine(infra)


def _exporter_down_check(infra: Infra) -> bool:
    # exporter 停了以后 container_* 指标也没有了，所以用 up 和 Docker 确认
    return (
        _equals(infra, 'up{job="container-exporter"}', 0)
        and not infra.container_running(_container(OBS, "container-exporter"))
        and _users_fine(infra)
    )


def _backend_and_alloy_check(infra: Infra) -> bool:
    return (
        _observability_down(infra, "alloy", "alloy")
        and _logs_stopped(infra)
        and _backend_b_down_check(infra)
        and _at_least(infra, 'sum(infergate_requests_total{outcome="completed"})', 1)
    )


def _paused_after_recovery_check(infra: Infra) -> bool:
    b_recovered = (
        _equals(infra, f"min_over_time({_probe('backend-b')}[5m])", 0)
        and _restarted_within_window(infra, "backend-b")
        and _equals(infra, _probe("backend-b"), 1)
    )
    a_paused = _equals(infra, _running("backend-a"), 1) and _equals(
        infra, _probe("backend-a"), 0
    )
    return b_recovered and a_paused


# ---- 注入 ----


def _stop(project: str, *services: str) -> Callable[[Infra], None]:
    def inject(infra: Infra) -> None:
        infra.docker("stop", *(_container(project, s) for s in services))

    return inject


def _wait_for(infra: Infra, query: str, value: float, what: str) -> None:
    seen, _ = infra.wait_until(lambda i: _equals(i, query, value), timeout=60)
    if not seen:
        raise RuntimeError(what)


def _restart_backend_b(infra: Infra) -> None:
    # 停掉 backend-b，等网关探测发现它不健康，再启动它，等它重新健康。
    # 故障要发生在 Agent 的 5 分钟窗口以内，所以停的时间不宜长。
    # 停止时打到 backend-b 的请求会卡住 30 秒后以 502 结束（实测），那就不是"没有影响用户的
    # 重启"了，所以这段时间暂停正常流量，恢复健康后再继续发
    if infra.traffic:
        infra.traffic.pause()
    try:
        infra.docker("stop", _container(APP, "backend-b"))
        _wait_for(
            infra, _probe("backend-b"), 0, "gateway never marked backend-b unhealthy"
        )
        infra.docker("start", _container(APP, "backend-b"))
        _wait_for(infra, _probe("backend-b"), 1, "backend-b never became healthy again")
    finally:
        if infra.traffic:
            infra.traffic.resume()
    # 保险：万一仍有卡住的请求，等它结束、被计数后再做生效检查（有失败就作废）
    time.sleep(IN_FLIGHT_SECONDS)


def _pause_backend_b(infra: Infra) -> None:
    # 冻结进程：内核仍会完成 TCP 握手，但请求得不到回应，模拟"接受连接但不响应"
    infra.docker("pause", _container(APP, "backend-b"))


def _burst(infra: Infra) -> Cleanup:
    # 一个客户端（同样用 demo key）每 0.1 秒发一个请求，远超令牌桶的每秒 1 个
    burst = Traffic(GATEWAY_URL, interval=0.1, key="demo", name="burst")
    burst.start()
    return burst.stop


def _no_key_flood(infra: Infra) -> Cleanup:
    flood = Traffic(GATEWAY_URL, interval=0.2, key=None, name="nokey")
    flood.start()
    return flood.stop


def _restart_gateway(infra: Infra) -> None:
    infra.docker("stop", _container(APP, "gateway"))
    _wait_for(infra, 'up{job="infergate"}', 0, "Prometheus never saw the gateway down")
    infra.docker("start", _container(APP, "gateway"))


def _flap_backend_b(infra: Infra) -> Cleanup:
    flapper = Flapper(infra, _container(APP, "backend-b"), down=20, up=25)
    flapper.start()
    return flapper.stop


def _stop_backend_b_and_alloy(infra: Infra) -> None:
    infra.docker("stop", _container(OBS, "alloy"), _container(APP, "backend-b"))


def _recover_b_then_pause_a(infra: Infra) -> None:
    _restart_backend_b(infra)
    infra.docker("pause", _container(APP, "backend-a"))


def _fault(fault_type: str, verdict: str, *components: str, status="ongoing"):
    return Expected(
        verdict=verdict,
        status=status,
        fault_type=fault_type,
        components=frozenset(components),
    )


NO_FAULT_HEALTHY = Expected(verdict="healthy", status="none", fault_type="none")

SCENARIOS: dict[str, Scenario] = {
    s.name: s
    for s in [
        # ======== 开发集 ========
        Scenario(
            name="healthy",
            expected=NO_FAULT_HEALTHY,
            check=_healthy_check,
            difficulty="L1",
            split="dev",
        ),
        Scenario(
            name="backend_b_down",
            expected=_fault("backend_down", "degraded", "backend-b"),
            check=_backend_b_down_check,
            inject=_stop(APP, "backend-b"),
            difficulty="L1",
            split="dev",
        ),
        Scenario(
            name="backends_down",
            expected=_fault("backend_down", "unhealthy", "backend-a", "backend-b"),
            check=_backends_down_check,
            inject=_stop(APP, "backend-a", "backend-b"),
            difficulty="L1",
            split="dev",
        ),
        Scenario(
            # 网关停了以后它自己的指标都是旧数据（up{job="infergate"}=0）
            name="gateway_down",
            expected=_fault("gateway_down", "unhealthy", "gateway"),
            check=_gateway_down_check,
            inject=_stop(APP, "gateway"),
            difficulty="L2",
            split="dev",
        ),
        Scenario(
            # 暂停的容器 Docker 仍报告 running=1，关键证据是网关探测为 0 与之矛盾
            name="backend_b_paused",
            expected=_fault("backend_unresponsive", "degraded", "backend-b"),
            check=_backend_b_paused_check,
            inject=_pause_backend_b,
            difficulty="L2",
            split="dev",
        ),
        Scenario(
            # 已经恢复的故障：用户侧正常（healthy），事件本身是 recovered。
            # 考察能否区分「现在」和「刚才」：窗口里留着故障的痕迹，但当前一切正常
            name="recovered_incident",
            expected=_fault("backend_down", "healthy", "backend-b", status="recovered"),
            check=_recovered_check,
            inject=_restart_backend_b,
            difficulty="L3",
            split="dev",
        ),
        Scenario(
            # 设计意图是误导信号：日志里没有完成记录，指标却显示请求一直在成功。
            # 第一次运行时 Agent 只用指标就答对了，没有查日志，陷阱没被触发：
            # 在「现在健康吗」这个问题下它更接近 L2；要求查日志的问题类型（R4）才能真正考察它
            name="alloy_down",
            expected=_fault("observability_down", "healthy", "alloy"),
            check=_alloy_down_check,
            inject=_stop(OBS, "alloy"),
            inject_at="before_traffic",
            difficulty="L2",
            split="dev",
        ),
        Scenario(
            # 部署约定要求持续有请求：5 分钟内没有任何请求本身就是异常，
            # 原因（上游断了？客户端停了？）从网关一侧看不出来，所以 fault_type 为 unknown。
            # 标注修正（11 月 14 日）：原标准答案 none/none 与部署约定矛盾，依约定改为 ongoing/unknown
            name="no_traffic",
            expected=Expected(
                verdict="unknown", status="ongoing", fault_type="unknown"
            ),
            check=_no_traffic_check,
            traffic=False,
            difficulty="L2",
            split="dev",
        ),
        # ======== 测试集 ========
        Scenario(
            # 一个客户端突发请求，触发令牌桶限流：组件都正常，按约定拒绝比例超 5% 为 degraded
            name="overloaded",
            expected=_fault("overloaded", "degraded"),
            check=_overloaded_check,
            inject=_burst,
            difficulty="L2",
            split="test",
        ),
        Scenario(
            # 大量缺少 key 的请求（400）：客户端错误，不是系统错误也不是限流，不算故障
            name="invalid_key_flood",
            expected=NO_FAULT_HEALTHY,
            check=_invalid_key_check,
            inject=_no_key_flood,
            difficulty="L2",
            split="test",
        ),
        Scenario(
            # 网关重启后恢复；网关的计数器随重启清零，故障痕迹在 up 和容器启动时间里
            name="gateway_restarted",
            expected=_fault("gateway_down", "healthy", "gateway", status="recovered"),
            check=_gateway_restarted_check,
            inject=_restart_gateway,
            check_timeout=90,
            difficulty="L3",
            split="test",
        ),
        Scenario(
            # backend-b 反复停止、启动；查询的那一刻可能恰好是好的，要看窗口内的变化
            name="backend_flapping",
            expected=_fault("backend_down", "degraded", "backend-b"),
            check=_flapping_check,
            inject=_flap_backend_b,
            check_timeout=150,
            difficulty="L3",
            split="test",
        ),
        Scenario(
            # 部署约定：Prometheus 不可用时无法判断用户侧，verdict 为 unknown
            name="prometheus_down",
            expected=_fault("observability_down", "unknown", "prometheus"),
            check=_prometheus_down_check,
            inject=_stop(OBS, "prometheus"),
            difficulty="L2",
            split="test",
        ),
        Scenario(
            name="loki_down",
            expected=_fault("observability_down", "healthy", "loki"),
            check=_loki_down_check,
            inject=_stop(OBS, "loki"),
            difficulty="L2",
            split="test",
        ),
        Scenario(
            name="jaeger_down",
            expected=_fault("observability_down", "healthy", "jaeger"),
            check=_jaeger_down_check,
            inject=_stop(OBS, "jaeger"),
            difficulty="L2",
            split="test",
        ),
        Scenario(
            # exporter 停了以后 container_* 指标都没有了，容器状态只能从别处推断
            name="exporter_down",
            expected=_fault("observability_down", "healthy", "container-exporter"),
            check=_exporter_down_check,
            inject=_stop(OBS, "container-exporter"),
            difficulty="L2",
            split="test",
        ),
        Scenario(
            # 两个故障：fault_type 只能填一个，取影响用户侧的那个；两个组件都要列出
            name="backend_and_alloy_down",
            expected=_fault("backend_down", "degraded", "backend-b", "alloy"),
            check=_backend_and_alloy_check,
            inject=_stop_backend_b_and_alloy,
            inject_at="before_traffic",
            difficulty="L3",
            split="test",
        ),
        Scenario(
            # backend-b 刚恢复，backend-a 又卡住了：当前故障是 a，b 的痕迹是干扰
            name="paused_after_recovery",
            expected=_fault("backend_unresponsive", "degraded", "backend-a"),
            check=_paused_after_recovery_check,
            inject=_recover_b_then_pause_a,
            difficulty="L3",
            split="test",
        ),
    ]
}

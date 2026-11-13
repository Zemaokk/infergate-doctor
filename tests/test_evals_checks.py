"""生效检查的逻辑：用假的 Infra（查询 → 值的表）代替真实 Prometheus。"""

from agent_learn.evals import scenarios as sc


class FakeInfra:
    def __init__(self, values: dict[str, float | None]):
        self.values = values

    def value(self, query: str) -> float | None:
        return self.values.get(query)  # 表里没有的查询 = 没有匹配的序列


HEALTHY_BACKENDS = {"min(infergate_backend_healthy)": 1}


def test_no_traffic_passes_when_counter_absent():
    # 全新环境里从未有请求：计数器不存在，结果为空，不是 0
    assert sc._no_traffic_check(FakeInfra(HEALTHY_BACKENDS))


def test_no_traffic_fails_when_requests_exist():
    infra = FakeInfra(HEALTHY_BACKENDS | {"sum(infergate_requests_total)": 3})
    assert not sc._no_traffic_check(infra)


def test_healthy_needs_completed_requests_and_no_failures():
    ok = HEALTHY_BACKENDS | {'sum(infergate_requests_total{outcome="completed"})': 40}
    assert sc._healthy_check(FakeInfra(ok))
    # 没有流量：不满足 healthy 的前提
    assert not sc._healthy_check(FakeInfra(HEALTHY_BACKENDS))
    # 有过一个失败请求：标准答案不再是 healthy
    failed = ok | {'sum(infergate_requests_total{outcome!="completed"})': 1}
    assert not sc._healthy_check(FakeInfra(failed))


def test_gateway_down_waits_until_prometheus_notices():
    stopped = {'container_running{service="gateway"}': 0}
    # 容器已停，但 Prometheus 还没再抓一次，up 仍是 1：Agent 看不到，检查不通过
    assert not sc._gateway_down_check(FakeInfra(stopped | {'up{job="infergate"}': 1}))
    assert sc._gateway_down_check(FakeInfra(stopped | {'up{job="infergate"}': 0}))


def test_backend_b_down_waits_for_gateway_probe():
    base = {
        'container_running{service="backend-b"}': 0,
        'infergate_backend_healthy{backend="backend-a"}': 1,
    }
    # 网关探测还没发现：healthy 仍是 1
    assert not sc._backend_b_down_check(
        FakeInfra(base | {'infergate_backend_healthy{backend="backend-b"}': 1})
    )
    assert sc._backend_b_down_check(
        FakeInfra(base | {'infergate_backend_healthy{backend="backend-b"}': 0})
    )


def test_every_scenario_has_a_check():
    for s in sc.SCENARIOS.values():
        assert s.check is not None
        # 默认的 lambda 永远返回 True，相当于没有检查
        assert s.check.__name__ != "<lambda>", s.name

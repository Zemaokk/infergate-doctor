"""生效检查的逻辑：用假的 Infra（查询 → 值的表）代替真实 Prometheus。"""

from infergate_doctor.evals import scenarios as sc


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


RECOVERED = {
    'min_over_time(infergate_backend_healthy{backend="backend-b"}[5m])': 0,
    'changes(container_started_at_seconds{service="backend-b"}[5m])': 1,
    "min(infergate_backend_healthy)": 1,
    'container_running{service="backend-b"}': 1,
    'sum(infergate_requests_total{outcome="completed"})': 40,
}


def test_recovered_needs_trace_of_fault_and_current_health():
    assert sc._recovered_check(FakeInfra(RECOVERED))
    # 还没恢复：当前探测仍是 0
    assert not sc._recovered_check(
        FakeInfra(RECOVERED | {"min(infergate_backend_healthy)": 0})
    )
    # 窗口里看不到故障（比如发生在 5 分钟之前）：不是 recovered 场景
    no_trace = RECOVERED | {
        'min_over_time(infergate_backend_healthy{backend="backend-b"}[5m])': 1
    }
    assert not sc._recovered_check(FakeInfra(no_trace))


def test_recovered_voids_when_users_were_affected():
    # 故障期间有失败请求时，按部署约定答案应是 degraded，与标准答案不符，作废
    failed = RECOVERED | {'sum(infergate_requests_total{outcome!="completed"})': 1}
    assert not sc._recovered_check(FakeInfra(failed))


ALLOY_DOWN = HEALTHY_BACKENDS | {
    'container_running{service="alloy"}': 0,
    'up{job="alloy"}': 0,
    'sum(infergate_requests_total{outcome="completed"})': 50,
}


def test_alloy_down_needs_logs_stopped_and_users_fine():
    assert sc._alloy_down_check(FakeInfra(ALLOY_DOWN))
    # Loki 还在收日志：误导信号不存在
    still_logging = ALLOY_DOWN | {
        "sum(increase(loki_distributor_lines_received_total[1m]))": 12
    }
    assert not sc._alloy_down_check(FakeInfra(still_logging))
    # Prometheus 还没发现 Alloy 停了
    assert not sc._alloy_down_check(FakeInfra(ALLOY_DOWN | {'up{job="alloy"}': 1}))


def test_traffic_stop_is_safe_before_start():
    from infergate_doctor.evals.infra import Traffic

    Traffic("http://127.0.0.1:1").stop()  # 不应抛出 RuntimeError


def test_splits_and_difficulty():
    dev = [s for s in sc.SCENARIOS.values() if s.split == "dev"]
    test = [s for s in sc.SCENARIOS.values() if s.split == "test"]
    assert (len(dev), len(test)) == (8, 10)
    assert {s.difficulty for s in test} == {"L2", "L3"}  # 测试集不放 L1


def test_expected_answers_fit_the_answer_sheet():
    from typing import get_args

    from infergate_doctor.tools import submit_verdict as sv

    for s in sc.SCENARIOS.values():
        e = s.expected
        assert e.verdict in get_args(sv.Verdict), s.name
        assert e.status in get_args(sv.Status), s.name
        assert e.fault_type in get_args(sv.FaultType), s.name
        assert e.components <= set(get_args(sv.Component)), s.name
        # 没有故障时不应列出组件；有故障时至少有一个，除非故障不在具体组件上
        # （overloaded）或类型未知、无法定位（unknown，如流量归零）
        if e.status == "none" or e.fault_type in ("overloaded", "unknown"):
            assert not e.components, s.name
        else:
            assert e.components, s.name


def test_overloaded_needs_rejections_well_above_threshold():
    base = {
        "sum(infergate_requests_total)": 100,
        "min(infergate_backend_healthy)": 1,
    }
    rejected = 'sum(infergate_requests_total{reason=~"rate_limit_exceeded|concurrency_limit_exceeded"})'
    assert sc._overloaded_check(FakeInfra(base | {rejected: 40}))
    # 6% 虽然超过约定的 5%，但离阈值太近，作废
    assert not sc._overloaded_check(FakeInfra(base | {rejected: 6}))
    # 出现系统错误：答案就不只是 overloaded 了
    errors = f"sum(infergate_requests_total{{{sc.SYSTEM_ERRORS}}})"
    assert not sc._overloaded_check(FakeInfra(base | {rejected: 40, errors: 1}))


def test_invalid_key_flood_allows_only_missing_key_rejections():
    base = HEALTHY_BACKENDS | {
        'sum(infergate_requests_total{reason="invalid_infergate_key"})': 200,
        'sum(infergate_requests_total{outcome="completed"})': 30,
    }
    assert sc._invalid_key_check(FakeInfra(base))
    other = 'sum(infergate_requests_total{outcome!="completed", reason!="invalid_infergate_key"})'
    assert not sc._invalid_key_check(FakeInfra(base | {other: 3}))


def test_gateway_restarted_needs_down_trace_and_current_up():
    base = HEALTHY_BACKENDS | {
        'up{job="infergate"}': 1,
        'min_over_time(up{job="infergate"}[5m])': 0,
        'changes(container_started_at_seconds{service="gateway"}[5m])': 1,
        'sum(infergate_requests_total{outcome="completed"})': 5,
    }
    assert sc._gateway_restarted_check(FakeInfra(base))
    assert not sc._gateway_restarted_check(FakeInfra(base | {'up{job="infergate"}': 0}))


def test_traffic_pause_waits_for_in_flight_and_resume_continues():
    import threading
    import time

    from infergate_doctor.evals.infra import Traffic

    tr = Traffic("http://127.0.0.1:1", interval=0.01)
    done = threading.Event()

    def hold():
        with tr._in_flight:  # 模拟一个正在进行的请求
            time.sleep(0.2)
        done.set()

    threading.Thread(target=hold).start()
    time.sleep(0.05)
    tr.pause()  # 应该等上面的"请求"结束才返回
    assert done.is_set()
    assert not tr._running.is_set()
    tr.resume()
    assert tr._running.is_set()


def test_docker_output_is_hidden_and_errors_carry_it():
    import pytest

    from infergate_doctor.evals.infra import _run_quiet

    _run_quiet(["sh", "-c", "echo noisy"])  # 成功时不打印（由 capture 吞掉）
    with pytest.raises(RuntimeError, match="boom"):
        _run_quiet(["sh", "-c", "echo boom >&2; exit 3"])

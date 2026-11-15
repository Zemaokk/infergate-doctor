"""评估用的基础设施操作：重置环境、等待就绪、发流量。

docker compose 一律用 -f <绝对路径>，不依赖当前目录（在错误的目录里执行 down -v 会删错东西）。
"""

import subprocess
import threading
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import httpx2

# 先于 Prometheus 启动的观测组件（grafana 的 depends_on 包含 prometheus，所以用 --no-deps）
OBS_BEFORE_PROMETHEUS = ("jaeger", "loki", "alloy", "grafana", "container-exporter")
OBS_WARMUP_SECONDS = 15  # 等它们的 /metrics 能响应，Prometheus 第一次抓取就成功

SNAPSHOT_QUERIES = (
    "sum by (outcome, reason) (infergate_requests_total)",
    "infergate_backend_healthy",
    "min_over_time(infergate_backend_healthy[5m])",
    'container_running{project="infergate-app"}',
    'changes(container_started_at_seconds{project="infergate-app"}[5m])',
    "up",
    "min_over_time(up[5m])",
)

# prometheus.yaml 里的抓取目标数：infergate、prometheus、alloy、loki、jaeger、grafana、container-exporter
EXPECTED_TARGETS = 7


def _run_quiet(cmd: list[str]) -> None:
    """运行 docker 命令但不打印它的输出（进度条、容器名）；失败时把输出放进异常信息里。"""
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        output = (result.stderr or result.stdout).strip()[-2000:]
        # RuntimeError：运行器会把注入失败的实例记为作废，错误信息里带上 docker 的输出
        raise RuntimeError(
            f"{' '.join(cmd)} failed (exit {result.returncode}):\n{output}"
        )


class Infra:
    def __init__(
        self, infergate_dir: Path, prometheus_url: str, http_client: httpx2.Client
    ):
        self.app_compose = infergate_dir / "compose.yaml"
        self.obs_compose = infergate_dir / "observability" / "compose.yaml"
        for f in (self.app_compose, self.obs_compose):
            if not f.is_file():
                raise FileNotFoundError(f"compose file not found: {f}")
        self.prometheus_url = prometheus_url
        self.http = http_client
        # 当前实例的正常流量；运行器在注入前设置，注入函数可以用它暂停流量
        self.traffic: Traffic | None = None

    def compose(self, compose_file: Path, *args: str) -> None:
        _run_quiet(["docker", "compose", "-f", str(compose_file), *args])

    def docker(self, *args: str) -> None:
        _run_quiet(["docker", *args])

    def container_running(self, name: str) -> bool:
        """直接问 Docker 容器是否在运行。Prometheus 本身停掉时，生效检查只能用它。"""
        out = subprocess.run(
            ["docker", "inspect", "-f", "{{.State.Running}}", name],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        return out == "true"

    def reset(self) -> None:
        """删除两个项目的容器和数据卷，再重新启动：每次运行都从同一个干净的起点开始。"""
        # 上一个场景可能暂停了容器（docker pause）；先恢复，避免 down 停不掉它
        paused = subprocess.run(
            [
                "docker",
                "ps",
                "-q",
                "--filter",
                "status=paused",
                "--filter",
                "label=com.docker.compose.project=infergate-app",
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.split()
        if paused:
            self.docker("unpause", *paused)
        self.compose(self.app_compose, "down", "-v")
        self.compose(self.obs_compose, "down", "-v")
        # 启动顺序决定监控历史是否干净：Prometheus 最先启动的话，它会抓到网关和其他组件
        # 还没起来时的 up=0，这段启动痕迹会留在 Agent 回看的 5 分钟窗口里。
        # 所以先起应用并等它就绪，再起除 Prometheus 外的观测组件，最后起 Prometheus
        self.compose(self.app_compose, "up", "-d", "--wait")
        self.compose(self.obs_compose, "up", "-d", "--no-deps", *OBS_BEFORE_PROMETHEUS)
        time.sleep(OBS_WARMUP_SECONDS)
        self.compose(self.obs_compose, "up", "-d", "--no-deps", "prometheus")

    def wait_ready(self, timeout: float = 120.0) -> None:
        """等到 Prometheus 的所有抓取目标都是 up=1。"""
        deadline = time.monotonic() + timeout
        last = "no response"
        while time.monotonic() < deadline:
            try:
                r = self.http.get(
                    f"{self.prometheus_url}/api/v1/query", params={"query": "up"}
                )
                result = r.json()["data"]["result"]
                up = sum(1 for s in result if s["value"][1] == "1")
                if up >= EXPECTED_TARGETS:
                    return
                last = f"{up}/{EXPECTED_TARGETS} targets up"
            except (httpx2.TransportError, KeyError, ValueError) as e:
                last = f"{type(e).__name__}: {e}"
            time.sleep(2)
        raise TimeoutError(f"environment not ready after {timeout}s: {last}")

    def history_is_clean(self, timeout: float = 30.0) -> bool:
        """最近 5 分钟里所有抓取目标和容器都一直正常（没有启动痕迹）。

        不干净时 Agent 回看历史会看到假的故障，这次运行要作废。
        """
        passed, _ = self.wait_until(
            lambda i: (
                i.value("min(min_over_time(up[5m]))") == 1
                and i.value("min(min_over_time(container_running[5m]))") == 1
            ),
            timeout=timeout,
        )
        return passed

    def snapshot(self) -> dict[str, list[str]]:
        """生效检查不通过时记录的诊断快照：每条查询的结果按「标签=值」列出。"""
        out: dict[str, list[str]] = {}
        for query in SNAPSHOT_QUERIES:
            try:
                r = self.http.get(
                    f"{self.prometheus_url}/api/v1/query", params={"query": query}
                )
                result = r.json()["data"]["result"]
                out[query] = [
                    ",".join(
                        f"{k}={v}" for k, v in s["metric"].items() if k != "__name__"
                    )
                    + f" {s['value'][1]}"
                    for s in result
                ]
            except (httpx2.HTTPError, KeyError, ValueError) as e:
                out[query] = [f"error: {type(e).__name__}"]
        return out

    def value(self, query: str) -> float | None:
        """执行一条 PromQL instant query，返回所有序列值之和；没有匹配的序列时返回 None。

        None 和 0 要分开：全新环境里从未出现过的计数器根本不存在，查询结果为空。
        """
        r = self.http.get(
            f"{self.prometheus_url}/api/v1/query", params={"query": query}
        )
        r.raise_for_status()
        result = r.json()["data"]["result"]
        if not result:
            return None
        return sum(float(s["value"][1]) for s in result)

    def wait_until(
        self, check: Callable[["Infra"], bool], timeout: float, interval: float = 2.0
    ) -> tuple[bool, float]:
        """反复执行 check，直到返回 True 或超时。返回 (是否通过, 等了多少秒)。"""
        started = time.monotonic()
        while True:
            try:
                if check(self):
                    return True, round(time.monotonic() - started, 1)
            except (httpx2.HTTPError, KeyError, ValueError):
                pass  # Prometheus 暂时查不到也当作"还没满足"，继续等
            if time.monotonic() - started >= timeout:
                return False, round(time.monotonic() - started, 1)
            time.sleep(interval)


class Traffic:
    """后台线程，每隔 interval 秒向网关发一个请求，流式和非流式交替；
    按「类型:状态码」记录分布（如 stream:200），供结果里对照。

    流式请求要读完整个响应体，网关才会记录完整的耗时和 outcome；
    交替发送也让 infergate_request_first_byte_seconds 有样本。"""

    def __init__(
        self,
        gateway_url: str,
        interval: float = 2.0,
        key: str | None = "demo",
        name: str = "",
    ):
        self.url = f"{gateway_url}/v1/chat/completions"
        self.interval = interval
        # key=None 表示不带 X-InferGate-Key（网关返回 400 invalid_infergate_key）
        self.headers = {"X-InferGate-Key": key} if key is not None else {}
        self.prefix = f"{name}:" if name else ""
        self.status_counts: Counter[str] = Counter()  # 状态码的分布
        self._stop = threading.Event()
        self._running = threading.Event()
        self._running.set()
        self._in_flight = threading.Lock()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        # 独立的 client：主线程的 client 在 Agent 里用，不跨线程共享
        with httpx2.Client(timeout=35.0) as client:
            stream = False
            while not self._stop.is_set():
                self._running.wait()  # 暂停期间停在这里，不发新请求
                if self._stop.is_set():
                    break
                kind = "stream" if stream else "json"
                body = {
                    "model": "mock-model",
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": stream,
                }
                with self._in_flight:  # pause() 会等这个请求结束
                    try:
                        with client.stream(
                            "POST", self.url, headers=self.headers, json=body
                        ) as r:
                            for _ in r.iter_bytes():
                                pass
                        self.status_counts[f"{self.prefix}{kind}:{r.status_code}"] += 1
                    except httpx2.TransportError as e:
                        self.status_counts[
                            f"{self.prefix}{kind}:{type(e).__name__}"
                        ] += 1
                stream = not stream
                self._stop.wait(self.interval)

    def start(self) -> None:
        self._thread.start()

    def pause(self) -> None:
        """不再发新请求，并等正在进行的请求结束后才返回。"""
        self._running.clear()
        with self._in_flight:
            pass

    def resume(self) -> None:
        self._running.set()

    def stop(self) -> None:
        self._stop.set()
        self._running.set()  # 暂停中的线程也要能退出
        if self._thread.ident is not None:  # 注入在发流量之前就失败时，线程从未启动
            self._thread.join(timeout=40)


class Flapper:
    """后台线程：反复停止、启动一个容器，模拟时好时坏（flapping）。

    stop() 结束循环并等线程退出；容器最后的状态不管，下一次运行前会被 reset 清理。
    """

    def __init__(
        self, infra: Infra, container: str, down: float = 20.0, up: float = 25.0
    ):
        self.infra = infra
        self.container = container
        self.down = down
        self.up = up
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.infra.docker("stop", self.container)
            if self._stop.wait(self.down):
                break
            self.infra.docker("start", self.container)
            self._stop.wait(self.up)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.ident is not None:
            self._thread.join(timeout=60)

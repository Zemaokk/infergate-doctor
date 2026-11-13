"""评估用的基础设施操作：重置环境、等待就绪、发流量。

docker compose 一律用 -f <绝对路径>，不依赖当前目录（在错误的目录里执行 down -v 会删错东西）。
"""

import subprocess
import threading
import time
from collections import Counter
from pathlib import Path

import httpx2

# prometheus.yaml 里的抓取目标数：infergate、prometheus、alloy、loki、jaeger、grafana、container-exporter
EXPECTED_TARGETS = 7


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

    def compose(self, compose_file: Path, *args: str) -> None:
        subprocess.run(
            ["docker", "compose", "-f", str(compose_file), *args], check=True
        )

    def docker(self, *args: str) -> None:
        subprocess.run(["docker", *args], check=True)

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
        self.compose(self.obs_compose, "up", "-d")
        self.compose(self.app_compose, "up", "-d", "--wait")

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


class Traffic:
    """后台线程，每隔 interval 秒向网关发一个请求；记录状态码分布，供结果里对照。"""

    def __init__(self, gateway_url: str, interval: float = 2.0):
        self.url = f"{gateway_url}/v1/chat/completions"
        self.interval = interval
        self.status_counts: Counter[str] = Counter()  # 状态码的分布
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        # 独立的 client：主线程的 client 在 Agent 里用，不跨线程共享
        with httpx2.Client(timeout=35.0) as client:
            while not self._stop.is_set():
                try:
                    r = client.post(
                        self.url,
                        headers={"X-InferGate-Key": "demo"},
                        json={
                            "model": "mock-model",
                            "messages": [{"role": "user", "content": "hello"}],
                        },
                    )
                    self.status_counts[str(r.status_code)] += 1
                except httpx2.TransportError as e:
                    self.status_counts[type(e).__name__] += 1
                self._stop.wait(self.interval)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=40)

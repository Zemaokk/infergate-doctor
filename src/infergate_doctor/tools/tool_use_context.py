from dataclasses import dataclass

import httpx2


@dataclass(frozen=True)
class ToolUseContext:
    """harness 注入给工具的外部依赖。

    工具只从这里拿外部资源，不读全局变量或环境变量；测试时传一个只含所需依赖的实例即可。
    """

    http_client: httpx2.Client | None = None
    prometheus_url: str | None = None
    jaeger_url: str | None = None
    loki_url: str | None = None

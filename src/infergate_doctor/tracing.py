import json
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Literal


@dataclass
class Span:
    trace_id: str
    span_id: str
    parent_id: str | None

    name: str
    start: float
    end: float | None = None
    duration: float | None = None

    # span 的 attributes
    # agent.run   根节点             attributes: model, maxsteps, result_status, actual_step_count
    # step        parent: agent.run attributes: index（第几步，从 1 开始）
    # llm.chat:   parent: step      attributes: model, finish_reason, prompt_tokens, completion_tokens, tool_calls_num
    # tool.<name> parent: step      attributes: tool_call_id, arguments, is_error, (error)
    attributes: dict = field(default_factory=dict)

    status: Literal["UNSET", "OK", "ERROR"] = "UNSET"  # UNSET: 没有消息就是好消息


class Tracer:
    def __init__(self):
        self.trace_id = uuid.uuid4().hex
        self.spans: list[Span] = []

    @contextmanager
    def span(
        self, name: str, parent: Span | None = None, attributes: dict | None = None
    ):
        s = Span(
            trace_id=self.trace_id,
            span_id=uuid.uuid4().hex,
            parent_id=parent.span_id if parent else None,
            name=name,
            start=time.time(),
        )
        s.attributes.update(attributes or {})
        self.spans.append(s)

        # 记录精确的开始时间
        start_acc_time = time.perf_counter()

        try:
            yield s
        # 捕获异常
        except Exception as e:
            s.attributes["error"] = f"{type(e).__name__}: {e}"
            s.status = "ERROR"
            raise  # 原样向上抛出
        finally:
            s.end = time.time()

            # 记录精确的结束时间
            end_acc_time = time.perf_counter()
            s.duration = end_acc_time - start_acc_time

    def to_json(self):
        return json.dumps(
            [asdict(s) for s in self.spans], ensure_ascii=False, indent=2, default=str
        )


def trace_filename(trace: Tracer) -> str:
    return f"{time.strftime('%Y%m%d-%H%M%S')}_{trace.trace_id[:8]}"

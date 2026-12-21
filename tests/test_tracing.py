import re

import pytest

import infergate_doctor.tracing as tracing
from infergate_doctor.tracing import Tracer, trace_filename


def test_parent_child_span():
    t = Tracer()

    with t.span(name="span_p") as s_p, t.span(name="span_c", parent=s_p) as s_c:
        pass

    assert s_p.parent_id is None
    assert s_p.trace_id == s_c.trace_id
    assert s_c.parent_id == s_p.span_id
    assert s_p.start <= s_c.start <= s_c.end <= s_p.end
    assert s_c.duration is not None and s_c.duration <= s_p.duration


def test_error_raise():
    t = Tracer()
    with pytest.raises(KeyError), t.span(name="span") as s:
        raise KeyError

    assert s.status == "ERROR"
    assert s.end is not None
    assert "KeyError" in s.attributes["error"]


def test_manual_set_error():
    t = Tracer()
    with t.span(name="span") as s:
        s.status = "ERROR"
    assert s.status == "ERROR"


# ---------- trace 文件名 ----------


def test_trace_filename_format():
    t = Tracer()
    with t.span(name="agent.run"):
        pass
    name = trace_filename(t)
    # 时间在前：按文件名排序 = 按时间排序；后缀是 trace_id 前 8 位，便于和日志对照
    assert re.fullmatch(r"\d{8}-\d{6}_[0-9a-f]{8}", name)
    assert name.endswith("_" + t.trace_id[:8])


def test_trace_filename_with_fixed_time(monkeypatch):
    monkeypatch.setattr(tracing.time, "strftime", lambda fmt: "20261106-153012")
    t = Tracer()
    assert trace_filename(t) == f"20261106-153012_{t.trace_id[:8]}"


def test_trace_filename_without_spans():
    """run_agent 一开始就抛异常时 spans 为空，文件名也必须能生成，否则 trace 写不出来。"""
    t = Tracer()
    assert t.spans == []
    assert re.fullmatch(r"\d{8}-\d{6}_[0-9a-f]{8}", trace_filename(t))

import pytest

from agent_learn.tracing import Tracer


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

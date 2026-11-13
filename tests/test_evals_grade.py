from agent_learn.evals.runner import grade, summarize
from agent_learn.evals.scenarios import Expected

EXP = Expected(
    verdict="degraded", fault_type="backend_down", components=frozenset({"backend-b"})
)


def sub(**kw):
    return {
        "verdict": "degraded",
        "fault_type": "backend_down",
        "components": ["backend-b"],
        "cause": "x",
    } | kw


def test_all_fields_match():
    g = grade(sub(), EXP)
    assert g == {
        "submitted": True,
        "verdict": True,
        "fault_type": True,
        "components": True,
        "all_correct": True,
    }


def test_each_field_is_graded_separately():
    g = grade(sub(fault_type="backend_unresponsive"), EXP)
    assert g["verdict"] and g["components"]
    assert not g["fault_type"] and not g["all_correct"]


def test_components_compare_as_sets():
    exp = Expected("unhealthy", "backend_down", frozenset({"backend-a", "backend-b"}))
    assert grade(sub(verdict="unhealthy", components=["backend-b", "backend-a"]), exp)[
        "components"
    ]
    assert not grade(sub(verdict="unhealthy", components=["backend-b"]), exp)[
        "components"
    ]


def test_missing_submission_fails_everything():
    g = grade(None, EXP)
    assert g["submitted"] is False and g["all_correct"] is False


def test_summary_pass_k_needs_every_run_correct():
    ok = {
        "scenario": "s",
        "grade": grade(sub(), EXP),
        "steps": 3,
        "prompt_tokens": 100,
        "completion_tokens": 10,
    }
    bad = ok | {"grade": grade(sub(verdict="healthy"), EXP)}
    row = summarize([ok, ok, bad]).splitlines()[1].split()
    assert row[:7] == ["s", "3", "2/3", "3/3", "3/3", "2/3", "no"]

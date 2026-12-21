from infergate_doctor.evals.runner import grade, summarize
from infergate_doctor.evals.scenarios import Expected

EXP = Expected(
    verdict="degraded",
    status="ongoing",
    fault_type="backend_down",
    components=frozenset({"backend-b"}),
)
BOTH = Expected(
    verdict="unhealthy",
    status="ongoing",
    fault_type="backend_down",
    components=frozenset({"backend-a", "backend-b"}),
)
NONE = Expected(verdict="healthy", status="none", fault_type="none")


def sub(**kw):
    return {
        "verdict": "degraded",
        "status": "ongoing",
        "fault_type": "backend_down",
        "components": ["backend-b"],
        "cause": "x",
    } | kw


def test_all_fields_match():
    g = grade(sub(), EXP)
    assert g == {
        "submitted": True,
        "verdict": True,
        "status": True,
        "fault_type": True,
        "top1": True,
        "top3": True,
        "all_correct": True,
    }


def test_each_field_is_graded_separately():
    g = grade(sub(status="recovered"), EXP)
    assert g["verdict"] and g["fault_type"] and g["top3"]
    assert not g["status"] and not g["all_correct"]


def test_ranked_components_top1_and_top3():
    # 真实组件排在第二位：top3 命中，top1 不命中，严格正确仍成立
    g = grade(sub(components=["gateway", "backend-b"]), EXP)
    assert g["top3"] and not g["top1"] and g["all_correct"]
    # 排在第四位：超出前 3 个，都不命中
    g = grade(sub(components=["gateway", "backend-a", "loki", "backend-b"]), EXP)
    assert not g["top3"] and not g["top1"]


def test_multi_component_fault_needs_all_in_top3():
    assert grade(sub(verdict="unhealthy", components=["backend-b", "backend-a"]), BOTH)[
        "top3"
    ]
    g = grade(sub(verdict="unhealthy", components=["backend-b"]), BOTH)
    assert not g["top3"] and not g["top1"]


def test_no_fault_expects_empty_components():
    ok = sub(verdict="healthy", status="none", fault_type="none", components=[])
    assert grade(ok, NONE)["all_correct"]
    assert not grade(ok | {"components": ["backend-b"]}, NONE)["top3"]


def test_missing_submission_fails_everything():
    g = grade(None, EXP)
    assert g["submitted"] is False and g["all_correct"] is False and g["top1"] is False


def test_summary_pass_k_needs_every_run_correct():
    ok = {
        "config": "baseline",
        "scenario": "s",
        "status": "completed",
        "grade": grade(sub(), EXP),
        "steps": 3,
        "prompt_tokens": 100,
        "completion_tokens": 10,
    }
    bad = ok | {"grade": grade(sub(verdict="healthy"), EXP)}
    row = summarize([ok, ok, bad]).splitlines()[1].split()
    # config scenario runs verdict status fault_type top1 top3 all pass^k void
    assert row[:11] == [
        "baseline",
        "s",
        "3",
        "2/3",
        "3/3",
        "3/3",
        "3/3",
        "3/3",
        "2/3",
        "no",
        "0",
    ]


def test_void_runs_are_excluded_from_scores():
    ok = {
        "config": "baseline",
        "scenario": "s",
        "status": "completed",
        "grade": grade(sub(), EXP),
        "steps": 3,
        "prompt_tokens": 100,
        "completion_tokens": 10,
    }
    void = {"config": "baseline", "scenario": "s", "status": "void"}
    row = summarize([ok, void]).splitlines()[1].split()
    assert row[2] == "1" and row[8] == "1/1" and row[10] == "1"
    assert "all 1 runs void" in summarize([void])


def test_summary_groups_by_config():
    base = {
        "scenario": "s",
        "status": "completed",
        "steps": 3,
        "prompt_tokens": 100,
        "completion_tokens": 10,
    }
    a = base | {"config": "a", "grade": grade(sub(), EXP)}
    b = base | {"config": "b", "grade": grade(sub(verdict="healthy"), EXP)}
    rows = [line.split() for line in summarize([a, b]).splitlines()[1:]]
    assert [(r[0], r[8]) for r in rows] == [("a", "1/1"), ("b", "0/1")]


def test_progress_line():
    from infergate_doctor.evals.runner import progress_line

    assert "0/4" in progress_line(0, 4, 0) and "--:--" in progress_line(0, 4, 0)
    line = progress_line(1, 4, 600)  # 1 个实例用了 10 分钟，还剩 3 个
    assert "1/4" in line and "剩余约 00:30:00" in line
    assert line.count("█") + line.count("░") == 30

import pytest

import infergate_doctor.tools
from infergate_doctor.evals.configs import CONFIGS, AgentConfig
from infergate_doctor.evals.runner import select_scenarios
from infergate_doctor.evals.scenarios import SCENARIOS
from infergate_doctor.prompts import SYSTEM_PROMPT


def test_instructions_are_appended_after_the_fixed_prompt():
    c = AgentConfig(name="x", instructions="先查错误率。")
    # 固定部分（交卷规则、部署约定）原样保留在最前面，配置只能追加
    assert c.system_prompt().startswith(SYSTEM_PROMPT)
    assert c.system_prompt().endswith("先查错误率。")
    assert AgentConfig(name="y").system_prompt() == SYSTEM_PROMPT


def test_tools_subset_and_unknown_tool():
    assert AgentConfig(name="all").registry() is infergate_doctor.tools.REGISTRY
    sub = AgentConfig(name="s", tools=("query_prometheus", "submit_verdict")).registry()
    assert list(sub) == ["query_prometheus", "submit_verdict"]
    with pytest.raises(ValueError, match="unknown tools"):
        AgentConfig(name="bad", tools=("no_such_tool",)).registry()


def test_baseline_exists_and_uses_everything():
    b = CONFIGS["baseline"]
    assert b.model is None and b.instructions == "" and b.tools is None


def test_select_scenarios_by_split_and_name():
    dev = select_scenarios(None, "dev")
    assert dev and all(s.split == "dev" for s in dev)
    assert select_scenarios(None, "all") == list(SCENARIOS.values())
    assert [s.name for s in select_scenarios(["healthy"], "test")] == ["healthy"]


def test_principles_do_not_leak_test_set_knowledge():
    from infergate_doctor.evals.configs import PRINCIPLES_V1, PRINCIPLES_V2

    # 原则只能从开发集总结：不能出现测试集场景的名字
    test_names = [s.name for s in SCENARIOS.values() if s.split == "test"]
    for name in test_names:
        assert name not in PRINCIPLES_V1
        assert name not in PRINCIPLES_V2
    assert PRINCIPLES_V2 != PRINCIPLES_V1  # replace 确实生效了
    assert "verdict 只按用户现在得到的服务" in PRINCIPLES_V2
    c = CONFIGS["principles"]
    assert c.system_prompt().startswith(SYSTEM_PROMPT)
    assert c.model is None and c.tools is None  # 只改指令这一个变量

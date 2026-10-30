import inspect

import agent_learn.tools


def test_consistency():
    registry = agent_learn.tools.REGISTRY
    for tool in registry.values():
        assert (
            tool.parameters["properties"].keys()
            == inspect.signature(tool.fn).parameters.keys()
        )
        assert set(tool.parameters.get("required", [])) == {
            param_name
            for param_name in inspect.signature(tool.fn).parameters
            if inspect.signature(tool.fn).parameters[param_name].default
            is inspect.Parameter.empty
        }

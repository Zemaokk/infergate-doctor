from agent_learn.tools.calculator import CALCULATOR
from agent_learn.tools.get_current_time import CURRENT_TIME

REGISTRY = {t.name: t for t in [CALCULATOR, CURRENT_TIME]}

from agent_learn.tools.calculator import CALCULATOR
from agent_learn.tools.get_current_time import CURRENT_TIME
from agent_learn.tools.query_logs import QUERY_LOGS
from agent_learn.tools.query_prometheus import QUERY_PROMETHEUS
from agent_learn.tools.query_trace import QUERY_TRACE
from agent_learn.tools.submit_verdict import SUBMIT_VERDICT

REGISTRY = {
    t.name: t
    for t in [
        CALCULATOR,
        CURRENT_TIME,
        QUERY_PROMETHEUS,
        QUERY_TRACE,
        QUERY_LOGS,
        SUBMIT_VERDICT,
    ]
}

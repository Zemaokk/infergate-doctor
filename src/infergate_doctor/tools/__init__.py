from infergate_doctor.tools.calculator import CALCULATOR
from infergate_doctor.tools.get_current_time import CURRENT_TIME
from infergate_doctor.tools.query_logs import QUERY_LOGS
from infergate_doctor.tools.query_prometheus import QUERY_PROMETHEUS
from infergate_doctor.tools.query_trace import QUERY_TRACE
from infergate_doctor.tools.submit_verdict import SUBMIT_VERDICT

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

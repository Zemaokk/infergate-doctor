from datetime import datetime
from zoneinfo import ZoneInfo

from agent_learn.tools.base import Tool


def get_current_time(time_zone: str) -> str:
    tz = ZoneInfo(time_zone)
    return f"result is {datetime.now(tz=tz)}"


CURRENT_TIME = Tool(
    name="get_current_time",
    description="查询当前时间",
    parameters={
        "type": "object",
        "properties": {
            "time_zone": {
                "type": "string",
                "description": "IANA 时区名，如 Asia/Shanghai",
            }
        },
        "required": ["time_zone"],
    },
    fn=get_current_time,
)

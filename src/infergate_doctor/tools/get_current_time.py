from datetime import datetime
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field

from infergate_doctor.tools.base import Tool
from infergate_doctor.tools.tool_use_context import ToolUseContext


class CurrentTimeInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    time_zone: str = Field(description="IANA 时区名", examples=["Asia/Shanghai"])


def get_current_time(params: CurrentTimeInput, context: ToolUseContext) -> str:
    tz = ZoneInfo(params.time_zone)
    return f"result is {datetime.now(tz=tz)}"


CURRENT_TIME = Tool(
    name="get_current_time",
    description="查询当前时间",
    input_schema=CurrentTimeInput,
    fn=get_current_time,
)

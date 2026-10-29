from datetime import datetime
from zoneinfo import ZoneInfo


def get_current_time(time_zone: str) -> str:
    tz = ZoneInfo(time_zone)
    return f"result is {datetime.now(tz=tz)}"

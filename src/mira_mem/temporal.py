"""Calendar bounds preserve stated year/month/day precision."""
import re
import calendar
from datetime import date


def date_bounds(value):
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}(?:-\d{2}){0,2}", value):
        raise ValueError("Invalid temporal date")
    fields = [int(x) for x in value.split("-")]
    year = fields[0]
    if len(fields) == 1:
        return date(year, 1, 1).isoformat(), date(year, 12, 31).isoformat()
    month = fields[1]
    if len(fields) == 2:
        return date(year, month, 1).isoformat(), date(year, month, calendar.monthrange(year, month)[1]).isoformat()
    actual = date(*fields).isoformat()
    return actual, actual


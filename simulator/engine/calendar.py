"""Calendar time for the engine.

SimPy time is float MINUTES since `Calendar.origin` (an aware datetime, the
start of the warm-up). Every agent sees that instant in its own time zone:
schedule modes, the 7x24 weekly check-in baseline, weekends and holidays are
all evaluated in local time.

Schedule modes (docs/architecture.md Part 0, behavior model):
  working     inside working hours on a working day
  off_hours   awake, outside working hours (evenings, weekends, holidays)
  unavailable asleep, or inside an unavailable period (vacation, travel)
Each mode has a FINITE action threshold (see simulator/engine/priority.py):
a high enough priority clears any of them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

MODES = ("working", "off_hours", "unavailable")


class Calendar:
    def __init__(self, origin: datetime, holidays: tuple[date, ...] | list[date] = (), tz: str = "UTC") -> None:
        if origin.tzinfo is None:
            origin = origin.replace(tzinfo=ZoneInfo(tz))
        self.origin = origin
        self.tz = tz
        self.holidays = set(holidays)
        self._zones: dict[str, ZoneInfo] = {}

    def zone(self, tz: str | None) -> ZoneInfo:
        tz = tz or self.tz
        if tz not in self._zones:
            self._zones[tz] = ZoneInfo(tz)
        return self._zones[tz]

    def minutes(self, dt: datetime) -> float:
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=self.zone(None))
        return (dt - self.origin).total_seconds() / 60.0

    def dt(self, t: float) -> datetime:
        return self.origin + timedelta(minutes=t)

    def local(self, t: float, tz: str | None = None) -> datetime:
        return self.dt(t).astimezone(self.zone(tz))

    def describe(self, t: float, tz: str | None = None) -> str:
        d = self.local(t, tz)
        return d.strftime("%a %b %d at %I:%M %p").replace(" 0", " ")

    def is_workday(self, d: date, work_days: tuple[int, ...]) -> bool:
        return d.weekday() in work_days and d not in self.holidays

    def parse(self, value, tz: str | None = None) -> float:
        """Minutes for a YAML/ISO datetime or date (local midnight), in tz."""
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, datetime):
            dt = value
        elif isinstance(value, date):
            dt = datetime(value.year, value.month, value.day)
        else:
            dt = datetime.fromisoformat(str(value))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=self.zone(tz))
        return self.minutes(dt)


def _hours(spec: str) -> tuple[float, float]:
    a, b = spec.split("-")
    def h(x: str) -> float:
        hh, mm = (x.strip().split(":") + ["0"])[:2]
        return int(hh) + int(mm) / 60.0
    return h(a), h(b)


@dataclass
class Schedule:
    """Working hours, sleep, and unavailable periods, in the agent's own
    time zone. Hours are floats (8.5 = 08:30); sleep may wrap midnight."""

    tz: str = "UTC"
    work_days: tuple[int, ...] = (0, 1, 2, 3, 4)
    work_start: float = 8.5
    work_end: float = 17.5
    sleep_start: float = 23.0
    sleep_end: float = 6.5
    unavailable: list[tuple[float, float, str]] = field(default_factory=list)  # (from, to) minutes, reason

    @classmethod
    def from_spec(cls, tz: str, work: str = "08:30-17:30", sleep: str = "23:00-06:30",
                  days: tuple[int, ...] = (0, 1, 2, 3, 4)) -> "Schedule":
        ws, we = _hours(work)
        ss, se = _hours(sleep)
        return cls(tz=tz, work_days=tuple(days), work_start=ws, work_end=we, sleep_start=ss, sleep_end=se)

    def asleep(self, hour: float) -> bool:
        if self.sleep_start > self.sleep_end:
            return hour >= self.sleep_start or hour < self.sleep_end
        return self.sleep_start <= hour < self.sleep_end

    def unavailable_reason(self, t: float) -> str | None:
        for a, b, why in self.unavailable:
            if a <= t < b:
                return why
        return None

    def mode(self, cal: Calendar, t: float) -> str:
        d = cal.local(t, self.tz)
        hour = d.hour + d.minute / 60.0
        if self.unavailable_reason(t) is not None or self.asleep(hour):
            return "unavailable"
        if cal.is_workday(d.date(), self.work_days) and self.work_start <= hour < self.work_end:
            return "working"
        return "off_hours"


# Check-in intensity per hour by mode (check-ins per hour). Author prior,
# to be replaced by rates fitted on corpus timestamps (Miao et al. 2026).
BASE_RATES = {"working": 1.4, "off_hours": 0.3, "unavailable": 0.03}


@dataclass
class WeeklyBaseline:
    """A 7x24 table of check-in rates (per hour) in local time, derived from
    a schedule and scaled by responsiveness; overridable cell by cell."""

    rates: list[list[float]]

    @classmethod
    def from_schedule(cls, s: Schedule, scale: float = 1.0, base: dict | None = None) -> "WeeklyBaseline":
        base = base or BASE_RATES
        rates = []
        for wd in range(7):
            row = []
            for h in range(24):
                hour = h + 0.5
                if s.asleep(hour):
                    m = "unavailable"
                elif wd in s.work_days and s.work_start <= hour < s.work_end:
                    m = "working"
                else:
                    m = "off_hours"
                row.append(base[m] * scale)
            rates.append(row)
        return cls(rates)

    def rate(self, local_dt: datetime) -> float:
        return self.rates[local_dt.weekday()][local_dt.hour]

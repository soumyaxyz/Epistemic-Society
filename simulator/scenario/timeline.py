"""World conditions and imported timelines (engine v14, `world_conditions`).

The world exists independently of communication. A scenario names timeline files (prepare_timeline.py) under
`timeline_files:`; each holds dated public series (weather at the place, market prices) with their sources, and
optionally dated public events with sources. The loader:

  - stores every series in W(t) (sim.world.conditions[series_id][date] = value): the conditions of the world;
  - turns anomalies of a series into dated public events, released by the thin global GameMaster through the
    existing visibility and observation rules (news channel, scope and places). An anomaly is measured against
    the series' own record in the preceding window (no outside target);
  - adds the file's own events as they are.

Anomaly rules [E3, author priors; no tuning to any corpus]
  market    the day's change is an anomaly when |z| >= MARKET_Z, z = the change in percent standardized over the
            previous MARKET_WINDOW observations; released at 17:00 local (a settled daily price); severity
            0.3 + 0.1 per unit of |z| above the bar, at most 0.7
  heat      the daily high is >= HEAT_Z standard deviations above the previous WEATHER_WINDOW days and >= HEAT_MIN_C
  cold      the daily low is >= COLD_Z standard deviations below the previous WEATHER_WINDOW days and <= COLD_MAX_C
  rain      daily precipitation >= RAIN_MM; severity rises with the amount
  snow      daily snowfall >= SNOW_MM
  weather events are released at 06:00 local that day (people at the place perceive it; forecasts precede it)

Each generated event keeps the source of its series (provenance into the answer key). The scenario maps series to
topics (`topics:` per file entry) so that people whose concerns overlap are the ones the news is close to.
"""

from __future__ import annotations

import math
from datetime import date
from pathlib import Path

import yaml

MARKET_Z = 2.5
MARKET_WINDOW = 60
WEATHER_WINDOW = 30
HEAT_Z, HEAT_MIN_C = 2.0, 30.0
COLD_Z, COLD_MAX_C = 2.0, 5.0
RAIN_MM = 50.0
SNOW_MM = 25.0


def _z(x: float, hist: list[float]) -> float | None:
    if len(hist) < 10:
        return None
    m = sum(hist) / len(hist)
    sd = math.sqrt(sum((h - m) ** 2 for h in hist) / (len(hist) - 1))
    return None if sd <= 1e-9 else (x - m) / sd


def _clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _f(v: float) -> str:
    return f"{v:.0f}" if abs(v) >= 10 else f"{v:.1f}"


def market_events(s: dict, lo: str, hi: str, topics) -> list[dict]:
    days = sorted(s["values"])
    vals = [s["values"][d] for d in days]
    chg = [None] + [100.0 * (vals[i] - vals[i - 1]) / vals[i - 1] if vals[i - 1] else None for i in range(1, len(vals))]
    out = []
    for i, d in enumerate(days):
        if not (lo <= d <= hi) or chg[i] is None:
            continue
        hist = [c for c in chg[max(1, i - MARKET_WINDOW):i] if c is not None]
        z = _z(chg[i], hist)
        if z is None or abs(z) < MARKET_Z:
            continue
        up = chg[i] > 0
        text = (f"{s['label']} {'rose' if up else 'fell'} {abs(chg[i]):.0f}% on the day to "
                f"{vals[i]:.2f} {s.get('unit', '')}".strip())
        out.append({"id": f"ev-{s['id']}-{d}", "series": s["id"], "at": f"{d}T17:00", "category": "market", "channel": "news",
                    "scope": "nation", "severity": round(_clip(0.3 + 0.1 * (abs(z) - MARKET_Z), 0.3, 0.7), 2),
                    "topics": list(topics), "claims": [{"id": f"W-{s['id']}-{d}".upper(), "content": text}],
                    "source": dict(s["source"], value=vals[i], change_pct=round(chg[i], 2), z=round(z, 2))})
    return out


def weather_events(series: dict[str, dict], place: str, lo: str, hi: str, topics) -> list[dict]:
    out = []
    tmax, tmin = series.get("weather_tmax_c"), series.get("weather_tmin_c")
    prcp, snow = series.get("weather_prcp_mm"), series.get("weather_snow_mm")

    def window(s, d):
        days = sorted(k for k in s["values"] if k < d)[-WEATHER_WINDOW:]
        return [s["values"][k] for k in days]

    def ev(kind, d, text, sev, s, **extra):
        out.append({"id": f"ev-weather-{kind}-{d}", "series": s["id"], "at": f"{d}T06:00", "category": "weather", "channel": "news",
                    # the place as given ("Houston, TX") and its city name, which is how profiles name a city
                    "scope": "city", "places": list(dict.fromkeys([place, place.split(",")[0].strip()])),
                    "severity": round(sev, 2), "topics": list(topics),
                    "claims": [{"id": f"W-WEATHER-{kind}-{d}".upper(), "content": text}],
                    "source": dict(s["source"], **extra)})

    for s, kind in ((tmax, "heat"), (tmin, "cold")):
        if not s:
            continue
        for d, v in sorted(s["values"].items()):
            if not (lo <= d <= hi):
                continue
            z = _z(v, window(s, d))
            if z is None:
                continue
            if kind == "heat" and z >= HEAT_Z and v >= HEAT_MIN_C:
                ev("heat", d, f"Unusual heat in {place}: a high of {_f(v)} C ({_f(v * 9 / 5 + 32)} F)",
                   _clip(0.3 + 0.1 * (z - HEAT_Z), 0.3, 0.6), s, value=v, z=round(z, 2))
            if kind == "cold" and z <= -COLD_Z and v <= COLD_MAX_C:
                ev("cold", d, f"Cold snap in {place}: a low of {_f(v)} C ({_f(v * 9 / 5 + 32)} F)",
                   _clip(0.3 + 0.1 * (-z - COLD_Z), 0.3, 0.6), s, value=v, z=round(z, 2))
    if prcp:
        for d, v in sorted(prcp["values"].items()):
            if lo <= d <= hi and v >= RAIN_MM:
                ev("rain", d, f"Heavy rain in {place}: {_f(v)} mm ({v / 25.4:.1f} in) in a day",
                   _clip(0.4 + 0.1 * (v - RAIN_MM) / 25.0, 0.4, 0.8), prcp, value=v)
    if snow:
        for d, v in sorted(snow["values"].items()):
            if lo <= d <= hi and v >= SNOW_MM:
                ev("snow", d, f"Snow in {place}: {_f(v / 10)} cm ({v / 25.4:.1f} in) fell in a day",
                   _clip(0.5 + 0.1 * (v - SNOW_MM) / 50.0, 0.5, 0.8), snow, value=v)
    return out


def load_files(spec: dict, base: Path, lo: str, hi: str) -> tuple[list[dict], dict]:
    """(events, conditions) from the scenario's timeline_files, for dates lo..hi (ISO)."""
    events, conditions = [], {}
    for entry in spec.get("timeline_files") or []:
        if isinstance(entry, str):
            entry = {"path": entry}
        p = Path(entry["path"])
        if not p.is_absolute():
            p = base / p
        doc = yaml.safe_load(p.read_text(encoding="utf-8"))
        tmap = entry.get("topics") or {}
        series = {s["id"]: s for s in doc.get("series") or []}
        for sid, s in series.items():
            kind = s.get("kind") or ("weather" if sid.startswith("weather_") else "market")
            conditions[sid] = {"label": s.get("label"), "unit": s.get("unit"), "kind": kind,
                               "place": s.get("place") or (doc.get("place") if kind == "weather" else None),
                               "topics": list(tmap.get(sid if kind == "market" else "weather", [])),
                               "source": s.get("source"), "values": dict(s["values"])}
            if s.get("kind") == "market":
                events += market_events(s, lo, hi, tmap.get(sid, ["market_data"]))
        if any(k.startswith("weather_") for k in series):
            events += weather_events(series, doc.get("place", ""), lo, hi, tmap.get("weather", ["weather"]))
        for e in doc.get("events") or []:
            if lo <= str(e["at"])[:10] <= hi:
                events.append(dict(e))
    events.sort(key=lambda e: (str(e["at"]), e["id"]))
    return events, conditions


def iso(d) -> str:
    return d.isoformat() if isinstance(d, date) else str(d)[:10]

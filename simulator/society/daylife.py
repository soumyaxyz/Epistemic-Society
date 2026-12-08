"""A person's day from its causes (engine v1.0, behavior `causal_day`).

Each person's weekly rhythm is built from sleep, work and habit, with parameters taken from evidence about human
schedules, never from the Enron timing distribution (Enron only assesses the result, Figure 4):

  sleep     workday mid-sleep ~ Normal(MSW), sleep duration ~ Normal(SLEEP_H); free days later by the free-day
            delay (chronotype; MCTQ population data). On workdays an alarm caps the wake time at the work start
            minus the morning (getting ready and commuting); bedtime follows the chronotype.
  work      start ~ Normal(START_H + organization start_h), length ~ Normal(WORK_LEN_H), lunch ~ Normal(LUNCH_H)
            for LUNCH_MIN; derived from the ATUS share of managers, business and financial workers at work by
            hour (the morning rise gives the start, the afternoon fall the end).
  weekend   each weekend day the person works with probability p_weekend (Beta around ATUS's share of
            managers working on an average weekend day, times the organization's weekend setting), for
            WEEKEND_H hours inside their free-day waking hours.
  style     working-time habit: conventional (no work outside the working day: pending work waits), flexible
            (occasional evening or weekend sessions) or engaged (frequent ones), in the shares and weekly hours
            BLS reports for management and professional workers taking work home (2004); the organization's
            offhours setting scales the odds of the non-conventional styles. Sessions are drawn per day.
  checking  looking at work mail outside work while awake: frequent / occasional / rare / never, in the
            proportions surveys report for the world's era (Pew 2002, Gallup 2017). Checking is access, not work:
            what a person reads off duty is acquired, and acting on it waits for work (life.py, working_time).

The result, in the engine's existing formats:
  activity       (life.Activity) the working level per hour of the week: 1 at work, 0 awake off work,
                 ASLEEP_LEVEL asleep, plus the evening and weekend sessions the engine draws per day; no
                 personal shift on top (the shift is in the day).
  weekly_rates   check-in rates: work_rate at work, the checking habit's share of it while awake off work.
  weekly_shape   (low fidelity) the expected working level including sessions, as a send-time distribution.

Every constant carries its source and evidence level (E2: derived from published data; E3: stated assumption).
"""

from __future__ import annotations

import hashlib
import math

import numpy as np

# ---- sleep (chronotype) -------------------------------------------------------------------------------
MSW = (2.91, 0.83)        # workday mid-sleep, hours after midnight, mean and sd [E2: Estonian adults N=681, MCTQ;
                          # Druiven/Kantermann-style panel, Kühnle et al. 2021 J Biol Rhythms, PMC8056704]
FREE_DELAY = (0.87, 0.6)  # free-day mid-sleep later than workday: mean MSF 3.78 - MSW 2.91 [E2 same study]; sd [E3]
SLEEP_H = (7.0, 0.7)      # workday sleep duration [E3: MCTQ populations report about 7 h on workdays]
FREE_EXTRA_H = 0.7        # longer sleep on free days (sleep-debt recovery) [E3]
MORNING_H = 1.0           # getting ready + commute before work starts [E3; ATUS commute about 25 min each way]
# ---- work (ATUS 2005-09 Table A-4, management, business and financial operations) ----------------------
START_H = (7.5, 1.0)      # start: share at work 6/7/8/9 AM = 8.2/23.3/51.8/71.7 of a 76% plateau [E2]
WORK_LEN_H = (9.6, 1.1)   # start to end incl. lunch: afternoon fall 4/5/6/7 PM = 64/41/21/13 [E2]
# Lunch from the ATUS 2005-09 Table A-4 management snapshots around noon (11 AM 76.2, 12 PM 54.6, 1 PM 62.1, 2 PM 72.4;
# the baseline interpolated between 11 AM and 2 PM): the dip is 0.271 of the baseline at 12 PM and 0.156 at 1 PM.
# A break of LUNCH_MIN starting ~ Normal(m, 0.6) away from work with P_LUNCH gives dips P x [Phi((12 - m)/0.6) -
# Phi((11.25 - m)/0.6)] and P x [Phi((13 - m)/0.6) - Phi((12.25 - m)/0.6)]; their ratio 0.58 gives m = 11.9 and the
# 12 PM dip P = 0.63 [E2 derived; the spread 0.6 h and the length are E3]
LUNCH_H = (11.9, 0.6)     # start of the lunch break
LUNCH_MIN = 45.0          # [E3]
P_LUNCH = 0.63            # P(a lunch break away from work; else lunch at the desk) [E2 derived above]
# ---- work by industry (ATUS 2005-09 Table A-5: % of employed at work at the start of each hour, days worked) --
# hours 5..11 AM and 3..8 PM; the start and end of the working day are fitted per industry to the morning rise and
# the afternoon fall relative to the late-morning plateau (fit_industry). [E2]
ATUS_A5 = {  # 5   6     7     8     9     10    11  |  15    16    17    18    19    20
    "total":            (6.2, 12.6, 28.3, 50.7, 64.0, 67.8, 69.2, 62.1, 51.8, 32.9, 20.3, 15.1, 12.4),
    "mining":           (13.6, 31.4, 59.1, 76.0, 65.8, 70.9, 73.9, 63.5, 45.5, 36.6, 25.5, 15.1, 14.5),
    "construction":     (3.1, 13.1, 47.9, 74.9, 77.1, 76.5, 82.5, 69.5, 48.4, 23.6, 9.2, 5.5, 2.9),
    "nondurable_mfg":   (14.0, 24.3, 47.5, 64.2, 64.1, 69.8, 67.2, 59.8, 43.4, 24.5, 15.0, 12.4, 10.9),
    "retail":           (7.1, 11.7, 20.9, 38.1, 53.2, 59.4, 63.7, 62.0, 56.3, 44.0, 28.6, 21.6, 18.7),
    "transportation":   (17.6, 27.6, 44.8, 61.0, 66.9, 65.7, 65.4, 59.7, 45.3, 34.0, 22.6, 17.4, 13.7),
    "utilities":        (5.7, 16.1, 51.1, 83.5, 79.7, 77.5, 78.9, 75.4, 47.1, 19.9, 9.2, 5.3, 5.4),
    "information":      (5.0, 6.3, 15.4, 37.5, 59.2, 65.5, 68.7, 69.2, 61.2, 41.3, 23.0, 11.7, 10.7),
    "finance":          (1.9, 3.5, 15.0, 46.7, 76.0, 78.6, 79.1, 72.6, 65.9, 37.2, 19.0, 10.2, 7.9),
    "professional":     (2.1, 3.7, 13.4, 39.3, 66.1, 74.8, 76.0, 70.2, 65.6, 43.6, 19.3, 10.5, 10.0),
    "admin_services":   (7.4, 16.3, 33.0, 51.1, 64.7, 67.6, 65.4, 57.1, 45.9, 26.5, 18.5, 14.9, 13.1),
    "education":        (2.0, 5.5, 20.0, 53.3, 66.7, 69.3, 66.6, 57.5, 38.7, 18.6, 11.4, 10.5, 9.5),
    "healthcare":       (7.0, 12.8, 27.0, 49.9, 65.5, 66.5, 70.2, 63.4, 53.2, 32.9, 19.8, 14.8, 11.2),
    "food_service":     (6.5, 12.2, 18.9, 30.0, 37.1, 45.0, 51.1, 40.8, 42.1, 43.9, 42.3, 39.0, 33.8),
    "public_admin":     (6.2, 12.5, 29.7, 62.5, 72.4, 71.2, 73.1, 68.4, 54.6, 23.7, 13.3, 9.2, 9.3),
}
# by occupation (ATUS 2005-09 Table A-4, same hours and measure): the people of an organization work the day of
# their occupation; an industry's curve averages over occupations the organization may not have (tellers, clerks)
ATUS_A5.update({  # 5   6     7     8     9     10    11  |  15    16    17    18    19    20
    "occ:management":       (4.0, 9.4, 25.1, 51.7, 70.4, 74.7, 74.8, 71.5, 65.3, 43.0, 23.6, 13.6, 11.1),
    "occ:business_finance": (1.9, 4.9, 18.5, 51.8, 75.0, 76.5, 79.9, 73.3, 61.1, 35.2, 15.6, 9.7, 6.5),
    "occ:legal":            (0.3, 2.1, 10.4, 33.9, 61.5, 76.1, 73.2, 73.1, 62.6, 40.8, 22.0, 10.4, 7.0),
    "occ:science":          (4.5, 5.5, 15.5, 46.1, 69.2, 74.7, 73.7, 67.5, 60.1, 33.6, 12.5, 11.8, 7.8),
    "occ:education":        (0.6, 3.0, 15.9, 50.7, 67.4, 69.1, 65.4, 55.0, 36.1, 19.1, 11.0, 10.7, 9.9),
    "occ:health_practice":  (9.5, 14.9, 29.5, 50.1, 66.3, 66.1, 70.2, 65.9, 54.9, 34.9, 23.9, 19.3, 15.1),
    "occ:office_support":   (4.8, 8.7, 21.5, 49.7, 68.6, 70.7, 72.2, 65.0, 55.9, 26.3, 14.4, 9.7, 7.7),
})
# institution position (institutions/configs) -> ATUS occupation [E3: SOC classification; energy traders are
# classified with financial specialists here (SOC 13-2099), not with sales agents (41-3031), whose ATUS curve is
# dominated by retail]
OCCUPATION_OF = {
    "energy_trading": {"trader": "business_finance", "analyst": "business_finance", "manager": "management",
                       "leader": "management", "legal": "legal", "admin": "office_support"},
    "hospital": {"physician": "health_practice", "nurse_lead": "health_practice", "leader": "management",
                 "admin": "office_support", "safety": "science", "research": "science"},
    "university": {"faculty": "education", "trainee": "education", "researcher": "science", "leader": "management",
                   "admin": "office_support"},
}
# physicians answer their inbox in the evening: clinic physicians report 1-2 h of EHR work a night (Sinsky et al.
# 2016, diaries) and most primary-care inbox time falls outside scheduled hours (AMA / JAMIA inbox studies) [E2];
# P(an evening inbox session on a workday) and its length are the author's reading of these [E3]
PHYSICIAN_INBOX = {"p": 0.8, "hours": 1.0}
# organization archetype (scenario/org_archetypes.py) -> ATUS industry [E3: classification]
INDUSTRY_OF = {
    "energy_trading": "finance", "bank": "finance", "investment_capital": "finance",
    "refining_marketing": "nondurable_mfg", "utility": "utilities", "midstream": "transportation",
    "tech_software": "information", "consultancy": "professional", "law_firm": "professional",
    "vendor_services": "admin_services", "government": "public_admin", "university": "education",
    "college": "education", "school": "education", "hospital": "healthcare", "service_shift": "food_service",
    "field_shift": "construction",
}


def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def fit_industry(ind: str) -> dict:
    """Normal start and end of the working day from an industry's ATUS rise (6-9 AM) and fall (3-6 PM), each as a
    share of the late-morning plateau; grid least squares. Returns start/end means and sds (hours)."""
    v = ATUS_A5.get(ind) or ATUS_A5["total"]
    plateau = max(v[5], v[6])
    rise = [(h, min(v[h - 5] / plateau, 1.0)) for h in (6, 7, 8, 9)]
    fall = [(h, min(v[h - 8] / plateau, 1.0)) for h in (15, 16, 17, 18)]
    best_s = min(((sum((_phi((h - m) / s) - f) ** 2 for h, f in rise), m, s)
                  for m in np.arange(5.0, 11.0, 0.05) for s in np.arange(0.3, 2.5, 0.05)))
    best_e = min(((sum((1.0 - _phi((h - m) / s) - f) ** 2 for h, f in fall), m, s)
                  for m in np.arange(13.0, 21.0, 0.05) for s in np.arange(0.3, 3.0, 0.05)))
    return {"start": (round(best_s[1], 3), round(best_s[2], 3)), "end": (round(best_e[1], 3), round(best_e[2], 3))}


_INDUSTRY_FIT: dict = {}


def industry_day(ind: str | None) -> dict:
    ind = ind if ind in ATUS_A5 else "total"
    if ind not in _INDUSTRY_FIT:
        _INDUSTRY_FIT[ind] = fit_industry(ind)
    return _INDUSTRY_FIT[ind]


# ---- weekend (ATUS Table 5, 2025: managers, business and financial) -----------------------------------
P_WEEKEND = 0.281         # share working on an average weekend day/holiday [E2]
P_WEEKEND_CONC = 2.0      # Beta concentration: weekend work is a habit of some, not a coin for all [E3]
WEEKEND_H = (3.67, 0.5)   # hours worked on such a day, lognormal sd [E2 mean; E3 spread]
# where weekend work happens: management, professional and related, 2003-07, share of weekend work hours
# (BLS Monthly Labor Review 2019, "Where did workers perform their jobs?", Table 1: 0.85 / 0.42 / 0.10 of 1.37 h)
WEEKEND_PLACE = {"workplace": 0.620, "home": 0.307, "other": 0.073}  # [E2]
# work email away from the workplace needs remote access: which habits have it, by era. 2001: remote access to
# corporate mail (VPN, web mail) was what the people who checked mail at home had (Pew 2002); 2026: phones [E3]
REMOTE_HABITS = {2001: (0, 1), 2026: (0, 1, 2)}
# ---- habit: work mail outside work while awake --------------------------------------------------------
# (frequent, occasional, rare, never) among people with work email
HABIT_MIX = {2001: (0.16, 0.10, 0.25, 0.49),  # Pew 2002 work emailers: 16% check often on weekends, 26% check
                                              # after work; rare/never split [E2/E3]
             2026: (0.36, 0.27, 0.16, 0.21)}  # Gallup 2017, employed with work email: 27/20/12/15 of all,
                                              # 26% without work email removed [E2]
HABIT_CHECK = (0.60, 0.25, 0.08, 0.01)  # check-in level outside work relative to at work, per habit [E3]
# ---- working-time style: work outside the working day ---------------------------------------------------
# BLS, Work at Home in 2004 (USDL 05-1768, May 2004 CPS supplement): 28.1% of management, professional and
# related workers usually work at home at least once a week; 10.19 M wage and salary workers take work home
# unpaid, four fifths of them in these occupations (47.85 M employed) -> 0.8 x 10.19 / 47.85 = 17% take work home
# every week; of the unpaid, 47.8% work < 8 h a week at home, 21.9% 8 h or more, 29.6% varying hours (split in
# proportion) -> flexible 11.7%, engaged 5.3%, conventional 83% [E2]
STYLES = ("conventional", "flexible", "engaged")
STYLE_MIX = (0.83, 0.117, 0.053)
# off-schedule hours a week per style: flexible under 8 h (3 h assumed [E3]); engaged from the unpaid mean of
# 6.8 h a week: (0.17 x 6.8 - 0.117 x 3) / 0.053 = 15.2 h [E2 derived]
STYLE_HOURS = (0.0, 3.0, 15.2)
EVENING_SHARE = 0.5       # share of off-schedule hours on workday evenings, the rest on weekends [E3]
EVENING_H = 1.5           # one evening session [E3]
EVENING_GAP_H = 1.5       # the earliest session start after leaving work (getting home, dinner) [E3]
# weekend days at the workplace (deadlines, scheduled weekend days): ATUS's share working on a weekend day times the
# workplace share of weekend work hours (WEEKEND_PLACE); weekend work at home comes from the style [E2]
P_WEEKEND_PLACE = P_WEEKEND * WEEKEND_PLACE["workplace"]
ASLEEP_LEVEL = 0.005      # woken at night (phone, a crisis call) [E3]
DAY_SD = 0.5              # day-to-day shift of a workday (hours) [E3: schedules fix workdays]
STEP = 0.25               # hours per integration step


def _rng(key: str) -> np.random.Generator:
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little"))


def _era(year: int) -> int:
    return min(HABIT_MIX, key=lambda k: abs(k - int(year)))


def occupation_key(arch: str | None, position: str | None) -> str | None:
    occ = (OCCUPATION_OF.get(arch) or {}).get(position)
    return f"occ:{occ}" if occ else None


def draw(key: str, year: int, s: dict | None = None, industry: str | None = None,
         position: str | None = None) -> dict:
    """One person's day: times in hours (workday reference), habit, weekend propensity. `s`: the person's
    organization settings (org_archetypes.draw: start_h, offhours, weekend), neutral when None."""
    s = s or {}
    r = _rng(key)
    msw = r.normal(*MSW)
    sleep = max(r.normal(*SLEEP_H), 4.5)
    if industry is not None:  # the industry's own working day (ATUS A-5); the archetype's hand-set start_h is unused
        f = industry_day(industry)
        start = r.normal(*f["start"])
        sd_len = math.sqrt(max(f["end"][1] ** 2 - f["start"][1] ** 2, 0.25))
        length = max(r.normal(f["end"][0] - f["start"][0], sd_len), 4.0)
    else:
        start = r.normal(START_H[0] + float(s.get("start_h", 0.0)), START_H[1])
        length = max(r.normal(*WORK_LEN_H), 4.0)
    onset = msw - sleep / 2.0                     # bedtime before workdays (hours; may be < 0 = after midnight)
    wake_w = min(msw + sleep / 2.0, start - MORNING_H)  # the alarm
    msf = msw + r.normal(*FREE_DELAY)
    sleep_f = sleep + FREE_EXTRA_H
    style = _style(r, float(s.get("offhours", 1.0)))
    habit = _habit(r, year, style)
    hours = STYLE_HOURS[style]
    p_evening = min(hours * EVENING_SHARE / (5 * EVENING_H), 1.0)
    p_home = min(hours * (1.0 - EVENING_SHARE) / (2 * WEEKEND_H[0]), 0.95)
    pw = min(P_WEEKEND_PLACE * float(s.get("weekend", 1.0)), 0.95)
    a = pw * P_WEEKEND_CONC
    lunch = r.normal(*LUNCH_H) if r.random() < P_LUNCH else -99.0  # -99: lunch at the desk
    evening_h = EVENING_H
    remote = habit in REMOTE_HABITS[_era(year)]
    if position == "physician":  # the evening inbox (PHYSICIAN_INBOX), from home through the record system
        p_evening, evening_h, remote = max(p_evening, PHYSICIAN_INBOX["p"]), PHYSICIAN_INBOX["hours"], True
        evening_kind = "inbox"
    else:
        evening_kind = "extra"
    return {"start": start, "end": start + length, "lunch": lunch, "wake_w": wake_w, "evening_h": evening_h,
            "evening_kind": evening_kind,
            "onset": onset, "wake_f": msf + sleep_f / 2.0, "onset_f": msf - sleep_f / 2.0,
            "habit": habit, "style": style, "p_evening": p_evening, "p_home": p_home,
            "remote": remote,
            "p_place": float(r.beta(a, P_WEEKEND_CONC - a)) if 0 < a < P_WEEKEND_CONC else pw,
            "weekend_h": float(np.exp(r.normal(math.log(WEEKEND_H[0]), WEEKEND_H[1]))),
            "weekend_mid": float(r.uniform(0.35, 0.65))}


def _style(r, offhours: float) -> int:
    """Working-time style; the organization's offhours setting scales the odds of flexible and engaged."""
    w = np.array([STYLE_MIX[0], STYLE_MIX[1] * offhours, STYLE_MIX[2] * offhours])
    return int(r.choice(3, p=w / w.sum()))


def _habit(r, year: int, style: int) -> int:
    """Checking habit given the style: people who work at home are among the frequent and occasional checkers
    (17% take work home weekly against 26% checking after work, Pew 2002) [E3]; the era's mix holds overall."""
    mix = np.asarray(HABIT_MIX[_era(year)], dtype=float)
    nc = 1.0 - STYLE_MIX[0]
    q = np.array([mix[0], mix[1], 0.0, 0.0]) / (mix[0] + mix[1])
    if style:
        return int(r.choice(4, p=q))
    rest = np.clip(mix - nc * q, 0.0, None)
    return int(r.choice(4, p=rest / rest.sum()))


def p_weekend(d: dict) -> float:
    """P(working on a weekend day): at the workplace, or a session at home."""
    return 1.0 - (1.0 - d["p_place"]) * (1.0 - d["p_home"])


def evening_window(d: dict, day: int) -> tuple[float, float]:
    """(earliest, latest) hours of an evening session on workday `day`: after getting home, before bed."""
    lo = d["end"] + EVENING_GAP_H
    hi = min(_onset_night(d, day) + 24.0, 24.0)
    return lo, max(hi, lo)


def _onset_night(d: dict, day: int) -> float:
    """Bedtime on the night after `day`, in hours relative to the following midnight (-0.5 = 23:30, 0.5 = 00:30):
    free-day timing on Friday and Saturday nights (no work the next morning)."""
    return d["onset_f"] if day in (4, 5) else d["onset"]


def _wake(d: dict, day: int) -> float:
    return d["wake_f"] if day >= 5 else d["wake_w"]


def _awake(d: dict, day: int, h: float) -> bool:
    """Awake at hour h in [0, 24) of `day`: the small hours belong to the night before."""
    if h < 12.0:
        return h < _onset_night(d, (day - 1) % 7) or h >= _wake(d, day)
    return h < _onset_night(d, day) + 24.0


def weekend_block(d: dict, day: int) -> tuple[float, float]:
    """(start, end) hours of the person's weekend working block on `day` (5 or 6), inside their waking day."""
    wake = _wake(d, day)
    span = (_onset_night(d, day) + 24.0) - wake
    mid = wake + d["weekend_mid"] * span
    return mid - d["weekend_h"] / 2.0, mid + d["weekend_h"] / 2.0


def p_email_block(d: dict) -> float:
    """P(a worked weekend day carries work email): at the workplace, or at home with remote access."""
    pw = p_weekend(d)
    if pw <= 0:
        return 0.0
    home_only = (1.0 - d["p_place"]) * d["p_home"]
    return (pw - home_only + home_only * float(d.get("remote", False))) / pw


def shapes(d: dict, block: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """(working level, check-in level) per hour of the week, 7 x 24, Monday first. Off work and awake the person
    works only in a session; block: include the expected evening and weekend sessions with email (low fidelity,
    validation); False: without them (full agents draw each day's sessions in life.Activity)."""
    act = np.zeros((7, 24))
    chk = np.zeros((7, 24))
    hc = HABIT_CHECK[d["habit"]]
    n = int(round(1.0 / STEP))
    for day in range(7):
        weekend = day >= 5
        if not weekend:
            lo, hi = evening_window(d, day)
            eh = d.get("evening_h", EVENING_H)
            span = max(hi - lo, eh)
            ps = d["p_evening"] * float(d.get("remote", False)) * min(eh / span, 1.0) if block else 0.0
        else:
            lo, hi = weekend_block(d, day)
            ps = p_weekend(d) * p_email_block(d) if block else 0.0
        for hh in range(24):
            a = c = 0.0
            for k in range(n):
                h = hh + (k + 0.5) * STEP
                if not _awake(d, day, h):
                    a += ASLEEP_LEVEL
                    c += ASLEEP_LEVEL
                    continue
                at_work = (not weekend and d["start"] <= h < d["end"]
                           and not (d["lunch"] <= h < d["lunch"] + LUNCH_MIN / 60.0))
                if at_work:
                    a += 1.0
                    c += 1.0
                    continue
                x = ps if lo <= h < hi else 0.0
                a += x
                c += x + (1 - x) * hc
            act[day, hh] = a / n
            chk[day, hh] = c / n
    return act, chk


def awake_shape(d: dict) -> np.ndarray:
    """Fraction of each hour of the week the person is awake, 7 x 24."""
    n = int(round(1.0 / STEP))
    return np.array([[sum(_awake(d, day, hh + (k + 0.5) * STEP) for k in range(n)) / n for hh in range(24)]
                     for day in range(7)])


def activity_spec(d: dict, work_rate: float | None = None) -> dict:
    """life.Activity: the acting level without weekend work, the awake fraction (intents form only while awake:
    life._exposure), and the weekend work the engine draws per day (life.Activity.weekend_at)."""
    act, _ = shapes(d, block=False)
    return {"shape": [round(float(x), 5) for x in act.ravel()], "shift_h": 0.0, "day_sd": DAY_SD,
            "weekend_mult": 1.0, "busy_sigma": 0.0, "awake": [round(float(x), 4) for x in awake_shape(d).ravel()],
            "weekend_work": {"p": round(p_weekend(d), 4), "p_email": round(p_email_block(d), 4),
                             "blocks": [[round(x, 3) for x in weekend_block(d, day)] for day in (5, 6)],
                             "work_rate": work_rate},
            "evening": {"p": round(d["p_evening"], 4), "p_email": float(d.get("remote", False)),
                        "len": d.get("evening_h", EVENING_H), "kind": d.get("evening_kind", "extra"),
                        "windows": [[round(x, 3) for x in evening_window(d, day)] for day in range(5)]},
            "style": STYLES[d["style"]],
            "day": {k: round(float(d[k]), 3) for k in ("start", "end", "lunch", "wake_w", "wake_f", "onset",
                                                         "onset_f")},
            "off_rate": None if work_rate is None else round(HABIT_CHECK[d["habit"]] * work_rate, 5)}


def checkin_rates(d: dict, work_rate: float) -> list[list[float]]:
    """Check-ins per hour: `work_rate` while at work (how often the person looks at mail at work, from the
    people-level profile), the checking habit's share of it while awake outside work, ASLEEP_LEVEL of it asleep;
    a session drawn for the day raises it to work_rate (life.AgentRuntime.rate)."""
    _, chk = shapes(d, block=False)
    return [[round(float(x) * work_rate, 5) for x in row] for row in chk]


def send_shape(d: dict) -> list[list[float]]:
    act, _ = shapes(d)
    act = act / max(act.mean(), 1e-12)  # lofi.LofiParams.weekly_shape: a 7 x 24 shape with mean 1
    return [[round(float(x), 5) for x in row] for row in act]


def realize(a: dict, s: dict | None, *, lofi: bool = False) -> None:
    """Rebuild one person's rhythm from their day under settings `s` (in place); needs a["_day"]."""
    meta = a.get("_day")
    if not meta:
        return
    d = draw(meta["key"], meta["year"], s, meta.get("industry"), meta.get("position"))
    if lofi:
        a.setdefault("reactive", {})["weekly_shape"] = send_shape(d)
        return
    a["activity"] = activity_spec(d, float(meta["work_rate"]))
    a["weekly_rates"] = checkin_rates(d, float(meta["work_rate"]))


__all__ = ["draw", "shapes", "activity_spec", "checkin_rates", "send_shape", "realize", "HABIT_MIX", "STYLES"]

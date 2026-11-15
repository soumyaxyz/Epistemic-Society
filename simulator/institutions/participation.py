"""Participation: whether a person takes part in an occurrence of a process, and how they say so.

Obligation is a property of (purpose of the occurrence x the person's part in it x circumstances), never of the
institution. Levels, in rank order: mandatory > expected > optional. Every institution configures parts with
these levels; hospitals and universities both have mandatory and optional meetings.

Attendance, per invitee and occurrence:
  unavailable at the time (leave, travel, off shift as a schedule fact)  -> cannot attend
  otherwise logit P(attend) = BASE[obligation] + propensity_i - CONFLICT x conflict - OFFHOURS x off_hours
                              - LOAD x load_i
    propensity_i  person-level draw (own random stream: style draws stay unchanged), N(0, PROPENSITY_SD)
    conflict      the person holds another duty at that time whose obligation is at least as high
    off_hours     the occurrence falls outside the person's working hours
    load          open commitments, scaled to [0, 1] (replaced by communication capacity, docs/process_spec.md 4)
Not attending:
  notify the organizer with P = NOTIFY[obligation] (silently skipping an optional meeting is the norm)
  if notifying and the part allows delegation and a deputy is available: delegate with P = DELEGATE
  if notifying and the obligation is at least expected: ask for the notes with P = ASK_NOTES
Accepted but absent at the start (something came up): NO_SHOW, plus everyone unavailable at the start.

Evidence. The structure (mandatory, expected and optional meetings; regrets; deputies; minutes for absentees)
follows meeting science (Allen, Lehmann-Willenbrock & Rogelberg, eds., 2015, The Cambridge Handbook of Meeting
Science; Rogelberg 2019, The Surprising Science of Meetings) [E2 structure]. All magnitudes are author priors
[E3]; docs/evidence/processes.yaml lists them with their sensitivity ranges.
"""

from __future__ import annotations

import math
import random

LEVELS = ("optional", "expected", "mandatory")
RANK = {k: i for i, k in enumerate(LEVELS)}
BASE = {"mandatory": 3.0, "expected": 1.5, "optional": -0.5}  # [E3] about 95%, 82% and 38% at no cost
PROPENSITY_SD = 0.7  # [E3]
CONFLICT = 2.5  # [E3]
OFFHOURS = 0.7  # [E3]
LOAD = 1.0  # [E3]
LOAD_FULL = 10  # open commitments counted as full load [E3]
NOTIFY = {"mandatory": 0.95, "expected": 0.75, "optional": 0.15}  # [E3]
NOTIFY_UNAVAILABLE = 0.5  # someone on leave sends regrets (else the calendar's auto-reply or nothing) [E3]
DELEGATE = 0.6  # [E3]
ASK_NOTES = 0.3  # [E3]
NO_SHOW = 0.03  # [E3]


def higher(a: str, b: str) -> bool:
    return RANK[a] >= RANK[b]


def propensity(sim, agent_id: str) -> float:
    cache = sim.__dict__.setdefault("_participation_propensity", {})
    if agent_id not in cache:
        cache[agent_id] = random.Random(f"{sim.run_seed}:participation:{agent_id}").gauss(0.0, PROPENSITY_SD)
    return cache[agent_id]


def load(sim, agent_id: str, t: float) -> float:
    try:
        n = len(sim.commitments.C(agent_id, t))
    except Exception:  # noqa: BLE001 - an agent without a commitment store has no load
        n = 0
    return min(n / LOAD_FULL, 1.0)


def p_attend(sim, agent_id: str, obligation: str, t: float, *, conflict: bool, off_hours: bool) -> float:
    z = (BASE[obligation] + propensity(sim, agent_id) - CONFLICT * conflict - OFFHOURS * off_hours
         - LOAD * load(sim, agent_id, t))
    return 1.0 / (1.0 + math.exp(-z))

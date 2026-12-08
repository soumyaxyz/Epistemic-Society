"""Indirect exposure: how a world event reaches an organization that is not its place, team or topic.

A distant event (a strike abroad, a blockade, a market shock) touches an organization through channels: its
patients and staff with family there (diaspora), its fuel and energy costs (energy), its supply and logistics
lines (supply), and the news and attention load on its people (attention). Two scenario declarations meet:

    timeline event   exposure: {channel: intensity}     how strongly the event pushes through each channel
    organization     exposure: {channel: sensitivity}   how much each channel bears on the organization

The exposure closeness of an event to a member of the organization is max over channels of
intensity x sensitivity, and it enters priority.closeness as one more term of its max (beside scope, concerns,
places and people). Without declarations it is 0 and nothing changes. Both declarations live in the scenario
(brief -> builder) on the LEVELS scale, with provenance in docs/evidence/parameters.yaml.
"""

from __future__ import annotations

CHANNELS = ("diaspora", "energy", "supply", "attention")

# Ordinal scale for both intensities and sensitivities (E3 author rubric, docs/evidence/parameters.yaml):
LEVELS = {"none": 0.0, "low": 0.25, "moderate": 0.5, "high": 0.75, "direct": 1.0}


def closeness(event: dict, org_exposure: dict | None) -> float:
    """max over channels of the event's intensity x the organization's sensitivity; 0 without both."""
    ev = event.get("exposure") or {}
    if not ev or not org_exposure:
        return 0.0
    return max((float(v) * float(org_exposure.get(c, 0.0)) for c, v in ev.items()), default=0.0)


def of_member(sim, org: str | None, event: dict) -> float:
    """The exposure closeness of `event` to a member of `org` (sim.org_exposure from the loader)."""
    if org is None or not event.get("exposure"):
        return 0.0
    return closeness(event, (getattr(sim, "org_exposure", None) or {}).get(org))


def check(where: str, exp) -> list[str]:
    """Validation errors of one exposure declaration."""
    if exp is None:
        return []
    if not isinstance(exp, dict):
        return [f"{where}: exposure must be a mapping {{channel: value}}"]
    errs = []
    for c, v in exp.items():
        if c not in CHANNELS:
            errs.append(f"{where}: unknown exposure channel {c!r} (one of {list(CHANNELS)})")
        try:
            ok = 0.0 <= float(v) <= 1.0
        except (TypeError, ValueError):
            ok = False
        if not ok:
            errs.append(f"{where}: exposure[{c}] must be in [0,1], got {v!r}")
    return errs

"""Scenario spec schema: sections, fields, and defaults (author priors).

A scenario is one YAML file. Sections:

  scenario     id, name, description
  setting      place, timezone, start (date), days, warmup_days, holidays,
               domain, chat (bool)
  taxonomy     topics ({topic: {nouns: [...]}} or a list) and categories:
               ONE shared vocabulary for concerns, claims, events and
               relationship relevance
  organizations  containers: id, name, domain, departments, records, exposure
               ({diaspora|energy|supply|attention: sensitivity}, society/exposure.py)
               (stores with readers/writers/watchers), standing_meetings
  defaults     overrides of the author priors below (traits, schedule)
  agents       tracked agents (K) and any other individually listed people
  groups       outside groups M1..Mj: kind people | institution_staff |
               automated | list, an optional org, an optional fidelity
               (high | low, inherited by members), and members (agent
               entries; automated members carry `rules`, list members
               `subscribers`)
  claims       world content: id, content, topics, category, kind, true,
               protected, codename, implies
  timeline     exogenous events (GameMaster): id, at, category, severity,
               scope, topics, places, orgs, teams, affected, exposure
               ({diaspora|energy|supply|attention: intensity}, society/exposure.py), channel
               (news | records | direct | org), store, visibility, reach,
               claims (new claims), changes (version changes:
               {old, id, content, effect})
  scripted     author-scripted acts: at, from, to, cc, channel, speech_act,
               claims, refs, topics, category, task
  generation   seed, decision, writer, reader, hawkes, writer_voice (sim-v1.1:
               base_corpus, length_sigma, rate_sd, questions_cap, temp_mean,
               temp_sd, temp_min, temp_max, examples, example_words; defaults
               in slots/writer.py VOICE_DEFAULTS; v14: source = archetype
               (default with writer_context) | enron_cards (labeled
               adaptation condition)), writing (v14, required with
               source = archetype: base {verbosity, greeting, signoff,
               questions} = the world's base form (verbosity: words spent on given content);
               by_archetype / by_org / by_role multipliers (odds for greeting
               and signoff); act_words {speech act: framing words}; length_sigma;
               question_scale; repertoire {lead, tail, swap, expand}: rates of
               a person's own realization of the template phrase banks
               (slots/writer.personal_repertoire); typography {quotes, dashes, ellipsis} and
               typography_by_org: the medium's convention,
               channels/typography.py. The person's form is the role x style
               cross, society/conduct.writing_cross; note, evidence {key: source}
               and rationale document the values and are not read. Builders
               copy the brief's generation section into the scenario)
  calibration  profile (name under calibration/profiles or a path), archetypes
               (off | sampled | by_role), role_map {role substring: archetype},
               seed: an empirical overlay applied at build time
               (simulator/scenario/calibration.py)

Agent entry fields: id, name, tracked, org, department, role, manager,
timezone, city, schedule {work, sleep, days, unavailable: [{from, to,
reason}]}, concerns {topic: weight}, relationships [{to, type, weight,
relevance}], commitments [{id, kind, description, deadline, counterpart,
topics, weight, effort, not_before, task}], recurring [{id, description,
weekday, hour, counterpart, topics, weight, lead_days}], knowledge [claim
ids], personal_facts [{id, content, topics, protected}], traits, style,
ties_places, decision, intent_mix, archetype, weekly_rates (7x24),
fidelity (high: full life loop; low: reactive, simulator/engine/lofi.py),
reactive (low fidelity: reply {intercept, weights}, latency_h_quantiles,
p_read, p_read_list, reply_all, reply_rate (center of the per-agent
reply-rate distribution), reply_rate_spread (its logit-scale sd),
initiation_per_month, activity (volume
rank in (0,1) for the calibration overlay), n_to_dist, cc_share,
n_cc_dist, weekly_shape, intent_mix, schedule [{every: weekly|monthly,
weekdays, day, hour, to, speech_act, content, topics, category}]),
subscribers (list members).

setting may also carry auto_relationships {manager, same_department,
same_org, reciprocal} (each default true) and observe (humans | tracked:
which senders the structural evaluation treats as observable).
Timeline events may carry promote: [low-fidelity agent ids].

Every field has a default; `AUTHOR_PRIORS` below plus
simulator.agents.profile.AUTHOR_PRIORS and simulator.engine.priority.PRIORS
are the hand-set values, recorded in the run manifest.
"""

from __future__ import annotations

DAYS = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6}

AUTHOR_PRIORS = {
    "setting": {"days": 30, "warmup_days": 3, "timezone": "UTC", "chat": True, "domain": "example.com"},
    "auto_relationships": {"same_department": {"type": "colleague", "weight": 0.6},
                           "same_org": {"type": "colleague", "weight": 0.3},
                           "manager": {"type": "manager"}},
    "categories": ["crisis", "market", "regulatory", "operations", "routine", "personal", "social", "academic"],
    "event": {"severity": 0.3, "scope": "world", "channel": "news", "reach": 1.0},
    "commitment": {"weight": 0.6, "effort": 1},
}

TOP_LEVEL = {"staffing", "scenario", "setting", "taxonomy", "organizations", "defaults", "agents", "groups", "claims",
             "timeline", "scripted", "generation", "calibration", "timeline_files", "calendars", "motives"}
AGENT_FIELDS = {"id", "name", "tracked", "org", "department", "role", "manager", "timezone", "city", "schedule",
                "concerns", "relationships", "commitments", "recurring", "knowledge", "personal_facts", "traits",
                "style", "ties_places", "decision", "intent_mix", "nouns", "rules", "kind", "archetype", "weekly_rates",
                "activity", "fidelity", "reactive", "subscribers", "active_from", "active_until", "cast_role", "position",
                "society"}
GROUP_KINDS = {"people", "institution_staff", "automated", "list"}
FIDELITY = {"high", "low"}
REACTIVE_FIELDS = {"reply", "latency_h_quantiles", "p_read", "p_read_list", "reply_all", "reply_rate",
                   "reply_rate_spread", "initiation_per_month",
                   "activity", "n_to_dist", "cc_share", "n_cc_dist", "weekly_shape", "intent_mix", "schedule",
                   "continue_mult", "forward_mult", "reply_mult", "latency_mult", "fatigue"}
CHANNELS = {"news", "records", "direct", "org"}
SCOPES = {"world", "nation", "city", "org", "team", "personal"}
COMMITMENT_KINDS = {"task", "appointment", "request", "question"}


def parse_days(spec) -> tuple[int, ...]:
    """'Mon-Fri', 'Mon,Wed,Fri', or a list of names/ints."""
    if spec is None:
        return (0, 1, 2, 3, 4)
    if isinstance(spec, (list, tuple)):
        return tuple(DAYS[s.lower()[:3]] if isinstance(s, str) else int(s) for s in spec)
    s = str(spec).lower()
    if "-" in s:
        a, b = (DAYS[x.strip()[:3]] for x in s.split("-"))
        return tuple(range(a, b + 1))
    return tuple(DAYS[x.strip()[:3]] for x in s.split(","))


def all_agent_entries(spec: dict) -> list[tuple[dict, dict | None]]:
    """(agent entry, its group or None), tracked/listed agents first."""
    out = [(a, None) for a in spec.get("agents", []) or []]
    for g in spec.get("groups", []) or []:
        for m in g.get("members", []) or []:
            out.append((m, g))
    return out


def topics_of(spec: dict) -> set[str]:
    t = (spec.get("taxonomy") or {}).get("topics", {})
    return set(t) if isinstance(t, (dict, list)) else set()


def categories_of(spec: dict) -> set[str]:
    return set((spec.get("taxonomy") or {}).get("categories") or AUTHOR_PRIORS["categories"])

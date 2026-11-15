"""Reading an inbox, from the email alone (behaviors inbox_triage and priority_inbox).

Nothing here looks at who really sent a message or what it really is. The mail client and the person both work
from what an inbox shows: the sender's address, the subject, the first lines, the visible headers, and the
mailbox's own history of whom its owner knows and writes to. Both can be wrong.

1. The mail client files (priority_inbox; clients from 2016 on: Gmail tabs 2013, Outlook Focused Inbox 2016).
   At delivery the client scores the message from the visible cues plus its own error and files it under
   Primary or Other. Mail under Other raises no notification and never enters the person's check-in: nobody
   triages it message by message. A 2001 inbox has no filter: everything is Primary.
2. The list view (inbox_triage, pass 1). At a check-in the person glances over each new Primary message and
   decides whether to open it. A message passed over is never read.
3. Opening and reading (pass 2). Opening is a click: the person sees the body. They read it through
   (Simulation.read_message: acquisition) or close it after the first lines (a skim: nothing learned, no reply).
   Only a message read through can be answered.
4. The Other folder. A person looks into it when they choose to, at a personal rate. A visit is one batch
   glance over the newest OTHER_SCAN messages there; what they open is read like any mail, the rest stays
   unread, and anything older is buried.

Consequences: a real message the client files under Other is missed until its recipient visits the folder; a
mailer the client leaves in Primary costs a glance like any mail; an HR deadline notice that looks like bulk
mail can be passed over, a promotion that looks personal can be opened.

  cue score       z from visible cues (weights E3):
                  bulk-style sender address (noreply, news, alerts, ...)  +2.2
                  List-Unsubscribe header                                 +2.0
                  notification or promotion words in subject or preview   +1.0
                  sender unknown to me                                    +1.2
                  sender I know (a tie, or someone I wrote to)            -2.5
                  a reply to my own message                               -2.0
                  addressed to me among at most three                     -0.5
                  intercept                                               -3.0
                  the person's own history: an unknown sender that has written
                  to me REPEAT_MIN or more times before, never answered   +1.5
                  (the person only) the message sits in the Other folder  +1.5
  client          Other when sigmoid(z + its own error) > 0.5; error normal, sd 1 on the logit scale [E3]
  perceived bulk  b = sigmoid(z): the person's own impression at the glance
  P(open)         1 - b x (1 - o); o = the person's readiness to open bulk-looking mail (base 0.05)
  P(read through) 1 - b x SKIM once opened: what looks like a mailer is mostly skimmed and closed
  folder visits   a Poisson process at the person's rate: one visit every four days [E3] times the person's
                  multiplier; a visit glances over at most 40 messages [E3]
  the person      o and the visit multiplier are the person's role x style (conduct.inbox_cross: style
                  dimensions bulk_open and other_visits, role side roles.INBOX), written on the scenario entry
                  (`society.inbox`). Nothing personal is drawn here. A mailbox with no society entry reads the
                  base values.
  after reading   the reply decision is discounted by (1 - b): people rarely answer what looks like a mailer.
  evidence        o: measured marketing open rates (Mailchimp benchmarks, about 21%) count preview-pane and
                  image loads and cover only lists people chose to join, so they bound deliberate opening from
                  above; click rates (about 2-3%) bound it from below; base 0.05 between them [E2 bounds, E3
                  value]. SKIM: email engagement trackers (Litmus) classify a large share of opens as glances or
                  skims under eight seconds [E2 direction, E3 size]. Habituation and folder cues [E3].
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter

from simulator.society import styles as S

BULK_LOCALS = ("noreply", "no-reply", "donotreply", "news", "newsletter", "notifications", "notification", "alerts",
               "alert", "info", "digest", "updates", "mailer", "marketing", "offers", "cfp", "toc-alerts",
               "announcements", "bulletins", "servicedesk", "hr-benefits", "exchangeinfo", "calendar")
CUES = re.compile(r"(newsletter|digest|webinar|% off|\bsale\b|offer|unsubscribe|alert|notification|reminder|"
                  r"invitation|weekly|daily|update|announcement|call for papers|new issue|table of contents|"
                  r"ticket|password|security|statement|receipt|bulletin|now available|register)", re.I)
W = {"local": 2.2, "list": 2.0, "words": 1.0, "unknown": 1.2, "known": -2.5, "reply_to_me": -2.0, "to_me": -0.5,
     "repeat": 1.5, "intercept": -3.0}
W_PERSON = {"in_other": 1.5}  # cues only the person has (where the message sits)
REPEAT_MIN = 3
SKIM = 0.5
PRIORITY_INBOX_FROM = 2016
CLIENT_SD = 1.0
OTHER_VISITS_PER_DAY = 0.25
OTHER_SCAN = 40


def _sig(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(min(z, 40.0), -40.0)))


def knows(sim, agent_id: str, sender: str) -> bool:
    """The mailbox owner's own history: a tie, or someone they have written to."""
    p = sim.profiles.get(agent_id)
    if p is not None and sender in p.relationships:
        return True
    ex = sim.runtimes.get(agent_id) or sim.lofi.get(agent_id)
    return bool(ex is not None and ex.sent_to.get(sender))


def note_delivery(sim, agent_id: str, msg) -> None:
    """The mailbox's own history: how many messages this sender has delivered here before this one."""
    n = sim.__dict__.setdefault("_from_n", Counter())
    sim.__dict__.setdefault("_prior_n", {})[(agent_id, msg.message_id)] = n[(agent_id, msg.sender)]
    n[(agent_id, msg.sender)] += 1


def cues(sim, agent_id: str, msg) -> dict:
    local = sim.address(msg.sender).split("@", 1)[0].lower()
    head = (msg.meta or {}).get("headers") or {}
    preview = (msg.body or "").strip().splitlines()[:2]
    parent = sim.messages.get(msg.in_reply_to) if msg.in_reply_to else None
    k = knows(sim, agent_id, msg.sender)
    return {"local": any(local == x or local.startswith(x + "-") or local.startswith(x + ".") for x in BULK_LOCALS),
            "list": bool(head.get("List-Unsubscribe")),
            "words": bool(CUES.search(msg.subject or "") or CUES.search(" ".join(preview))),
            "known": k, "unknown": not k,
            "repeat": not k and sim.__dict__.get("_prior_n", {}).get((agent_id, msg.message_id), 0) >= REPEAT_MIN,
            "reply_to_me": parent is not None and parent.sender == agent_id,
            "to_me": agent_id in msg.to and len(msg.to) <= 3}


def score(sim, agent_id: str, msg, folder: bool = False) -> float:
    z = W["intercept"] + sum(W[k] for k, v in cues(sim, agent_id, msg).items() if v)
    return z + (W_PERSON["in_other"] if folder else 0.0)


def perceived_bulk(sim, agent_id: str, msg, folder: bool = False) -> float:
    """The person's impression that a message is bulk mail; folder=True when they see it inside Other."""
    return _sig(score(sim, agent_id, msg, folder))


def person(sim, agent_id: str) -> dict:
    """The person's inbox tendencies: their role x style (society.inbox on the profile)."""
    soc = getattr(sim.profiles.get(agent_id), "society", None)
    return (soc or {}).get("inbox") or {}


def curiosity(sim, agent_id: str) -> float:
    """P(this person opens a message that looks like bulk mail)."""
    return float(person(sim, agent_id).get("bulk_open", S.BASE["bulk_open"]))


# ---------------------------------------------------------------- 1. the mail client files at delivery
def filing_on(sim) -> bool:
    b = getattr(sim, "behavior", ())
    return "priority_inbox" in b and "inbox_triage" in b and \
        int(sim.__dict__.get("era_year", 2001)) >= PRIORITY_INBOX_FROM


def client_folder(sim, agent_id: str, msg) -> str:
    """The mail client's own sorting at delivery: 'primary' or 'other', from the visible cues plus its own
    error. It never sees what the message is."""
    if not filing_on(sim):
        return "primary"
    z = score(sim, agent_id, msg)
    z += CLIENT_SD * random.Random(f"{sim.run_seed}:client:{agent_id}:{msg.message_id}").gauss(0, 1)
    return "other" if z > 0.0 else "primary"


# ---------------------------------------------------------------- 2. the list view
def glance(sim, agent_id: str, msg, how: str = "list") -> bool:
    """Pass 1 for one message: does the person open it? Decided once, at the first glance; recorded.
    how = 'list' (a new Primary message at a check-in) or 'folder' (a batch look into Other)."""
    seen = sim.__dict__.setdefault("glances", {})
    key = (agent_id, msg.message_id)
    if key in seen:
        return seen[key]["open"]
    b = perceived_bulk(sim, agent_id, msg, folder=(how == "folder"))
    p = 1.0 - b * (1.0 - curiosity(sim, agent_id))
    opened = random.Random(f"{sim.run_seed}:glance:{agent_id}:{msg.message_id}").random() < p
    seen[key] = {"open": opened, "bulk": round(b, 4), "how": how, "t": sim.env.now}
    return opened


# ---------------------------------------------------------------- 3. opening and reading
def open_message(sim, agent_id: str, message_id: str) -> bool:
    """The person clicks the message. True: they read it through (the caller then reads it: acquisition).
    False: they skim the first lines and close it; nothing is learned and nothing is answered."""
    box = sim.mailboxes.get(agent_id)
    e = box.entry(message_id, "inbox") if box else None
    if e is None or e.read_at is not None or e.opened_at is not None:
        return True
    e.opened_at = sim.env.now
    b = bulk_of(sim, agent_id, message_id)
    through = random.Random(f"{sim.run_seed}:through:{agent_id}:{message_id}").random() >= b * SKIM
    g = sim.__dict__.get("glances", {}).get((agent_id, message_id))
    if g is not None:
        g["through"] = through
    if not through:
        e.dismissed = True
    return through


def bulk_of(sim, agent_id: str, message_id: str | None) -> float:
    g = sim.__dict__.get("glances", {}).get((agent_id, message_id)) if message_id else None
    return float(g["bulk"]) if g else 0.0


# ---------------------------------------------------------------- 4. the Other folder
def visit_rate(sim, agent_id: str) -> float:
    """How often this person looks into the Other folder, per day."""
    return OTHER_VISITS_PER_DAY * float(person(sim, agent_id).get("other_visits", 1.0))


def filed_other(sim, agent_id: str) -> None:
    """A message went under Other. The person's next look into that folder is theirs to choose: a Poisson
    process at their personal rate, started when there is something there to find."""
    pending = sim.__dict__.setdefault("_other_pending", set())
    if agent_id in pending:
        return
    pending.add(agent_id)
    rngs = sim.__dict__.setdefault("_other_rng", {})
    rng = rngs.get(agent_id)
    if rng is None:
        rng = rngs[agent_id] = random.Random(f"{sim.run_seed}:other-visit:{agent_id}")
    gap = rng.expovariate(visit_rate(sim, agent_id) / 1440.0)
    sim.at(sim.env.now + gap, lambda: _visit(sim, agent_id))


def _visit(sim, agent_id: str) -> None:
    sim.__dict__.setdefault("_other_pending", set()).discard(agent_id)
    if not sim.mailboxes[agent_id].other_unseen():
        return
    if sim.runtimes.get(agent_id) is not None:
        sim.__dict__.setdefault("other_due", set()).add(agent_id)  # looked into at the next check-in
    elif agent_id in sim.lofi:
        sim.lofi[agent_id].visit_other()


def inspect_other(sim, agent_id: str) -> list:
    """One look into the Other folder: a batch glance over its newest messages. Returns the entries the person
    opens (now in view like Primary mail); the rest is passed over, and anything older is buried unseen."""
    sim.__dict__.setdefault("other_due", set()).discard(agent_id)
    box = sim.mailboxes[agent_id]
    unseen = box.other_unseen()
    if not unseen:
        return []
    sim.__dict__.setdefault("other_visits", Counter())[agent_id] += 1
    opened = []
    for e in unseen[:-OTHER_SCAN]:
        e.dismissed = True
    for e in unseen[-OTHER_SCAN:]:
        if glance(sim, agent_id, sim.messages[e.message_id], how="folder"):
            box.surface(e, sim.env.now)
            opened.append(e)
        else:
            e.dismissed = True
    return opened

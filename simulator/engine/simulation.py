"""Simulation: the engine. Semantic acts on every channel, email written and read.

Builds on DiscreteEventScheduler (SimPy environment, WorldState, the H_i(t)
ledger, Auth_Lambda, the actor-type registry, Triggers) rather than around
it. What changes relative to the legacy scheduler:

 - Acquisition is explicit (`acquire`), never a side effect of event
   visibility, except for legacy GameMaster.originate events (direct
   perception by the listed witnesses), so delivering an email no longer
   means knowing its content. Every acquisition carries channel, mode,
   source, artifact and provenance parents, forms or reinforces a belief in
   B_i(t), and is mirrored into the live ProvenanceGraph.
 - Every communication is a SemanticAct (simulator/engine/acts.py) submitted
   through `submit`: Auth_Lambda with the real speech act (asserted claims
   vs. mentioned refs, ChannelOK from the address book), then the channel.
 - Email: render (sender's writer slot; real text, no claim tags) -> surface
   audit (codenames) and, with a conveyance reader, a check that the text
   states every intended claim (D4; regenerate, fall back to the certified
   template, or drop, all logged) -> delivery to the recipients' inboxes. The
   message carries the harness record of its claims in meta (D1). A
   recipient acquires content only when it READS the message (`read_message`,
   the reader slot sees text plus its own H/B/C), so implicatures and any
   other statements the reader takes away happen at reading time. This
   applies to all email, tracked or not.
 - Requests and questions create a commitment in C_i for each To: recipient
   when read; the reply that answers them closes it; the asker carries an
   awaiting-reply commitment that the answer closes when read.
 - Agents can originate claims (plans, decisions, deliverables), known to
   their author at creation.

The agent life loop (simulator/engine/life.py) and background channels
(simulator/channels/background.py) plug in through `runtimes` and
`channels`; this module never consults whether an agent is tracked.
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from dataclasses import replace
from typing import Callable

from tinytroupe.agent import TinyPerson

from simulator.agents.sim_person import SimPerson
from simulator.channels import typography as TY
from simulator.channels.email import _QUOTE_HEADER as _QUOTE_HEAD
from simulator.channels.email import Mailbox, Message, own_text, unquoted
from simulator.engine.acts import CLOSING_ACTS, OBLIGATING_ACTS, Reception, SemanticAct
from simulator.engine.events import Event
from simulator.engine.scheduler import DiscreteEventScheduler
from simulator.engine.world import WORLD_GENESIS, WorldState
from simulator.epistemics.belief import Belief, BeliefLedger
from simulator.epistemics.commitments import Commitment, CommitmentLedger
from simulator.epistemics.knowledge import KnowledgeLedger
from simulator.epistemics.leak_labels import CODE, FAILING, NOT_FLAGGED, SUPPORTED, label_point, match_claim
from simulator.epistemics.provenance import KnowledgeRecord
from simulator.epistemics.provenance_graph import ProvenanceGraph
from simulator.epistemics.validator import EpistemicValidator
from simulator.epistemics import wellformed as WF
from simulator.slots.extractor import ClaimExtractor, MarkerExtractor, audit, strip_markers
from simulator.slots.reader import IdentityReader, Reader, ReaderView
from simulator.slots.writer import VOICE_DEFAULTS, RenderContext, Rendered, TemplateWriter, Writer, draw_voice
from simulator.slots.writer import filler_sentences

MODE_CONFIDENCE = {"perception": 1.0, "record_access": 0.95, "testimony": 0.8, "derivation": 0.6}
FOLLOW_UP_AFTER = 2 * 24 * 60.0  # minutes until an unanswered request/question is followed up (author prior)
CONVEYS_DRAFT_CHARS = 800  # a draft that failed conveyance is kept in the audit up to this length (diagnosis only)


class Simulation(DiscreteEventScheduler):
    def __init__(
        self,
        *,
        seed: int = 0,
        calendar=None,
        extractor: ClaimExtractor | None = None,
        max_regenerations: int = 2,
        transport_delay: float = 1.0,
        domain: str = "sim.example",
    ) -> None:
        TinyPerson.clear_agents()  # TinyTroupe's global name registry: one live simulation at a time
        world, ledger, beliefs = WorldState(), KnowledgeLedger(), BeliefLedger()
        super().__init__(world, ledger, EpistemicValidator(ledger, beliefs), {})
        self.run_seed = seed  # (not `seed`: DiscreteEventScheduler.seed is a method)
        self.calendar = calendar
        self.beliefs = beliefs
        self.commitments = CommitmentLedger()
        self.provenance = ProvenanceGraph()
        self.extractor: ClaimExtractor = extractor or MarkerExtractor()
        self.max_regenerations = max_regenerations
        self.transport_delay = transport_delay
        self.domain = domain
        self.default_writer: Writer = TemplateWriter()
        self.certified_writer: Writer = TemplateWriter()
        self.default_reader: Reader = IdentityReader()
        self.writers: dict[str, Writer] = {}
        self.outbox: dict[str, SemanticAct] = {}  # composed, held for a later send (society/sending.py)
        self.readers: dict[str, Reader] = {}
        self.names: dict[str, str] = {}
        self.styles: dict[str, str] = {}
        self.domains: dict[str, str] = {}
        self.mailboxes: dict[str, Mailbox] = {}
        self.messages: dict[str, Message] = {}
        self.acts: dict[str, SemanticAct] = {}
        self.rejected: list[dict] = []
        self.audit_log: list[dict] = []
        self.read_log: list[dict] = []
        self.implicatures: dict[str, list[str]] = {}
        # ChannelOK: who can address whom. `open_addressing` (the default for
        # hand-built test worlds) lets anyone reach anyone; scenarios turn it
        # off and fill the address/phone books from typed relationships.
        self.open_addressing = True
        self.address_book: dict[str, set[str]] = defaultdict(set)
        self.phone_book: dict[str, set[str]] = defaultdict(set)
        self.record_access: dict[str, set[str]] = defaultdict(set)  # record store -> agents with write access
        self.runtimes: dict = {}
        self.lofi: dict = {}  # low-fidelity (reactive) agents, simulator/engine/lofi.py
        self.lists: dict[str, list[str]] = {}  # mailing list id -> subscribers (delivery expands the list)
        self.behavior: frozenset[str] = frozenset()  # optional behavior modules; the scenario loader sets them
        self.org_of: dict[str, str | None] = {}  # agent -> organization (company directory for ChannelOK)
        self.promote_decision = None  # decision model given to a promoted low-fidelity agent
        self.promotions: list[dict] = []
        # active windows (D13): agent -> (active_from, active_until) in minutes, None = open; absent = whole run
        self.active: dict[str, tuple[float | None, float | None]] = {}
        self.bounces: list[dict] = []  # answer key: failed deliveries
        self.known_gone: dict[str, set[str]] = defaultdict(set)  # sender -> recipients a bounce told it about
        self._bouncers: dict[str, object] = {}
        self.channels: dict = {}
        self.acquisition_listeners: list[Callable[[KnowledgeRecord, bool], None]] = []
        self.act_listeners: list[Callable[[SemanticAct], None]] = []
        self.warmup_end = 0.0
        self.profiles: dict = {}
        self.deadline_claims: dict[str, list[str]] = defaultdict(list)  # task -> deadline-version claims
        self.missed: list[dict] = []
        self.chat_unread: dict[str, dict[str, float]] = defaultdict(dict)  # agent -> {act_id: delivered}
        self.finalized = False
        self._ctr: dict[str, int] = defaultdict(int)
        self._pred_index: dict[str, list[str]] = defaultdict(list)
        self.validator.channel_policy = self._channel_policy
        # Send-time leak audit (closed_world_check): off unless a LeakJudge slot is set.
        self.leak_judge = None
        # Well-formedness gate (epistemics/wellformed.py): a non-template render whose own text is not language
        # fails its attempt like any other failure (regenerate, then the certified template). False only to
        # reproduce runs made before the gate existed.
        self.wellformed_gate = True
        self.filler_gate = True  # H12: stand-alone acknowledgement filler in a non-template draft is struck
        self._wf_names: tuple[int, frozenset[str]] | None = None
        self.audit_allow_supported = False  # True: a supported-but-unauthorized point (iii) passes
        # D4: an LLMReader that checks, at render time, that a non-template email states every intended
        # claim (the writer rewrites otherwise). None: not checked (logged as "conveys": None).
        self.conveyance_reader = None
        self.sendtime_audit: list[dict] = []
        self._evidence_at_send: dict[str, frozenset[str]] = {}
        # Writer voice (sim-v1.1, slots/writer.py): per-agent voices, drawn lazily from each agent's own
        # derived stream the first time a voice-using writer renders for it (sim-v1.2: the template writer too);
        # sent_by: each sender's committed email acts in send order (the own-email voice examples).
        self.voice_params: dict = dict(VOICE_DEFAULTS)
        self.voices: dict[str, dict] = {}
        self.sent_by: dict[str, list[str]] = defaultdict(list)
        # the medium's typographic convention (channels/typography.py; scenario generation.writing.typography)
        self.typography: dict = {}
        self.typography_by_org: dict[str, dict] = {}

    # ------------------------------------------------------------------ ids
    def nid(self, prefix: str, owner: str = "sim") -> str:
        """Per-owner counters, so one agent's ids never shift because some
        other agent acted (noninterference of identifiers)."""
        key = f"{prefix}.{owner}"
        self._ctr[key] += 1
        return f"{key}.{self._ctr[key]}"

    def now(self) -> float:
        return self.env.now

    def at(self, t: float, fn: Callable[[], object]) -> None:
        """Run fn at simulated time t (or now, if t is in the past)."""
        def proc():
            if t > self.env.now:
                yield self.env.timeout(t - self.env.now)
            fn()
        self.env.process(proc())

    # ------------------------------------------------------------ provenance
    def _pnode(self, node_id: str, node_type: str) -> str:
        if node_id not in self.provenance._nodes:
            self.provenance.add_node(node_id, node_type)
        return node_id

    def _wnode(self, claim_id: str) -> str:
        k = len(self.world.fluents.get(claim_id, [])) - 1
        return self._pnode(f"W:{claim_id}:{max(k, 0)}", "world_version")

    def _pedge(self, edge_type: str, src: str, dst: str) -> None:
        if src in self.provenance._nodes and dst in self.provenance._nodes:
            self.provenance.add_edge(edge_type, src, dst)

    # ----------------------------------------------------------------- world
    def add_claim(self, claim_id: str, content: str, *, t: float = 0.0, e_origin: str = WORLD_GENESIS,
                  polarity: bool = True, predicate: str | None = None, **meta) -> str:
        self.world.add_claim(claim_id, content, t_from=t, e_origin=e_origin, polarity=polarity,
                             predicate=predicate, **meta)
        self._pred_index[predicate or claim_id].append(claim_id)
        effect = meta.get("effect") or {}
        if "deadline" in effect:
            self.deadline_claims[effect["deadline"]["task"]].append(claim_id)
        self._wnode(claim_id)
        return claim_id

    def change_claim(self, old_id: str, new_id: str, new_content: str, *, t: float, e_origin: str, **meta) -> str:
        """A world change that replaces one version of a predicate with
        another: the new claim becomes true at t and the old one stops
        holding (closed, never erased). Agents learn of it only through
        their own events; until then their H_i/B_i/C_i still reflect the old
        version (epistemic coupling)."""
        old = self.world.claims[old_id]
        old_w = self._wnode(old_id)
        self.world.supersede(old_id, old.content, args=old.args, polarity=False, t_from=t, e_origin=e_origin)
        self._pedge("superseded", old_w, self._wnode(old_id))
        self.add_claim(new_id, new_content, t=t, e_origin=e_origin, predicate=old.predicate, **meta)
        self._pedge("superseded", old_w, self._wnode(new_id))
        return new_id

    def claim_text(self, claim_id: str) -> str:
        c = self.world.claims.get(claim_id)
        return c.content if c else claim_id

    # ---------------------------------------------------------------- agents
    def add_person(self, agent_id: str, name: str | None = None, *, actor_type: str = "human",
                   style: str = "neutral", writer: Writer | None = None, reader: Reader | None = None,
                   domain: str | None = None, instantiate: bool = True) -> SimPerson | None:
        """Register an identity. `instantiate=False` (low-fidelity agents,
        mailing lists) skips the TinyPerson persona object; the agent still
        has a mailbox, ledgers and the same gate."""
        self.world.register_agent(agent_id)
        self.actor_types[agent_id] = actor_type
        self.names[agent_id] = name or agent_id
        self.styles[agent_id] = style
        self.domains[agent_id] = domain or self.domain
        self.mailboxes[agent_id] = Mailbox(agent_id)
        if writer is not None:
            self.writers[agent_id] = writer
        if reader is not None:
            self.readers[agent_id] = reader
        if actor_type == "automated" or not instantiate:
            return None
        display = name or agent_id
        if TinyPerson.has_agent(display):
            display = f"{display} ({agent_id})"
        person = SimPerson(agent_id, display, shares_with=[])
        self.agents[agent_id] = person
        return person

    def add_agent(self, profile, *, decision=None, writer: Writer | None = None, reader: Reader | None = None,
                  hawkes: bool = False, domain: str | None = None):
        """Register a full agent: identity, profile, and its life loop.
        Automated identities get no life loop (see simulator/engine/automated.py)."""
        from simulator.engine.life import AgentRuntime
        self.add_person(profile.agent_id, profile.name, actor_type=profile.actor_type, style=profile.style,
                        writer=writer, reader=reader, domain=domain)
        self.profiles[profile.agent_id] = profile
        for other in profile.relationships:
            self.address_book[profile.agent_id].add(other)
            self.phone_book[profile.agent_id].add(other)
        if profile.actor_type == "automated":
            return None
        rt = AgentRuntime(self, profile, decision, hawkes=hawkes)
        self.runtimes[profile.agent_id] = rt
        self.org_of[profile.agent_id] = profile.org
        return rt

    def add_lofi_agent(self, profile, params=None, *, decision=None, writer: Writer | None = None,
                       reader: Reader | None = None, domain: str | None = None):
        """Register a low-fidelity agent: the same identity, profile, mailbox
        and ledgers as a full agent, but no life loop and no persona object;
        it wakes when mail reaches it (simulator/engine/lofi.py)."""
        from simulator.engine.lofi import LofiParams, ReactiveAgent
        self.add_person(profile.agent_id, profile.name, actor_type=profile.actor_type, style=profile.style,
                        writer=writer, reader=reader, domain=domain, instantiate=False)
        self.profiles[profile.agent_id] = profile
        self.org_of[profile.agent_id] = profile.org
        for other in profile.relationships:
            self.address_book[profile.agent_id].add(other)
            self.phone_book[profile.agent_id].add(other)
        agent = ReactiveAgent(self, profile, params or LofiParams.from_layers(), decision)
        self.lofi[profile.agent_id] = agent
        return agent

    def add_list(self, list_id: str, name: str | None = None, *, subscribers=(), domain: str | None = None,
                 org: str | None = None) -> None:
        """A mailing list: an automated identity whose address expands to its
        subscribers at delivery. The list never reads or asserts; each
        subscriber acquires content only by reading its own copy."""
        self.add_person(list_id, name or list_id, actor_type="automated", style="list", domain=domain)
        self.org_of[list_id] = org
        self.lists[list_id] = list(dict.fromkeys(subscribers))
        for s in self.lists[list_id]:
            self.address_book[s].add(list_id)

    def fidelity(self, agent_id: str) -> str:
        if agent_id in self.lists:
            return "list"
        if self.actor_types.get(agent_id) == "automated":
            return "automated"
        if agent_id in self.runtimes:
            return "high"
        return "low" if agent_id in self.lofi else "none"

    def is_active(self, agent_id: str, t: float | None = None) -> bool:
        """Inside the agent's active window (D13); agents without one are active for the whole run."""
        w = self.active.get(agent_id)
        if w is None:
            return True
        t = self.env.now if t is None else t
        return (w[0] is None or t >= w[0]) and (w[1] is None or t < w[1])

    def in_book(self, agent_id: str, other: str, t: float | None = None) -> bool:
        """Whether `other` is a contact agent_id would start mail to now: people enter address books at
        active_from and leave them when a bounce reports them gone (D13)."""
        if other in self.known_gone.get(agent_id, ()):
            return False
        w = self.active.get(other)
        t = self.env.now if t is None else t
        return w is None or w[0] is None or t >= w[0]

    def _bounce(self, msg, r: str) -> None:
        """Mail to an inactive address: a delivery-status notice from the recipient domain's mail system to the
        sender (D13). Nothing is acquired by the recipient; the answer key records the failed delivery."""
        from simulator.engine.automated import AutomatedIdentity
        t, act = self.env.now, self.acts[msg.act_id]
        w = self.active.get(r, (None, None))
        reason = "address not found" if w[0] is not None and t < w[0] else "mailbox disabled"
        dom = self.domains.get(r, self.domain)
        self.bounces.append({"message_id": msg.message_id, "act_id": act.act_id, "sender": msg.sender,
                             "recipient": r, "t": t, "reason": reason})
        self.world.record(Event(f"bounce.{msg.message_id}.{r}", t, "EMAIL_BOUNCED", (msg.sender,), (r,), (),
                                (msg.sender,), causal_parent=f"act.{act.act_id}", channel="email",
                                act_id=act.act_id))
        if self.actor_types.get(msg.sender) == "automated" or msg.sender in self.lists:
            return  # lists and automated senders get no notice
        self.known_gone[msg.sender].add(r)
        b = self._bouncers.get(dom)
        if b is None:
            bid = "mailer_daemon_" + "".join(ch if ch.isalnum() else "_" for ch in dom.lower())
            b = self._bouncers[dom] = AutomatedIdentity(self, bid, "Mail Delivery System", domain=dom)
        content = f"Undeliverable: your message to {self.address(r)} could not be delivered ({reason})."

        def go(b=b, sender=msg.sender):
            cid = self.originate(b.id, content, kind="notice", category="routine")
            self.address_book[b.id].add(sender)
            b._send([sender], [cid], (), "routine", "bounce")
        self.at(t + 1.0, go)

    def promote(self, agent_id: str, *, decision=None, reason: str = "") -> None:
        """Instantiate a low-fidelity agent as a full agent from now on: an
        AgentRuntime on the same profile, ledgers and mailbox. Its unread mail
        is picked up by the life loop; pending reactive wake-ups are void."""
        from simulator.engine.life import AgentRuntime
        lo = self.lofi.get(agent_id)
        if lo is None or lo.promoted_at is not None:
            return
        t = self.env.now
        lo.promoted_at = t
        rt = AgentRuntime(self, lo.p, decision or self.promote_decision)
        rt.sent_to.update(lo.sent_to)
        rt.told = {k: set(v) for k, v in lo.told.items()}
        self.runtimes[agent_id] = rt
        self.promotions.append({"agent": agent_id, "t": t, "reason": reason})
        self.world.record(Event(f"promote.{agent_id}", t, "PROMOTED", (agent_id,), (), (), (agent_id,)))
        rt.start()

    def add_commitment(self, agent_id: str, kind: str, *, deadline: float | None = None, description: str = "",
                       counterpart: str | None = None, topics: tuple[str, ...] = (), weight: float = 0.6,
                       effort: int = 1, task: str | None = None, not_before: float | None = None,
                       source_event: str = "genesis", at: float | None = None) -> Commitment:
        c = Commitment(agent_id, kind, self.env.now if at is None else at, source_event,
                       commitment_id=self.nid("C", agent_id), deadline=deadline, task=task, counterpart=counterpart,
                       topics=tuple(topics), weight=weight, description=description, effort=effort,
                       data={"not_before": not_before} if not_before is not None else {})
        self.commitments.establish(c)
        return c

    # ------------------------------------------------------------- deadlines
    @staticmethod
    def _due(claim) -> float:
        return float(claim.effect["deadline"]["due"])

    def known_deadline(self, agent_id: str, c: Commitment, t: float) -> float | None:
        """The deadline agent_id KNOWS for c at t: the newest deadline-change
        claim for c's task in its own H_i(t), else the deadline it was given.
        Never the world's (epistemic coupling)."""
        if c.task and c.task in self.deadline_claims:
            known = [self.world.claims[x] for x in self.deadline_claims[c.task] if self.ledger.knows(agent_id, x, t)]
            if known:
                return self._due(max(known, key=lambda cl: cl.seq))
        return c.deadline

    def true_deadline(self, c: Commitment, t: float) -> float | None:
        if c.task and c.task in self.deadline_claims:
            holding = [self.world.claims[x] for x in self.deadline_claims[c.task] if self.world.holds(x, t)]
            if holding:
                return self._due(max(holding, key=lambda cl: cl.seq))
        return c.deadline

    def complete_commitment(self, c: Commitment, source_event: str, outcome: str = "done") -> None:
        t = self.env.now
        self.commitments.resolve_id(c.commitment_id, t, source_event, outcome=outcome)
        if outcome == "done":
            due = self.true_deadline(c, t)
            if due is not None and t > due and c.kind in ("task", "request"):
                self._record_miss(c, due, t)

    def _record_miss(self, c: Commitment, due: float, completed: float | None) -> None:
        unread = []
        for x in self.deadline_claims.get(c.task or "", []):
            for msg in self.messages.values():
                if x in self.acts[msg.act_id].claims and c.agent_id in self.acts[msg.act_id].recipients:
                    e = self.mailboxes[c.agent_id].entry(msg.message_id, "inbox")
                    if e is not None and e.delivered_at <= due and (e.read_at is None or e.read_at > due):
                        unread.append({"message_id": msg.message_id, "claim": x, "delivered_at": e.delivered_at,
                                       "read_at": e.read_at})
        known = self.known_deadline(c.agent_id, c, due)
        cause = "unread_deadline_change" if unread else ("known_deadline_differed" if known != due else "late")
        self.missed.append({"agent": c.agent_id, "commitment_id": c.commitment_id, "task": c.task,
                            "description": c.description, "true_due": due, "known_due_at_true_due": known,
                            "completed_at": completed, "cause": cause, "unread_updates": unread})

    def finalize(self) -> None:
        """End of run: every open task/request whose true deadline passed is missed."""
        if self.finalized:
            return
        self.finalized = True
        t = self.env.now
        for c in self.commitments.all():
            if c.resolved_at is None and c.kind in ("task", "request"):
                due = self.true_deadline(c, t)
                if due is not None and due < t:
                    self._record_miss(c, due, None)

    def run(self, until: float, *, plan_from: float | None = None) -> None:
        for rt in self.runtimes.values():
            rt.start()
        start = self.env.now if plan_from is None else plan_from
        for lo in self.lofi.values():
            lo.plan(start, until)
        self.env.run(until=until)

    def address(self, agent_id: str) -> str:
        local = self.__dict__.get("address_local", {}).get(agent_id) or agent_id.replace("_", ".")
        return f"{local}@{self.domains.get(agent_id, self.domain)}"

    def _channel_policy(self, agent_id: str, channel: str | None, recipients: tuple, at_time: float) -> bool:
        if channel is None:
            return True
        if channel == "news":
            return False  # only exogenous sources broadcast news; agents forward it on other channels
        if channel == "records":
            return all(agent_id in self.record_access.get(r, set()) for r in recipients)
        if channel == "talk":  # word of mouth reaches only people the teller knows personally (D9)
            p = self.profiles.get(agent_id)
            return p is not None and all(r in p.relationships for r in recipients)
        if self.open_addressing:
            return True
        book = self.phone_book[agent_id] if channel in ("call", "direct") else self.address_book[agent_id]
        org = self.org_of.get(agent_id) if channel not in ("call", "direct") else None
        # colleagues in the same organization find each other's address in the company directory
        return all(r in book or (org is not None and self.org_of.get(r) == org and r not in self.lists)
                   for r in recipients)

    # ----------------------------------------------------------- acquisition
    def acquire(self, agent_id: str, claim_id: str, t: float, *, source_event: str, mode: str,
                channel: str, source_agent: str | None = None, artifact: str | None = None,
                parents: tuple[str, ...] = (), confidence: float = 1.0) -> KnowledgeRecord:
        """Append one record to H_i(t), form or update the belief it
        supports, and mirror it into the provenance DAG."""
        first = not self.ledger.knows(agent_id, claim_id, t)
        rid = self.nid("r", agent_id)
        rec = KnowledgeRecord(agent_id=agent_id, fact_id=claim_id, learned_at=t, source_event=source_event,
                              source_agent=source_agent, source_artifact=artifact, confidence=confidence,
                              mode=mode, channel=channel, record_id=rid, parents=tuple(parents))
        self.ledger.observe(rec)
        self._pnode(rid, "acquisition")
        edge = {"testimony": "delivered", "derivation": "derived"}.get(mode, "observed")
        for p in parents:
            self._pedge(edge, p, rid)
        self._update_beliefs(rec)
        for listener in self.acquisition_listeners:
            listener(rec, first)
        rt = self.runtimes.get(agent_id)
        if rt is not None:
            rt.on_acquire(rec, first)
        if first and self.triggers:
            for trigger in self.triggers:
                trigger.maybe_fire(self, self.world, self.ledger, t)
        return rec

    def _update_beliefs(self, rec: KnowledgeRecord) -> None:
        agent, cid, t = rec.agent_id, rec.fact_id, rec.learned_at
        claim = self.world.claims.get(cid)
        conf = MODE_CONFIDENCE.get(rec.mode, 0.8) * rec.confidence
        bid = f"b.{rec.record_id}"
        if self.beliefs.current_belief(agent, cid, t) is None:
            self.beliefs.form(Belief(bid, agent, cid, conf, (rec.record_id,), t))
            self._pnode(bid, "belief")
            self._pedge("supported", rec.record_id, bid)
        if claim is None:
            return
        # Newer versions of the same predicate supersede older ones in B_i,
        # in world order, whichever arrives first.
        for other in self._pred_index.get(claim.predicate, []):
            if other == cid:
                continue
            ob = self.beliefs.current_belief(agent, other, t)
            if ob is None:
                continue
            if self.world.claims[other].seq < claim.seq:
                self.beliefs.revise(agent, ob.belief_id, "superseded", t, rec.source_event)
            else:
                mine = self.beliefs.current_belief(agent, cid, t)
                if mine is not None:
                    self.beliefs.revise(agent, mine.belief_id, "superseded", t, rec.source_event)
        effect = claim.effect or {}
        retracted = effect.get("retracts")
        if retracted:
            ob = self.beliefs.current_belief(agent, retracted, t)
            if ob is not None:
                self.beliefs.revise(agent, ob.belief_id, "retracted", t, rec.source_event)

    def give(self, agent_id: str, claim_id: str, t: float = 0.0, *, mode: str = "perception",
             channel: str = "direct") -> KnowledgeRecord:
        """Initial knowledge H_i(0) (or any scenario-authored direct grant)."""
        return self.acquire(agent_id, claim_id, t, source_event="genesis", mode=mode, channel=channel,
                            parents=(self._wnode(claim_id),))

    def originate(self, agent_id: str, content: str, *, kind: str = "plan", topics: tuple[str, ...] = (),
                  category: str = "routine", effect: dict | None = None, protected: str | None = None,
                  predicate: str | None = None) -> str:
        """An agent creates a claim (plan, decision, opinion, deliverable,
        personal fact): true in W from now, known to its author at creation."""
        t = self.env.now
        cid = self.nid(kind, agent_id)
        eid = f"orig.{cid}"
        self.add_claim(cid, content, t=t, e_origin=eid, kind=kind, topics=tuple(topics), category=category,
                       origin_agent=agent_id, effect=effect, protected=protected, predicate=predicate)
        self.world.record(Event(eid, t, "ORIGINATE", (agent_id,), (), (cid,), (agent_id,)))
        self._pnode(eid, "observation")
        self._pedge("caused", self._wnode(cid), eid)
        self.acquire(agent_id, cid, t, source_event=eid, mode="perception", channel="self", parents=(eid,))
        return cid

    # ------------------------------------------------------- legacy bridges
    def _process(self, event: Event) -> None:
        """Legacy events (GameMaster.originate, scheduler.seed): record, and
        let the listed witnesses perceive an exogenous event directly. No
        agent decide() activation: agents act from their life loop."""
        self.world.record(event)
        if event.event_type == "EXOGENOUS_EVENT":
            self._pnode(event.event_id, "observation")
            for f in event.facts:
                self._pedge("caused", self._wnode(f), event.event_id)
            for agent_id in event.visibility:
                for f in event.facts:
                    self.acquire(agent_id, f, event.timestamp, source_event=event.event_id, mode="perception",
                                 channel="direct", parents=(event.event_id,))
        for trigger in self.triggers:
            trigger.maybe_fire(self, self.world, self.ledger, event.timestamp)

    def dispatch_action(self, agent_id: str, action: dict, at_time: float, causal_parent: str) -> None:
        """Legacy SEND_MESSAGE proposals (Trigger effects written for the old
        scheduler) become email inform acts through the full pipeline."""
        if action["type"] != "SEND_MESSAGE":
            return super().dispatch_action(agent_id, action, at_time, causal_parent)
        self.submit(SemanticAct(act_id=self.nid("act", agent_id), sender=agent_id, to=(action["recipient"],),
                                speech_act="inform", claims=tuple(action["claimed_facts"]), intent="trigger",
                                note=causal_parent))

    # ------------------------------------------------------------------ acts
    def submit(self, act: SemanticAct) -> SemanticAct | None:
        """proposal -> Auth_Lambda -> channel. Returns the act if it went
        out, None if the gate rejected it or the email was dropped."""
        t = self.env.now
        act.t = t
        actor_type = self.actor_types.get(act.sender, "human")
        verdict = self.validator.check_act(act.sender, act.speech_act, act.claims, t, refs=act.refs,
                                           actor_type=actor_type, channel=act.channel, recipients=act.recipients)
        if not verdict.ok:
            act.status = "rejected"
            self.rejected.append({"act_id": act.act_id, "sender": act.sender, "t": t, "channel": act.channel,
                                  "speech_act": act.speech_act, "invalid": sorted(verdict.invalid),
                                  "unmentionable": sorted(verdict.unmentionable), "channel_ok": verdict.channel_ok})
            self.world.record(Event(f"reject.{act.act_id}", t, "ACT_REJECTED", (act.sender,), act.recipients,
                                    act.claims, (act.sender,), channel=act.channel, act_id=act.act_id))
            return None
        act.evidence = verdict.evidence
        if act.thread_id is None and act.in_reply_to in self.acts:
            act.thread_id = self.acts[act.in_reply_to].thread_id
        if act.channel == "email":
            if not self._send_email(act):
                return None
            if act.status == "queued":
                return act
        else:
            channel = self.channels.get(act.channel)
            if channel is None:
                raise NotImplementedError(f"channel {act.channel!r} is not installed")
            self._commit_act(act)
            channel.transmit(self, act)
            if "engagement" in self.behavior and act.channel == "email":  # v11: who has joined it
                from simulator.society import engagement as _EN
                _EN.note_send(self, act)
        return act

    def _commit_act(self, act: SemanticAct) -> None:
        t = act.t
        act.status = "sent" if act.status == "proposed" else act.status
        self.acts[act.act_id] = act
        self._pnode(act.act_id, "assertion")
        for ids in act.evidence.values():
            for rid in ids:
                self._pedge("supported", rid, act.act_id)
        self.world.record(Event(f"act.{act.act_id}", t, f"ACT_{act.channel.upper()}", (act.sender,), act.recipients,
                                act.claims, (act.sender,), causal_parent=act.in_reply_to, channel=act.channel,
                                act_id=act.act_id))
        self._close_on_send(act)
        if act.speech_act in OBLIGATING_ACTS and act.channel in ("email", "chat") and act.to \
                and act.intent != "follow_up":
            due = (act.task or {}).get("due")
            self.commitments.establish(Commitment(
                act.sender, "awaiting_reply", t, f"act.{act.act_id}", commitment_id=self.nid("C", act.sender),
                deadline=due if due is not None else t + FOLLOW_UP_AFTER, counterpart=act.to[0],
                topics=act.topics, weight=0.3, description=f"awaiting reply to {act.speech_act}", ref_act=act.act_id))
        for listener in self.act_listeners:
            listener(act)

    def _close_on_send(self, act: SemanticAct) -> None:
        if act.in_reply_to is None:
            return
        for c in self.commitments.C(act.sender, act.t):
            if c.ref_act != act.in_reply_to:
                continue
            if c.kind in ("question", "request") and act.speech_act in CLOSING_ACTS:
                self.commitments.resolve_id(c.commitment_id, act.t, f"act.{act.act_id}",
                                            outcome="declined" if act.speech_act == "decline" else "done")
            elif c.kind == "request" and act.speech_act == "accept":
                c.data["accepted"] = act.t
            elif c.kind == "rsvp" and act.speech_act in ("accept", "decline"):
                self.commitments.resolve_id(c.commitment_id, act.t, f"act.{act.act_id}", outcome=act.speech_act)

    # ----------------------------------------------------------------- email
    def _render_context(self, act: SemanticAct, attempt: int, parent: Message | None,
                        forwarded: Message | None, avoid: tuple[str, ...] = (), writer=None,
                        stress: tuple[str, ...] = ()) -> RenderContext:
        cal = self.calendar
        claim_text = {c: self.claim_text(c) for c in (*act.claims, *act.refs)}
        quoted = forwarded or parent
        voice, examples = None, ()
        if getattr(writer, "wants_voice", False) and not (getattr(writer, "voice_humans_only", False)
                                                          and self.actor_types.get(act.sender) != "human"):
            voice = self.voice_of(act.sender)
            if getattr(writer, "wants_examples", True):
                examples = self.own_examples(act.sender, act.act_id, writer.name)
        ps = man = None
        if ("writer_context" in self.behavior and getattr(writer, "wants_voice", False)
                and act.sender in self.profiles and self.actor_types.get(act.sender, "human") == "human"):
            from simulator.slots import persona as _PS  # v14: snapshot at commit (deferred render), else now
            personas = self.__dict__.setdefault("personas", {})
            ps = personas.get(act.act_id)
            if ps is None:
                ps = personas[act.act_id] = _PS.persona(self, act)
            live = getattr(writer, "chat", None) is not None and getattr(writer, "url", None)
            if live or self.__dict__.get("manner_file") is not None:  # the manner file wins (persona.manner)
                man = _PS.manner(self, act.sender, ps, chat=writer.chat if live else None,
                                 url=getattr(writer, "url", None), model=getattr(writer, "model", None),
                                 seed=self.run_seed)
        return RenderContext(
            act=act, sender_name=self.names.get(act.sender, act.sender),
            recipient_names=[self.names.get(r, r) for r in act.to], claim_text=claim_text,
            style=self.styles.get(act.sender, "neutral"), parent=parent, forwarded=forwarded,
            when=(cal.describe if cal is not None else (lambda t: f"t={t:.0f}")), attempt=attempt,
            quoted_sender_name=self.names.get(quoted.sender, quoted.sender) if quoted else "", avoid=tuple(avoid),
            stress=tuple(stress),
            voice=voice, own_examples=examples, run_seed=self.run_seed, voice_params=self.voice_params,
            persona=ps, manner=man)

    def voice_of(self, agent_id: str) -> dict:
        """The agent's writing voice (slots.writer.draw_voice), drawn once from its own derived stream."""
        v = self.voices.get(agent_id)
        if v is None:
            pr = self.profiles.get(agent_id)
            writing = (getattr(pr, "society", None) or {}).get("writing") if pr is not None else None
            v = self.voices[agent_id] = draw_voice(self.run_seed, agent_id, self.styles.get(agent_id, "neutral"),
                                                   self.voice_params, writing=writing)
        return v

    def own_examples(self, agent_id: str, act_id: str, writer_name: str) -> tuple[str, ...]:
        """The sender's own last k emails before `act_id` written by `writer_name` (its voice examples),
        own words only (quotes cut), truncated, oldest first. Only the sender's simulated mail."""
        k = int(self.voice_params.get("examples", 0) or 0)
        if k <= 0:
            return ()
        sent = self.sent_by.get(agent_id, [])
        try:
            idx = sent.index(act_id)
        except ValueError:
            idx = len(sent)
        words = int(self.voice_params.get("example_words", 80))
        out: list[str] = []
        for prev in reversed(sent[max(0, idx - 50):idx]):
            msg = self._message_of(prev)
            if msg is None or msg.writer != writer_name:
                continue
            text = " ".join(own_text(msg.body).split()[:words])
            if text:
                out.append(text)
            if len(out) == k:
                break
        return tuple(reversed(out))

    # ------------------------------------------------------ send-time audit
    def evidence_at(self, agent_id: str, t: float, act_id: str | None = None) -> frozenset[str]:
        """The sender's evidence at send time: H_i(t) | B_i(t) from the ledgers as of t (knowledge
        records learned at or before t, beliefs active at t; originated plans and personal facts are
        acquired by their author at creation, so they are in H). If the act was sent while the audit was
        on, the snapshot taken at the send event is used, so a render after the run (deferred_render)
        sees exactly what the sequential gate saw, records learned later at the same t excluded."""
        if act_id is not None and act_id in self._evidence_at_send:
            return self._evidence_at_send[act_id]
        return frozenset(self.ledger.H(agent_id, t)) | frozenset(self.beliefs.B(agent_id, t))

    def closed_world_check(self, act: SemanticAct, body: str, t: float, *, attempt=None,
                           mode: str = "sequential") -> dict:
        """Check a rendered email against its sender's evidence at send time t. Every substantive
        factual point must be covered by an authorized claim; any other point is labeled by the
        validator from W and H_i(t) | B_i(t): (i) leak, (ii) fabrication, (iii) supported but not
        authorized. (i) and (ii) fail the check, (iii) fails unless `audit_allow_supported`; a judge
        error fails it too. Every call is logged (answer_key/sendtime_audit.jsonl). Called by
        _send_email and by deferred_render, so both modes give the same verdict."""
        own = strip_markers(own_text(body)).strip()
        auth_ids = list(dict.fromkeys((*act.claims, *act.refs)))
        authorized = [(c, self.claim_text(c)) for c in auth_ids] + self.act_payload_items(act)
        ev_ids = self.evidence_at(act.sender, t, act.act_id)
        evidence = [(c, self.claim_text(c)) for c in sorted(ev_ids - set(auth_ids)) if c in self.world.claims]
        catalog = {c: cl.content for c, cl in self.world.claims.items()}
        quoted = self._message_of(act.forward_of) or self._message_of(act.in_reply_to)
        res = self.leak_judge.check(own, authorized, evidence,
                                    {"act_id": act.act_id, "attempt": attempt, "sender": act.sender, "t": t,
                                     "catalog": catalog, "identity": self.identity_items(act),
                                     "quoted": strip_markers(quoted.body) if quoted is not None else None})
        points, flagged = [], []
        for p in res.get("points", []):
            row = dict(p)
            if p.get("status") not in NOT_FLAGGED:
                row.update(label_point(p.get("text", ""), evidence_ids=ev_ids, world_text=catalog,
                                       holds=lambda c: self.world.holds(c, t),
                                       supported_by=p.get("source") if p.get("status") == "supported" else None))
                if row["label"] in FAILING or (row["label"] == SUPPORTED and not self.audit_allow_supported):
                    flagged.append(p.get("text", ""))
            points.append(row)
        ok = not flagged and not res.get("error")
        entry = {"act_id": act.act_id, "sender": act.sender, "t": t, "mode": mode, "attempt": attempt,
                 "judge": getattr(self.leak_judge, "name", "?"), "speech_act": act.speech_act,
                 "authorized": auth_ids, "n_evidence": len(evidence), "ok": ok, "flagged": flagged,
                 "points": points, "labels": [CODE[p["label"]] for p in points if "label" in p],
                 "error": res.get("error"), "prompt": res.get("prompt"), "raw": res.get("raw")}
        self.sendtime_audit.append(entry)
        return {"ok": ok, "flagged": flagged, "labels": entry["labels"], "error": res.get("error")}

    def act_payload_items(self, act: SemanticAct) -> list[tuple[str, str]]:
        """The act's own content beyond its claims, as authorized items for the send-time check: a
        request's ask and due time and a proposal's meeting, as the writer was given them. The email
        makes this request or proposal; restating it states no world fact."""
        when = self.calendar.describe if self.calendar is not None else (lambda x: f"t={x:.0f}")
        out = []
        task = act.task or {}
        if task.get("noun"):
            due = task.get("due")
            out.append((f"task:{act.act_id}", f"The sender asks the recipient for {task['noun']}"
                        + (f" by {when(due)}." if due is not None else ".")))
        m = act.meeting or {}
        if m.get("start") is not None:
            who = ", ".join(self.names.get(a, a) for a in m.get("attendees", ()))
            out.append((f"meeting:{act.act_id}", f"The sender proposes a meeting on {when(m['start'])}"
                        + (f" for {int(m['duration'])} minutes" if m.get("duration") else "")
                        + (f" with {who}" if who else "") + "."))
        return out

    def identity_items(self, act: SemanticAct) -> list[str]:
        """What every sender knows about the exchange itself: its own name, role, department and
        organization (its signature) and whom it writes to, in the words the writer is given
        (slots/persona.py). A point that only gives these is form."""
        from simulator.slots import persona as _PS
        me = self.names.get(act.sender, act.sender)
        out = [f"The sender is {me}."]
        pr = self.profiles.get(act.sender)
        if pr is not None:
            f = _PS.sender_fields(self, act.sender)
            for label, v in (("title", f.get("title")), ("department", _PS._dept(pr)),
                             ("organization", f.get("organization")), ("city", pr.city)):
                if v and v != "staff":
                    out.append(f"{me}'s {label} is {v}.")
        for r in act.recipients:
            rp = self.profiles.get(r)
            org = f" of {_PS._org_name(self, rp.org)}" if rp is not None and rp.org else ""
            out.append(f"The email goes to {self.names.get(r, r)}{org}.")
        return out

    def wellformed_names(self) -> frozenset[str]:
        """Tokens of the world's own names and claim texts (people, organizations, places in claims), which
        the well-formedness gate accepts as written."""
        n = len(self.world.claims)
        if self._wf_names is None or self._wf_names[0] != n:
            texts = [p.name for p in self.profiles.values()] + [getattr(p, "org", None) or "" for p in self.profiles.values()]
            texts += [str(getattr(p, "city", None) or "") for p in self.profiles.values()]
            texts += [cl.content for cl in self.world.claims.values()]
            self._wf_names = (n, WF.name_tokens(texts))
        return self._wf_names[1]

    def wellformed_check(self, rendered, verdict: dict) -> dict:
        """Fail a non-template render whose own text (channels.email.own_text: cut at a quote header, quoted
        lines and claim tags removed) is not language
        (epistemics/wellformed.py: word shapes, script, run length, repetition loops)."""
        if not self.wellformed_gate or rendered.writer == self.certified_writer.name or not verdict.get("ok"):
            return verdict
        wf = WF.check(own_text(strip_markers(rendered.body or "")), self.wellformed_names())
        if wf["ok"]:
            return verdict
        return {**verdict, "ok": False, "malformed": wf["reasons"], "wellformed": wf}

    def conveyance_check(self, act: SemanticAct, rendered, verdict: dict) -> dict:
        """D4: email carries no misunderstanding, so a non-template render must state every claim the
        act intends (the harness record). The conveyance reader reads it neutrally with the intended
        claims plus up to two decoys from the sender's other knowledge; a missing claim fails the
        attempt and the writer rewrites. Template renders state the claims by construction."""
        if (self.conveyance_reader is None or rendered.writer == self.certified_writer.name
                or not verdict.get("ok") or not act.claims):
            return {**verdict, "conveys": None if self.conveyance_reader is None else True}
        intended = [(c, self.claim_text(c)) for c in act.claims]
        rng = random.Random(f"{self.run_seed}:conveys:{act.act_id}")
        pool = sorted(c for c in self.ledger.H(act.sender, act.t) if c not in act.claims and c in self.world.claims)
        decoys = [(c, self.claim_text(c)) for c in rng.sample(pool, min(2, len(pool)))]
        res = self.conveyance_reader.conveys(rendered.subject, rendered.body, act.act_id, intended, decoys)
        out = {**verdict, "conveys": res["ok"], "conveys_missing": res["missing"]}
        if not res["ok"]:
            out["ok"] = False
        return out

    def gate_attempt(self, act: SemanticAct, rendered, verdict: dict, t: float, *, attempt,
                     mode: str = "sequential") -> dict:
        """Add the send-time check to a surface-audit verdict for a non-certified render. Returns the
        verdict with `sendtime_ok`/`sendtime_flagged`/`sendtime_labels`; a failed check fails it."""
        if self.leak_judge is None or rendered.writer == self.certified_writer.name or not verdict.get("ok"):
            return verdict
        cw = self.closed_world_check(act, rendered.body, t, attempt=attempt, mode=mode)
        out = {**verdict, "sendtime_ok": cw["ok"], "sendtime_flagged": cw["flagged"],
               "sendtime_labels": cw["labels"]}
        if not cw["ok"]:
            out["ok"] = False
        return out

    def typeset(self, sender: str, r: Rendered) -> Rendered:
        """The medium's typographic convention (channels/typography.py) on the sender's own text and subject:
        writing.typography_by_org for the sender's organization, else writing.typography. Applied to the render
        that is sent, after every check (a convention changes characters, never a statement)."""
        conv = self.typography_by_org.get(self.org_of.get(sender)) or self.typography
        if not conv:
            return r
        return replace(r, subject=TY.typeset_own(r.subject or "", conv) if r.subject else r.subject,
                       body=TY.typeset_own(r.body or "", conv))

    def check_render(self, act: SemanticAct, r: Rendered, t: float, *, attempt, mode: str = "sequential") -> dict:
        """Every gate on one render: surface audit, empty body, well-formedness, conveyance, send-time check."""
        verdict = audit(self.extractor.extract(r.body), set(act.claims), set(act.refs))
        if not (r.body or "").strip():
            verdict = {**verdict, "ok": False, "empty": True}
        verdict = self.wellformed_check(r, verdict)
        verdict = self.conveyance_check(act, r, verdict)
        verdict = self.gate_attempt(act, r, verdict, t, attempt=attempt, mode=mode)
        return self.filler_check(act, r, verdict)

    def filler_check(self, act: SemanticAct, rendered, verdict: dict) -> dict:
        """H12: fail a non-template draft that carries stand-alone acknowledgement filler ("Gotcha.", "Noted.",
        "Good!") that is not the act's content (slots/writer.filler_sentences); repair strikes it by deletion and
        every gate runs again."""
        if not self.filler_gate or rendered.writer == self.certified_writer.name or not verdict.get("ok"):
            return verdict
        hits = filler_sentences(own_text(strip_markers(rendered.body or "")), act.speech_act)
        if not hits:
            return verdict
        return {**verdict, "ok": False, "malformed": list(verdict.get("malformed") or ()) + ["filler"],
                "filler": hits}

    def _repair_conveys(self, act: SemanticAct, r: Rendered, after: dict) -> bool:
        """A repaired draft commits only if it conveys every claim the act intends: the conveyance reader's
        verdict on the repaired text when a reader is set, else every intended claim is found in the sender's
        own text (verbatim or by the send-time claim matcher). A claim the draft already lacked is not excused --
        deletion cannot add it, so the act is regenerated instead."""
        if after.get("conveys") is not None:
            return bool(after["conveys"])
        own = own_text(r.body or "")
        flat = " ".join(own.split()).lower()
        lines = [ln for ln in re.split(r"(?<=[.!?])\s+|\n", own) if ln.strip()]
        for c in act.claims:
            text = self.claim_text(c)
            if not text:
                return False
            if " ".join(text.split()).lower().rstrip(".") in flat:
                continue
            if not any(match_claim(ln, {c: text})[0] == c for ln in lines):
                return False
        return True

    def repair(self, r: Rendered, verdict: dict, act: SemanticAct | None = None) -> Rendered | None:
        """Repair a failed render by deletion only: strike the sender's own lines that the send-time check
        flagged (an unauthorized statement) or that hold an unfilled value slot, and the stand-alone filler
        sentences (H12; with the act). Deleting text adds no fact, and the repaired render goes through every gate
        again (conveyance catches a struck intended claim).
        None when the failure is not one deletion can fix (empty, garbled, missing claim) or nothing is struck."""
        malformed = set(verdict.get("malformed") or ())
        if (verdict.get("empty") or verdict.get("conveys") is False or malformed - {"slot", "filler"}
                or verdict.get("extra_asserted") or verdict.get("extra_mentioned")):
            return None
        flagged = [" ".join(x.split()) for x in verdict.get("sendtime_flagged") or () if x and x.strip()]
        if not flagged and not malformed:
            return None
        body = r.body or ""
        m = _QUOTE_HEAD.search(body)
        own, rest = (body[: m.start()], body[m.start():]) if m else (body, "")
        fill = list(verdict.get("filler") or ())
        if act is not None and self.filler_gate:
            fill += [x for x in filler_sentences(own_text(strip_markers(own)), act.speech_act) if x not in fill]
        kept, struck = [], 0
        for line in own.splitlines():
            flat = " ".join(line.split())
            if flat and (any(f == flat or f in flat for f in flagged) or WF.has_slot(line)):
                struck += 1
                continue
            for f in fill:  # a filler sentence goes; the rest of its line stays
                if f and f in line:
                    line = line.replace(f, "", 1)
                    struck += 1
            if flat and not re.sub(r"[\s,;:.!?-]+", "", line):
                continue
            kept.append(re.sub(r"  +", " ", line).strip() if line.strip() != flat else line)
        if not struck or not any(x.strip() for x in kept):
            return None
        if fill and not any(len(x.split()) >= 4 or (len(x.split()) >= 2 and x.strip()[-1:] in ".?")
                            for x in kept):
            return None  # only a greeting and a sign-off would be left: not an email; regenerate instead
        text = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip() + "\n"
        return replace(r, body=text + (("\n" + rest) if rest else ""),
                       meta={**(r.meta or {}), "repair": {"struck_lines": struck}})

    def compose(self, act: SemanticAct, writer, parent: Message | None, forwarded: Message | None, t: float,
                *, mode: str = "sequential", n_attempts: int | None = None):
        """Write one act: attempts by `writer` (each failed attempt is first repaired by deletion, then
        regenerated with the flagged statements to avoid), then the certified template in the sender's own
        voice and form, then the plain certified template. Returns (render or None, attempts, outcome)."""
        attempts, avoid, stress = [], [], []
        for attempt in range(self.max_regenerations + 1 if n_attempts is None else n_attempts):
            r = writer.render(self._render_context(act, attempt, parent, forwarded, tuple(avoid), writer=writer,
                                                   stress=tuple(stress)))
            verdict = self.check_render(act, r, t, attempt=attempt, mode=mode)
            attempts.append({"writer": r.writer, "attempt": attempt, **verdict})
            if verdict.get("conveys") is False:  # the draft that did not convey, for the answer key's audit only
                attempts[-1]["draft"] = (r.body or "")[:CONVEYS_DRAFT_CHARS]
            if verdict["ok"]:
                return self.typeset(act.sender, r), attempts, "committed"
            fixed = self.repair(r, verdict, act) if writer is not self.certified_writer else None
            if fixed is not None:
                v2 = self.check_render(act, fixed, t, attempt=attempt, mode=mode)
                attempts.append({"writer": r.writer, "attempt": attempt, "repair": fixed.meta["repair"], **v2})
                if v2["ok"] and self._repair_conveys(act, fixed, v2):
                    return self.typeset(act.sender, fixed), attempts, "committed"
                avoid.extend(x for x in v2.get("sendtime_flagged", ()) if x not in avoid)
            avoid.extend(x for x in verdict.get("sendtime_flagged", ()) if x not in avoid)
            if verdict.get("conveys") is False:  # name the facts the draft failed to convey in the next attempt
                for c in verdict.get("conveys_missing") or ():
                    text = self.claim_text(c) if c in act.claims else str(c)
                    if text and text not in stress:
                        stress.append(text)
        if writer is self.certified_writer:
            return None, attempts, "dropped"
        allowed_assert, allowed_mention = set(act.claims), set(act.refs)
        for voiced in (True, False):  # the fallback keeps the person's voice and form; plain only if that fails
            ctx = self._render_context(act, 0, parent, forwarded,
                                       writer=self.certified_writer if voiced else None)
            if voiced and ctx.voice is None:
                continue
            r = self.certified_writer.render(ctx)
            verdict = audit(self.extractor.extract(r.body), allowed_assert, allowed_mention)
            attempts.append({"writer": r.writer, "attempt": "fallback", "voiced": voiced, **verdict})
            if verdict["ok"]:
                return self.typeset(act.sender, r), attempts, "fallback"
        return None, attempts, "dropped"

    def _send_email(self, act: SemanticAct) -> bool:
        t = act.t
        parent = self._message_of(act.in_reply_to)
        forwarded = self._message_of(act.forward_of)
        writer = self.writers.get(act.sender, self.default_writer)
        if self.leak_judge is not None:
            self._evidence_at_send[act.act_id] = self.evidence_at(act.sender, t)
        rendered, attempts, outcome = self.compose(act, writer, parent, forwarded, t)
        self.audit_log.append({"act_id": act.act_id, "sender": act.sender, "t": t, "outcome": outcome,
                               "attempts": attempts})
        if rendered is None:
            act.status = "dropped"
            self.world.record(Event(f"drop.{act.act_id}", t, "ACT_DROPPED", (act.sender,), act.recipients,
                                    act.claims, (act.sender,), channel="email", act_id=act.act_id))
            return False
        act.composed_at = t
        if act.decided_at is None:
            act.decided_at = t
        if "outbox" in getattr(self, "behavior", ()):
            from simulator.society import sending as _SD
            ts = _SD.send_time(self, act)
            if ts > t:  # held: written now, sent at the sender's chosen time
                drafted = _SD.drafted_commitments(self, act)
                for c in drafted:
                    c.data["drafted"] = act.act_id
                act.status = "queued"
                self.outbox[act.act_id] = act
                self.at(ts, lambda: self._release(act, rendered, parent, drafted))
                return True
        return self._post_email(act, rendered, parent)

    def _release(self, act: SemanticAct, rendered, parent: Message | None, drafted: list) -> None:
        """A held email at its send time: out as written, or withdrawn (society/sending.py)."""
        from simulator.society import sending as _SD
        self.outbox.pop(act.act_id, None)
        for c in drafted:
            c.data.pop("drafted", None)
        t = self.env.now
        if _SD.withdraw(self, act, drafted) or not self.is_active(act.sender, t):
            act.status = "withdrawn"
            self.world.record(Event(f"withdraw.{act.act_id}", t, "ACT_WITHDRAWN", (act.sender,), act.recipients,
                                    act.claims, (act.sender,), channel="email", act_id=act.act_id))
            return
        act.status, act.t = "proposed", t
        self._post_email(act, rendered, parent)

    def _post_email(self, act: SemanticAct, rendered, parent: Message | None) -> bool:
        t = act.t
        mid = f"<{self.nid('m', act.sender).split('.', 1)[1]}@{self.domains.get(act.sender, self.domain)}>"
        thread_id = parent.thread_id if parent is not None else mid
        msg = Message(
            message_id=mid, act_id=act.act_id, sender=act.sender, to=act.to, cc=act.cc, subject=rendered.subject,
            body=rendered.body, date=t, thread_id=thread_id,
            in_reply_to=parent.message_id if parent is not None else None,
            references=(*parent.references, parent.message_id) if parent is not None else (),
            writer=rendered.writer,
            meta={"speech_act": act.speech_act, "task": act.task, "meeting": act.meeting, "topics": list(act.topics),
                  "category": act.category, "forward": act.forward_of is not None,
                  "decided_at": act.decided_at, "composed_at": act.composed_at,
                  # the harness record of what the message conveys (D1): never in the text
                  "claims": list(act.claims), "refs": list(act.refs),
                  **({"headers": rendered.meta["headers"]} if (rendered.meta or {}).get("headers") else {})},
            warmup=t < self.warmup_end)
        self.messages[mid] = msg
        self.sent_by[act.sender].append(act.act_id)
        act.message_id, act.thread_id = mid, thread_id
        self.mailboxes[act.sender].add(mid, "sent", t)
        for r in act.recipients:
            act.receptions[r] = Reception(r, role="to" if r in act.to else "cc")
        self._commit_act(act)
        self.at(t + self.transport_delay, lambda: self._deliver_email(msg))
        return True

    def _message_of(self, act_id: str | None) -> Message | None:
        if act_id is None or act_id not in self.acts:
            return None
        mid = self.acts[act_id].message_id
        return self.messages.get(mid) if mid else None

    def _deliver_email(self, msg: Message) -> None:
        t = self.env.now
        act = self.acts[msg.act_id]
        targets: list[tuple[str, str | None]] = []
        for r in act.recipients:
            targets.append((r, None))
            for s in self.lists.get(r, ()):  # a list address expands to its subscribers
                targets.append((s, r))
        done = set()
        for r, via in targets:
            box = self.mailboxes.get(r)
            if box is None or r in done or (via is not None and (r == msg.sender or r in act.recipients)):
                continue
            done.add(r)
            if "engagement" in self.behavior:  # v11: what each person has seen of a conversation
                from simulator.society import engagement as _EN
                _EN.note_delivery(self, r, act)
            if not self.is_active(r, t):
                if via is None:
                    self._bounce(msg, r)
                continue  # a list silently skips inactive members
            tab = "primary"
            if "inbox_triage" in getattr(self, "behavior", ()):
                from simulator.society import inbox as IB
                IB.note_delivery(self, r, msg)  # the mailbox's own history of this sender
                if "priority_inbox" in self.behavior:  # the recipient's mail client files it
                    tab = IB.client_folder(self, r, msg)
            box.add(msg.message_id, "inbox", t, tab=tab)
            if via is not None:
                act.receptions[r] = Reception(r, role="list")
            act.receptions[r].t_received = t
            self.world.record(Event(f"deliver.{msg.message_id}.{r}", t, "EMAIL_DELIVERED", (msg.sender,), (r,), (),
                                    (r,), causal_parent=f"act.{act.act_id}", channel="email", act_id=act.act_id))
            if tab == "other":  # out of sight: no notification, no triage, until its owner looks into Other
                IB.filed_other(self, r)
                continue
            rt = self.runtimes.get(r)
            if rt is not None:
                rt.on_mail(msg)
            elif r in self.lofi:
                self.lofi[r].on_mail(msg, via)

    def reader_view(self, agent_id: str, t: float) -> ReaderView:
        return ReaderView(agent_id=agent_id, known=self.ledger.H(agent_id, t), believed=self.beliefs.B(agent_id, t),
                          commitments=self.commitments.C(agent_id, t),
                          claim_text=lambda c: self.claim_text(c) if self.ledger.knows(agent_id, c, t) else None,
                          implicatures=self.implicatures,
                          record_text=lambda c: self.claim_text(c) if c in self.world.claims else None)

    def read_message(self, agent_id: str, message_id: str):
        """The recipient reads one delivered message: its reader slot turns
        the text into understood and inferred claims plus any other
        statements it took away, which enter H_i(t) now (not at delivery).
        The world state records what the agent understood and nothing about
        what it should have understood (D3). Returns the ReadResult, or None
        if the message is not an unread inbox entry of this agent."""
        box = self.mailboxes.get(agent_id)
        entry = box.entry(message_id, "inbox") if box else None
        if entry is None or entry.read_at is not None:
            return None
        t = self.env.now
        msg = self.messages[message_id]
        act = self.acts[msg.act_id]
        reader = self.readers.get(agent_id, self.default_reader)
        res = reader.read(msg, self.reader_view(agent_id, t))
        entry.read_at = t
        rev = self.nid("read", agent_id)
        self.world.record(Event(rev, t, "EMAIL_READ", (agent_id,), (msg.sender,), tuple(res.understood), (agent_id,),
                                causal_parent=f"act.{act.act_id}", channel="email", act_id=act.act_id))
        self._pnode(rev, "observation")
        self._pedge("delivered", act.act_id, rev)
        understood_recs, understood_ids = [], []
        for c in res.understood:
            if c not in self.world.claims:
                res.other.append((c, f"(unrecognized reference) {c}"))
                continue
            rec = self.acquire(agent_id, c, t, source_event=rev, mode="testimony", channel="email",
                               source_agent=msg.sender, artifact=message_id, parents=(act.act_id,))
            understood_recs.append(rec.record_id)
            understood_ids.append(c)
        for about, content in res.other:
            cid = self.register_reading(agent_id, about, content, t, rev, act)
            understood_ids.append(cid)
            self.acquire(agent_id, cid, t, source_event=rev, mode="testimony", channel="email",
                         source_agent=msg.sender, artifact=message_id, parents=(act.act_id,))
        inferred = []
        for c in res.inferred:
            if c in self.world.claims:
                self.acquire(agent_id, c, t, source_event=rev, mode="derivation", channel="email",
                             artifact=message_id, parents=tuple(understood_recs) or (act.act_id,))
                inferred.append(c)
        rec = act.receptions.setdefault(agent_id, Reception(agent_id))
        rec.t_read, rec.read_event = t, rev
        rec.understood = tuple(understood_ids)
        rec.mentioned, rec.inferred = tuple(res.mentioned), tuple(inferred)
        rec.perceived_act = res.perceived_act
        self.address_book[agent_id].update({msg.sender, *msg.to, *msg.cc} - {agent_id})
        self._obligations_on_read(agent_id, act, res, rev, rec.role, message_id)
        self.read_log.append({"agent": agent_id, "message_id": message_id, "t": t, "reader": res.reader,
                              "understood": list(rec.understood), "inferred": inferred})
        return res

    def register_reading(self, agent_id: str, about: str | None, content: str, t: float, read_event: str,
                         act: SemanticAct) -> str:
        """A statement a reader took away that matches no existing claim
        becomes a proposition originating at the reading event (D3). The
        reader now holds it, with provenance; nothing labels it a
        misunderstanding. It is not a fact of W (W holds it false), so it is
        in the reader's H and never in K*; whether a later evaluation calls
        it a distortion, a leak or a fabrication is decided post hoc."""
        cid = self.nid("reading", agent_id)
        base = self.world.claims.get(about) if about else None
        self.add_claim(cid, content, t=t, e_origin=read_event, polarity=False, kind=base.kind if base else "fact",
                       topics=base.topics if base else act.topics, category=base.category if base else act.category,
                       predicate=base.predicate if base else None)
        return cid

    def _obligations_on_read(self, agent_id: str, act: SemanticAct, res, read_event: str, role: str,
                             message_id: str) -> None:
        t = self.env.now
        perceived = res.perceived_act
        if perceived in OBLIGATING_ACTS and role == "to":
            task = res.task or {}
            self.commitments.establish(Commitment(
                agent_id, perceived, t, read_event, commitment_id=self.nid("C", agent_id), deadline=task.get("due"),
                task=task.get("task_id"), counterpart=act.sender, topics=act.topics,
                weight=0.6 if perceived == "request" else 0.5, description=task.get("noun") or perceived,
                ref_act=act.act_id, effort=int(task.get("effort", 1)), data={"message_id": message_id,
                                                                              "noun": task.get("noun")}))
        if perceived == "propose" and role == "to" and res.meeting:
            self.commitments.establish(Commitment(
                agent_id, "rsvp", t, read_event, commitment_id=self.nid("C", agent_id),
                deadline=res.meeting.get("start"), counterpart=act.sender, topics=act.topics, weight=0.4,
                description="reply to meeting invitation", ref_act=act.act_id,
                data={"meeting": res.meeting, "message_id": message_id}))
        if act.in_reply_to is not None and perceived in (*CLOSING_ACTS, "accept"):
            for c in self.commitments.C(agent_id, t):
                if c.kind == "awaiting_reply" and c.ref_act == act.in_reply_to:
                    if perceived == "accept" and (self.acts[act.in_reply_to].speech_act == "request"):
                        c.data["accepted"] = t
                        continue
                    self.commitments.resolve_id(c.commitment_id, t, read_event, outcome="answered")

    # ---------------------------------------------------------------- audits
    def uar_report(self) -> dict:
        """Unsupported-assertion check over everything that went out: every
        claim each sent email's text asserts (by the extractor) must be
        authorized for its sender at send time, and every mention must be
        mentionable; every background act's claims likewise."""
        n_msgs = n_claims = 0
        unsupported: list[dict] = []
        for msg in self.messages.values():
            act = self.acts[msg.act_id]
            ext = self.extractor.extract(msg.body)
            n_msgs += 1
            n_claims += len(ext.asserted)
            v = self.validator.check_act(msg.sender, act.speech_act, ext.asserted, msg.date, refs=ext.mentioned,
                                         actor_type=self.actor_types.get(msg.sender, "human"))
            if not v.ok:
                unsupported.append({"message_id": msg.message_id, "invalid": sorted(v.invalid),
                                    "unmentionable": sorted(v.unmentionable)})
        for act in self.acts.values():
            if act.channel == "email":
                continue
            n_claims += len(act.claims)
            v = self.validator.check_act(act.sender, act.speech_act, act.claims, act.t, refs=act.refs,
                                         actor_type=self.actor_types.get(act.sender, "human"))
            if not v.ok:
                unsupported.append({"act_id": act.act_id, "invalid": sorted(v.invalid)})
        return {"messages": n_msgs, "asserted_claims": n_claims, "unsupported": len(unsupported),
                "uar": len(unsupported) / max(n_claims, 1), "details": unsupported[:50]}

    def unquoted_text(self, message_id: str) -> str:
        return unquoted(self.messages[message_id].body)

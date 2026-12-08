"""EpistemicValidator: Auth_Lambda(u, t), pluggable per (actor_type,
speech_act).

Auth_Lambda(u, t) = ChannelOK(i, channel, R(t))
                   AND for each claim c_k with justification J_k:
                       J_k subseteq H_i(t) union B_i(t)
                       AND max_{j in J_k} t(j) <= t
                       AND J_k |-_{Lambda_{tau_i, speechAct}} c_k

Four things this buys over the old flat `claimed_facts subseteq H_i(t)`
check:
 1. Justification can be belief, not only raw evidence -- a claim held only
    as an active belief (simulator/epistemics/belief.py) can still be
    legitimate, on weaker grounds than direct acquisition.
 2. All justifying evidence/belief must predate the assertion -- satisfied
    by construction, since H_i(t)/B_i(t) are already time-indexed at <=t;
    nothing extra to check here.
 3. The actual support relation |-_Lambda is pluggable per actor type and
    speech act (`register_policy`), not one hardcoded rule for everyone.
 4. [TARGET, not built] questions/quotations shouldn't assert every
    embedded proposition -- everything built so far has speech_act
    "assertion"; nothing yet produces a non-asserting speech act to test
    this against.

ChannelOK is pluggable (`channel_policy`). On its own the validator's
default passes everything; the engine installs Simulation._channel_policy,
and scenario runs set open_addressing = False (scenario/loader.py), so
there it is enforced: email and chat reach only addresses in the sender's
address book or the organization's directory, calls and the direct channel
only numbers in the phone book, word of mouth only people the teller knows
personally, records only stores the sender may write to, and news only
from exogenous sources (no agent broadcasts news). With open_addressing
(engine unit tests without a scenario) only the news/records/talk rules
apply.

This is the automated grounding checker:
the mechanism that makes the Epistemic Leakage Rate mechanically zero rather than aspirational.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from simulator.epistemics.belief import Belief, BeliefLedger
from simulator.epistemics.knowledge import KnowledgeLedger

# (has_evidence: agent has a raw H_i(t) acquisition record for this claim,
#  belief: the agent's current active B_i(t) belief about it, if any) -> bool
SupportPolicy = Callable[[bool, "Belief | None"], bool]


def _default_support_policy(has_evidence: bool, belief: Belief | None) -> bool:
    """Direct acquisition is always sufficient. A belief alone is sufficient
    only above a moderate confidence threshold -- a low-confidence hunch
    shouldn't license a flat factual assertion the same way solid evidence
    or a confident belief does."""
    if has_evidence:
        return True
    return belief is not None and belief.confidence >= 0.5


def evidence_only_policy(has_evidence: bool, belief: "Belief | None") -> bool:
    """A belief, however confident, never suffices -- only a direct H_i(t)
    acquisition record does. This is the "an agency may require a processed
    authoritative record" example of Auth_Lambda,
    made concrete: register it for actor_type="automated" (and any
    other non-discretionary actor_type) via register_policy. An automated
    identity (simulator/engine/scheduler.py's register_automated_actor) has
    no decide() and never forms beliefs of its own, so this mostly matters
    when a Trigger's effect tries to assert something on its behalf that it
    was never actually shown."""
    return has_evidence


class EpistemicLeakage(Exception):
    """Raised when an agent's proposed action claims a fact Auth_Lambda does
    not authorize -- outside H_i(t) union B_i(t), or not supported by the
    (actor_type, speech_act) policy in effect."""

    def __init__(self, agent_id: str, invalid_facts: set[str], at_time: float) -> None:
        self.agent_id = agent_id
        self.invalid_facts = invalid_facts
        self.at_time = at_time
        super().__init__(
            f"agent {agent_id!r} claimed facts {sorted(invalid_facts)} "
            f"unauthorized at t={at_time}"
        )


@dataclass
class ActVerdict:
    """Auth_Lambda's verdict on one structured act u. `evidence` maps each
    asserted claim to the ids of the H_i(t) records (or B_i(t) beliefs) that
    justify it -- the J_k the answer key cites for every message."""

    ok: bool
    invalid: set[str] = field(default_factory=set)
    unmentionable: set[str] = field(default_factory=set)
    channel_ok: bool = True
    evidence: dict[str, list[str]] = field(default_factory=dict)


# (agent_id, channel, recipients, at_time) -> bool
ChannelPolicy = Callable[[str, "str | None", tuple, float], bool]


class EpistemicValidator:
    def __init__(self, ledger: KnowledgeLedger, belief_ledger: BeliefLedger | None = None) -> None:
        self.ledger = ledger
        self.belief_ledger = belief_ledger
        self._policies: dict[tuple[str, str], SupportPolicy] = {}
        # Installed by the engine once typed relationships exist (address
        # book, phone ties, record access); None keeps the old always-True stub.
        self.channel_policy: ChannelPolicy | None = None

    def register_policy(self, actor_type: str, speech_act: str, policy: SupportPolicy) -> None:
        """Install a support relation |-_{Lambda_{actor_type, speech_act}}
        distinct from the default -- e.g. an institution actor type that
        requires direct evidence and never accepts belief alone."""
        self._policies[(actor_type, speech_act)] = policy

    def _policy_for(self, actor_type: str, speech_act: str) -> SupportPolicy:
        """Exact (actor_type, speech_act) policy, else the actor type's
        generic "assertion" policy (so a policy registered for automated
        assertions also covers an automated inform/answer), else the default."""
        return self._policies.get(
            (actor_type, speech_act), self._policies.get((actor_type, "assertion"), _default_support_policy)
        )

    def channel_ok(self, agent_id: str, channel: str | None, at_time: float, recipients: tuple = ()) -> bool:
        """ChannelOK(i, channel, R(t)). Without an installed channel_policy
        (the legacy scheduler) this is the old always-True stub; the engine
        installs one built from the scenario's typed relationships."""
        if self.channel_policy is None:
            return True
        return self.channel_policy(agent_id, channel, tuple(recipients), at_time)

    def _mentionable(self, agent_id: str, claim_id: str, at_time: float) -> bool:
        """A non-asserted mention (the object of a question or request)
        needs acquaintance, not support: some evidence, or any belief at all,
        however weak. Asking "is it true that X?" about an X one has never
        encountered would itself leak X, so the gate still applies."""
        if self.ledger.knows(agent_id, claim_id, at_time):
            return True
        if self.belief_ledger is None:
            return False
        return self.belief_ledger.current_belief(agent_id, claim_id, at_time) is not None

    def check_act(
        self,
        agent_id: str,
        speech_act: str,
        claims,
        at_time: float,
        *,
        refs=(),
        actor_type: str = "human",
        channel: str | None = None,
        recipients: tuple = (),
    ) -> ActVerdict:
        """Auth_Lambda over a structured act with a real speech act.
        `claims` are asserted (checked with the (actor_type, speech_act)
        support policy); `refs` are mentioned but not asserted (checked for
        acquaintance only, item 4 of the module docstring)."""
        if not self.channel_ok(agent_id, channel, at_time, recipients):
            return ActVerdict(ok=False, invalid=set(claims), channel_ok=False)
        policy = self._policy_for(actor_type, speech_act)
        invalid: set[str] = set()
        evidence: dict[str, list[str]] = {}
        for claim_id in claims:
            records = self.ledger.evidence(agent_id, claim_id, at_time)
            belief = (
                self.belief_ledger.current_belief(agent_id, claim_id, at_time)
                if self.belief_ledger is not None
                else None
            )
            if not policy(bool(records), belief):
                invalid.add(claim_id)
                continue
            just = [r.record_id or r.source_event for r in records]
            if not just and belief is not None:
                just = [belief.belief_id]
            evidence[claim_id] = just
        unmentionable = {c for c in refs if not self._mentionable(agent_id, c, at_time)}
        return ActVerdict(ok=not invalid and not unmentionable, invalid=invalid,
                          unmentionable=unmentionable, evidence=evidence)

    def check(
        self,
        agent_id: str,
        claimed_facts: set[str],
        at_time: float,
        *,
        actor_type: str = "human",
        speech_act: str = "assertion",
        channel: str | None = None,
    ) -> tuple[bool, set[str]]:
        if not self.channel_ok(agent_id, channel, at_time):
            return (False, set(claimed_facts))

        policy = self._policy_for(actor_type, speech_act)
        invalid: set[str] = set()
        for claim_id in claimed_facts:
            has_evidence = self.ledger.knows(agent_id, claim_id, at_time)
            belief = (
                self.belief_ledger.current_belief(agent_id, claim_id, at_time)
                if self.belief_ledger is not None
                else None
            )
            if not policy(has_evidence, belief):
                invalid.add(claim_id)
        return (len(invalid) == 0, invalid)

    def validate_or_reject(
        self,
        agent_id: str,
        claimed_facts: set[str],
        at_time: float,
        *,
        actor_type: str = "human",
        speech_act: str = "assertion",
        channel: str | None = None,
    ) -> None:
        ok, invalid = self.check(
            agent_id, claimed_facts, at_time, actor_type=actor_type, speech_act=speech_act, channel=channel
        )
        if not ok:
            raise EpistemicLeakage(agent_id, invalid, at_time)

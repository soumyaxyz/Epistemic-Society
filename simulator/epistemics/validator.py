"""EpistemicValidator: Auth_Lambda(u, t), pluggable per (actor_type,
speech_act). See docs/architecture.md Part 1, "Assertion structure and
pluggable authorization" -- the manuscript's central novelty claim.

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

ChannelOK is a stub that always passes: R_ij(t), the typed actor
relationships it would check against, don't exist in the engine yet
(docs/architecture.md's actor taxonomy is still [TARGET]) -- documented
here rather than silently assumed away.

This is what PLAN.md Phase 3 step 3 calls the "automated grounding checker" —
the mechanism that makes the Epistemic Leakage Rate (docs/evaluation_design.md,
Layer 2) mechanically zero rather than aspirational.
"""

from __future__ import annotations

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
    authoritative record" example from docs/architecture.md's Auth_Lambda
    section, made concrete: register it for actor_type="automated" (and any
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


class EpistemicValidator:
    def __init__(self, ledger: KnowledgeLedger, belief_ledger: BeliefLedger | None = None) -> None:
        self.ledger = ledger
        self.belief_ledger = belief_ledger
        self._policies: dict[tuple[str, str], SupportPolicy] = {}

    def register_policy(self, actor_type: str, speech_act: str, policy: SupportPolicy) -> None:
        """Install a support relation |-_{Lambda_{actor_type, speech_act}}
        distinct from the default -- e.g. an institution actor type that
        requires direct evidence and never accepts belief alone."""
        self._policies[(actor_type, speech_act)] = policy

    def _policy_for(self, actor_type: str, speech_act: str) -> SupportPolicy:
        return self._policies.get((actor_type, speech_act), _default_support_policy)

    @staticmethod
    def channel_ok(agent_id: str, channel: str | None, at_time: float) -> bool:
        """ChannelOK(i, channel, R(t)) -- always True today. R_ij(t) typed
        relationships (docs/architecture.md's actor taxonomy) aren't built
        yet, so there's nothing to check a channel against."""
        return True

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

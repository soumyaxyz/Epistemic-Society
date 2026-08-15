"""SimPerson: the agent's decision policy.

Step 1 (this file, for now) is a standalone rule-based stand-in, deliberately
NOT yet subclassing TinyTroupe's TinyPerson: TinyTroupe requires Python >=3.10
and its LLM-driven act() loop, neither of which step 1 needs (it's the
zero-LLM smoke test — see docs/architecture.md, PLAN.md Phase 3 step 1). The
real `class SimPerson(TinyPerson)` inheritance happens in step 4, once an LLM
backend (HPC/vLLM, docs/hpc_infrastructure.md) is wired in and the
Python 3.10+ requirement is provisioned for.

The decision interface (decide(newly_known_facts, at_time) -> list[action])
is written so step 4 only has to swap the policy body, not this call shape.
"""

from __future__ import annotations


class SimPerson:
    def __init__(
        self,
        agent_id: str,
        name: str,
        shares_with: list[str] | None = None,
        share_delay: float = 30.0,
    ) -> None:
        self.agent_id = agent_id
        self.name = name
        self.shares_with = shares_with or []
        self.share_delay = share_delay

    def decide(self, newly_known_facts: set[str], at_time: float) -> list[dict]:
        """Rule-based policy: on learning a new fact, propose sharing it with
        every collaborator in shares_with. Returns proposed actions; the
        engine's EpistemicValidator is what actually enforces claimed_facts
        subseteq K_i(t), not this method — this is deliberate (docs/architecture.md
        section 8: "the LLM controls behavioral choice ... never factual
        reality" — a rule-based policy gets the same treatment)."""
        if not newly_known_facts or not self.shares_with:
            return []
        claimed = sorted(newly_known_facts)
        return [
            {
                "type": "SEND_MESSAGE",
                "recipient": recipient,
                "claimed_facts": claimed,
                "delay": self.share_delay,
            }
            for recipient in self.shares_with
        ]

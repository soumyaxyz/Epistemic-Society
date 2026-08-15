"""SimPerson: TinyTroupe-derived agent, our own epistemic layer bolted on.

Subclasses TinyTroupe's TinyPerson (vendor/tinytroupe, pinned commit — see
docs/papers/tinytroupe_notes.md) for persona/action machinery, per
docs/architecture.md. Verified directly against the vendored source before
wiring this in: TinyPerson's __init__/_post_init and .define() are pure
local state, no LLM/network client is constructed until .act() (or similar)
is actually called — confirmed by instantiating with socket.connect patched
to raise, which passed cleanly. So step 1's rule-based decide() below stays
genuinely zero-LLM/zero-network even though it's now a real TinyPerson.

K_i(t) is deliberately NOT stored on this object — it lives in the engine's
KnowledgeLedger (simulator/epistemics/knowledge.py). That separation is
K_i(t) != M_i(t) (docs/architecture.md): ground truth of what an agent has
been exposed to must stay independent of the agent's own (later, LLM-driven)
memory/recall.
"""

from __future__ import annotations

from tinytroupe.agent import TinyPerson


class SimPerson(TinyPerson):
    def __init__(
        self,
        agent_id: str,
        name: str,
        shares_with: list[str] | None = None,
        share_delay: float = 30.0,
    ) -> None:
        super().__init__(name=name)
        self.agent_id = agent_id
        self.shares_with = shares_with or []
        self.share_delay = share_delay

    def decide(self, newly_known_facts: set[str], at_time: float) -> list[dict]:
        """Rule-based policy: on learning a new fact, propose sharing it with
        every collaborator in shares_with. Returns proposed actions; the
        engine's EpistemicValidator is what actually enforces claimed_facts
        subseteq K_i(t), not this method — this is deliberate (docs/architecture.md
        section 8: "the LLM controls behavioral choice ... never factual
        reality" — a rule-based policy gets the same treatment). Step 4
        replaces this method's body with a call to self.act(), behind the
        same (newly_known_facts, at_time) -> list[action] interface."""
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

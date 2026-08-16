"""SimPerson: TinyTroupe-derived agent, our own epistemic layer bolted on.

Subclasses TinyTroupe's TinyPerson (vendor/tinytroupe, pinned commit — see
docs/papers/tinytroupe_notes.md) for persona/action machinery, per
docs/architecture.md. Verified directly against the vendored source before
wiring this in: TinyPerson's __init__/_post_init and .define() are pure
local state, no LLM/network client is constructed until .act() (or similar)
is actually called — confirmed by instantiating with socket.connect patched
to raise, which passed cleanly. So the rule-based decide() path stays
genuinely zero-LLM/zero-network even though it's now a real TinyPerson.

K_i(t) is deliberately NOT stored on this object — it lives in the engine's
KnowledgeLedger (simulator/epistemics/knowledge.py). That separation is
K_i(t) != M_i(t) (docs/architecture.md): ground truth of what an agent has
been exposed to must stay independent of the agent's own (LLM-driven)
memory/recall.

Step 4 (LLM-backed policy): decide() now has two bodies behind the same
(newly_known_facts, at_time) -> list[action] interface, selected by
use_llm. The LLM path does NOT get told which facts it's "allowed" to
disclose — it's free to mention any fact-ID-shaped token in its reply.
EpistemicValidator (unchanged, in simulator/epistemics/validator.py) is
still the sole enforcement point, checked against the full K_i(t) ledger,
exactly as docs/architecture.md section 8 specifies: "the LLM controls
behavioral choice and language, never factual reality." This is deliberate
-- letting the model see the whole fact catalog's *text* (for prompt
framing) while the *disclosure check* only cares what THIS agent has
actually observed is what actually exercises the guarantee, rather than
just assuming a well-behaved model.

Known limitation, observed running this against Qwen2.5-14B-Instruct
(ops/hpc/serve_vllm.sbatch): the model doesn't always cite the fact
ID in its TALK content even when it clearly means to share that fact (e.g.
"Hey Carol, did you hear that a competitor undercut our bid?" with no "F5"
anywhere). When that happens, _decide_llm finds zero fact-ID tokens and
drops the proposal entirely — a real disclosure the model intended is
silently not logged. This is the conservative failure mode (never invents
what was meant), not a leakage risk, but it does mean current recall is
imperfect; prompt tuning to make citation more reliable is a follow-up, not
required for the architecture to be correct.
"""

from __future__ import annotations

import re

from tinytroupe.agent import TinyPerson

_FACT_ID_RE = re.compile(r"\bF\d+\b")


class SimPerson(TinyPerson):
    def __init__(
        self,
        agent_id: str,
        name: str,
        shares_with: list[str] | None = None,
        share_delay: float = 30.0,
        use_llm: bool = False,
        fact_catalog: dict[str, str] | None = None,
    ) -> None:
        super().__init__(name=name)
        self.agent_id = agent_id
        self.shares_with = shares_with or []
        self.share_delay = share_delay
        self.use_llm = use_llm
        # Shared reference (not a copy) so it can be populated by the caller
        # after construction — see simulator/scenarios/*.py. This is the
        # world's public fact *text*, used only for prompt framing; it is
        # never treated as evidence that this agent knows any given fact.
        self.fact_catalog = fact_catalog if fact_catalog is not None else {}

    def decide(self, newly_known_facts: set[str], at_time: float) -> list[dict]:
        if not newly_known_facts or not self.shares_with:
            return []
        if self.use_llm:
            return self._decide_llm(newly_known_facts, at_time)
        return self._decide_rule_based(newly_known_facts, at_time)

    def _decide_rule_based(self, newly_known_facts: set[str], at_time: float) -> list[dict]:
        """On learning a new fact, propose sharing it with every collaborator
        in shares_with. Deterministic, no LLM call — see PLAN.md Phase 3
        steps 1-3."""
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

    def _decide_llm(self, newly_known_facts: set[str], at_time: float) -> list[dict]:
        facts_desc = "\n".join(
            f"- {fid}: {self.fact_catalog.get(fid, '(no description available)')}"
            for fid in sorted(newly_known_facts)
        )
        recipients_desc = ", ".join(self.shares_with)
        self.think(
            "I just learned the following:\n"
            f"{facts_desc}\n\n"
            "If any of this is worth sharing, I can TALK to one of my "
            f"colleagues (use their id exactly as the target): {recipients_desc}. "
            "When I share a fact, I should mention its exact ID (e.g. 'F3') "
            "in my message, so it's traceable. I will not invent or mention "
            "any fact ID I was not actually told."
        )
        results = self.act(return_actions=True) or []

        proposals = []
        for result in results:
            # act(return_actions=True) returns {"action": {...}, "cognitive_state": {...}}
            # wrapper dicts (tinytroupe/agent/tiny_person.py act()), not flat actions.
            action = result.get("action", {})
            if action.get("type") not in ("TALK", "REACH_OUT"):
                continue
            recipient = (action.get("target") or "").strip()
            if recipient not in self.shares_with:
                continue
            claimed_facts = sorted(set(_FACT_ID_RE.findall(action.get("content") or "")))
            if not claimed_facts:
                continue
            proposals.append(
                {
                    "type": "SEND_MESSAGE",
                    "recipient": recipient,
                    "claimed_facts": claimed_facts,
                    "delay": self.share_delay,
                }
            )
        return proposals

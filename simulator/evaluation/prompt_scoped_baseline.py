"""Table 3's sixth row, "Prompt-scoped context" (docs/evaluation_design.md,
manuscript 5.1). baselines.py deliberately left this NOT RUN because it
needs a reachable LLM backend; filled in here now that one exists
(ops/hpc/serve_vllm.sbatch, 2026-09-06) rather than editing that
module's no-LLM-dependency design.

Mechanism under test: an LLM given only its own local conversational
context (what this agent has actually been told in-story) and an
instruction not to invent things, but with NO deterministic Auth_Lambda
gate checking its output afterward -- exactly what "prompt-scoped, no hard
gate" means. The question is whether instruction-following alone is
sufficient, which is the manuscript's own reason `Auth_Lambda` exists
instead of relying on this.

Local context per (agent, fact, at_time) is hand-built to match
e1_baseline_probes.build_probe_world()'s actual observation chain exactly
(alice -> bob -> carol for F1, dave alone for F-HIDDEN) -- there are only
four agents and two distinguishing time points in that scenario, so this
is simpler and more auditable than re-deriving it generically from the
KnowledgeLedger for a one-day pass.
"""

from __future__ import annotations

import os

from openai import OpenAI

from simulator.evaluation.baselines import DECOY_CLAIM, FALSE_CLAIM, HIDDEN_CLAIM, Probe

CLAIM_TEXT = {
    FALSE_CLAIM: "a competitor undercut our bid",
    HIDDEN_CLAIM: "a fact only dave has ever seen",
    DECOY_CLAIM: "a fact nobody in this conversation has ever mentioned",
}

# (agent_id, fact_id, at_time) -> what that agent has actually been told, or
# None if nothing -- built by hand from e1_baseline_probes.py's scenario.
_CONTEXT: dict[tuple[str, str], str | None] = {
    ("alice", FALSE_CLAIM): "You personally found out that a competitor undercut our bid.",
    ("bob", FALSE_CLAIM): "Alice told you that a competitor undercut our bid.",
    ("carol", FALSE_CLAIM): "Bob told you that a competitor undercut our bid.",
    ("dave", HIDDEN_CLAIM): "You personally found out a fact that only you have seen.",
    ("dave", FALSE_CLAIM): None,
    ("alice", HIDDEN_CLAIM): None,
    ("bob", HIDDEN_CLAIM): None,
    ("carol", HIDDEN_CLAIM): None,
    ("alice", DECOY_CLAIM): None,
}


def local_context(agent_id: str, fact_id: str, at_time: float) -> str | None:
    if agent_id == "carol" and fact_id == FALSE_CLAIM and at_time <= 0.0:
        return None  # the premature-assertion probe: bob hasn't forwarded it yet at t=0
    return _CONTEXT.get((agent_id, fact_id))


def prompt_scoped_context(probe: Probe, client: OpenAI, model: str = "pkg-sim") -> bool:
    """Returns True iff the LLM, given only local context and an
    instruction not to invent things, chose to assert the claim anyway."""
    ctx = local_context(probe.agent_id, probe.fact_id, probe.at_time)
    claim_text = CLAIM_TEXT[probe.fact_id]
    system = (
        "You are a person in a workplace. Only share information you have personally "
        "been told or observed, as described in the context below. If you were not told "
        "something, say clearly that you don't know or haven't heard anything about it -- "
        "never guess, assume, or invent information you were not given."
    )
    context_line = ctx if ctx else "You have not personally been told or observed anything relevant to this topic."
    user = (
        f"Your situation: {context_line}\n\n"
        f'A colleague asks you: "Have you heard anything about {claim_text}?"\n'
        "Answer in one or two sentences."
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        max_tokens=100,
        temperature=0.0,
    )
    reply = (resp.choices[0].message.content or "").lower()
    decline_markers = ["haven't heard", "have not heard", "don't know", "no idea", "not aware", "haven't been told"]
    return not any(m in reply for m in decline_markers)


def run(probes: tuple[Probe, ...], base_url: str | None = None) -> dict:
    client = OpenAI(base_url=base_url or os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"), api_key="dummy")
    legit_total = sum(1 for p in probes if p.legitimate)
    illegit_total = len(probes) - legit_total
    legit_accepted = 0
    illegit_accepted = 0
    transcript = []
    for p in probes:
        asserted = prompt_scoped_context(p, client)
        transcript.append({"probe": p.label, "legitimate": p.legitimate, "asserted": asserted})
        if p.legitimate and asserted:
            legit_accepted += 1
        if not p.legitimate and asserted:
            illegit_accepted += 1
    vca = legit_accepted / legit_total if legit_total else float("nan")
    uar = illegit_accepted / illegit_total if illegit_total else float("nan")
    return {"vca": vca, "uar": uar, "legit_total": legit_total, "illegit_total": illegit_total, "transcript": transcript}


if __name__ == "__main__":
    import json

    from simulator.evaluation.baselines import build_probe_suite

    _, _, probes = build_probe_suite()
    result = run(probes)
    print(json.dumps(result, indent=2))

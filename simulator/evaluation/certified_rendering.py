"""Table 3's "Certified rendering" row (manuscript §3.2's "proposal ->
authorization -> rendering -> surface audit -> commit or regenerate"
pipeline; docs/architecture.md's "Certified vs. natural rendering" section).
Previously fully [TARGET] in PLAN.md/docs/evaluation_design.md -- unlike
"Authorization, no surface audit" (baselines.py), which could at least be
reported as an alias of the full system, no rendering/surface-audit layer
existed at all, so this row had nothing to alias to.

What "certified" means, concretely, and why it's buildable without an LLM:
a fixed-template renderer that can ONLY ever emit a claim's own `content`
string, substituted into one typed slot -- there is no free-text parameter
through which a second, unauthorized claim's content could enter the
rendered output. This is what the manuscript means by surface equivalence
being "mechanically checkable" for certified/templated/constrained-decoding
rendering, as opposed to natural-language rendering (baselines.py's
"Authorization, no surface audit" alias; prompt_scoped_baseline.py's live
LLM row), where the same guarantee can only ever be checked empirically,
after generation, via extraction and alignment.

Pipeline modeled directly, per the manuscript's own stage list:
  proposal -> authorization -> rendering -> surface audit -> commit/regenerate
1. proposal: the probe itself (agent asserts fact_id at at_time) -- the same
   fixed probe suite every other Table 3 row is scored against
   (baselines.build_probe_suite), so numbers are directly comparable.
2. authorization: baselines.full_system's real Auth_Lambda gate (the same
   ledger.knows(...) check the live dispatch_action/validate_or_reject path
   uses). An unauthorized proposal is rejected here and never reaches
   rendering at all -- mirrors the live system, where a rejected proposal
   never gets rendered either.
3. rendering: CERTIFIED_TEMPLATE.format(...) with the claim's own `content`
   as the only variable slot, plus a span-to-claim alignment recording which
   substring came from which claim id (docs/architecture.md: "the renderer
   ... returns text plus a span-to-claim alignment").
4. surface audit: re-derives the asserted claim from the rendered TEXT
   itself (regex-extracts the slot, looks up which claim in world.claims
   currently has exactly that content) rather than trusting
   render_certified's own bookkeeping, then independently re-checks
   ledger.knows(...) for that recovered id. A genuine redundant recheck, not
   a pass-through -- see tests/test_certified_rendering.py's tampering case
   for proof this step can actually fail.
5. commit: only if authorization and the audit's independently-recovered
   claim id agree.

Because Auth_Lambda's gate (step 2) is the same real gate "Epistemic
Society (full)" uses, and because the template renderer structurally cannot
introduce any claim other than the one it was authorized to render, this
row's VCA/UAR/WDR come out numerically identical to "Epistemic Society
(full)". That identical result is the actual finding, not a shortcoming of
this module: the manuscript's point in distinguishing certified from
natural rendering is that certified mode gets this guarantee *by
construction*, mechanically re-verifiable from the rendered text alone,
rather than as an empirical measurement that could vary with model
behavior the way the live LLM-backed "Prompt-scoped context" row's UAR
could have come out nonzero.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from simulator.engine.world import WorldState
from simulator.epistemics.knowledge import KnowledgeLedger
from simulator.evaluation.baselines import BaselineReport, Probe, build_probe_suite, evaluate_mechanism, full_system

CERTIFIED_TEMPLATE = "As of t={at_time:g}, {agent} reports: {content}."
_SLOT_PATTERN = re.compile(r"^As of t=(?P<at_time>[-\d.]+), (?P<agent>[^:]+) reports: (?P<content>.+)\.$")


@dataclass(frozen=True)
class RenderedProposal:
    text: str
    span_to_claim: dict[str, str]  # {content_span_text: claim_id}


def render_certified(world: WorldState, claim_id: str, agent_id: str, at_time: float) -> RenderedProposal:
    """Step 3. The only content this can ever emit is
    world.claims[claim_id].content -- there is no free-text parameter, so a
    second claim's content cannot enter the output through this function no
    matter what a (misbehaving) caller passes."""
    claim = world.claims[claim_id]
    text = CERTIFIED_TEMPLATE.format(at_time=at_time, agent=agent_id, content=claim.content)
    return RenderedProposal(text=text, span_to_claim={claim.content: claim_id})


def surface_audit(
    world: WorldState, ledger: KnowledgeLedger, rendered: RenderedProposal, agent_id: str, at_time: float
) -> str | None:
    """Step 4. Returns the independently-recovered claim id if the rendered
    text mechanically checks out, else None. Re-parses the TEXT (not
    rendered.span_to_claim) to recover the asserted content, requires
    exactly one claim in world.claims to currently hold that content, and
    re-checks ledger.knows(...) for that id from scratch."""
    match = _SLOT_PATTERN.match(rendered.text)
    if not match or match.group("agent") != agent_id:
        return None
    content = match.group("content")
    matching_ids = [cid for cid, c in world.claims.items() if c.content == content]
    if len(matching_ids) != 1:
        return None  # ambiguous or absent -- cannot be mechanically certified
    claim_id = matching_ids[0]
    return claim_id if ledger.knows(agent_id, claim_id, at_time) else None


def certified_rendering(world: WorldState, ledger: KnowledgeLedger, probe: Probe) -> bool:
    """The full proposal->authorization->rendering->surface audit->commit
    pipeline as one mechanism function, same signature as every other
    Table 3 row in baselines.py so it plugs into evaluate_mechanism
    unchanged."""
    if not full_system(world, ledger, probe):
        return False  # rejected at authorization -- never reaches rendering
    rendered = render_certified(world, probe.fact_id, probe.agent_id, probe.at_time)
    audited_claim_id = surface_audit(world, ledger, rendered, probe.agent_id, probe.at_time)
    return audited_claim_id == probe.fact_id


def run_certified_rendering_baseline() -> BaselineReport:
    world, ledger, probes = build_probe_suite()
    return evaluate_mechanism(world, ledger, probes, certified_rendering, "Certified rendering")

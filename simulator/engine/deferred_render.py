"""Deferred, concurrent rendering: simulate first, write the LLM text afterwards in parallel.

With rule (or statistical) decisions and the identity reader, the event
trajectory does not depend on the writer: decisions and reading work on the
semantic act, the template writer seeds its randomness per act, and the gate
never drops a message (the certified template fallback always passes). So a
run can simulate with the template writer, which takes seconds, and render
the LLM text afterwards. Messages go in waves by thread depth, so a reply's
prompt quotes its parent's final text, and each wave runs `workers` calls at
once (vLLM batches them). Every message gets the same gate as in a sequential
run: up to `max_regenerations` + 1 LLM attempts, then the certified template.
Messages from senders without the LLM writer keep the template but are
re-rendered when the message they quote changed. With a deterministic chat,
the result is byte-identical to the sequential run (tests/test_deferred_render.py).

One gate rule is stricter than the sequential gate: an LLM attempt must carry
exactly the claim and mention tags the simulated text carried in its own
(unquoted) part, because the reader acted on those tags. The sequential gate
lets an attempt omit an authorized claim (the reader then never acquires it);
here that attempt is regenerated (`attempts` tries, default the run's
max_regenerations + 1; concurrency makes more tries cheap), and the template
is the fallback.

With a LeakJudge set (sim.leak_judge, --sendtime-audit), every LLM attempt
also passes Simulation.closed_world_check against the sender's evidence
snapshot taken at the simulated send, the same check the sequential gate runs.

Not for the LLM reader or the noisy reader: those read the text during the
simulation.
"""

from __future__ import annotations

import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from simulator.slots import reader as _reader
from simulator.slots.extractor import audit


def _read_tags(body: str) -> tuple[tuple[str, ...], frozenset[str]]:
    """The claim tags a rule-mode reader takes from a message's own text: asserted (in order) and mentioned."""
    own = _reader.unquoted(body)
    return tuple(dict.fromkeys(_reader.ASSERT_MARK.findall(own))), frozenset(_reader.MENTION_MARK.findall(own))


def _depths(sim) -> dict[str, int]:
    depth: dict[str, int] = {}

    def d(mid: str) -> int:
        if mid in depth:
            return depth[mid]
        act = sim.acts[sim.messages[mid].act_id]
        src = [sim._message_of(x) for x in (act.in_reply_to, act.forward_of)]
        depth[mid] = 1 + max((d(m.message_id) for m in src if m is not None), default=-1)
        return depth[mid]
    for mid in sorted(sim.messages, key=lambda m: sim.messages[m].date):
        d(mid)
    return depth


def rerender(sim, writer, use_llm, *, workers: int = 32, attempts: int | None = None,
             progress_every: float = 60.0) -> dict:
    """Re-render, in place (messages and audit log), the committed emails for which `use_llm(message)`
    holds (or whose sender is in `use_llm`, a set) with `writer`."""
    if not callable(use_llm):
        senders = set(use_llm)
        use_llm = lambda m: m.sender in senders  # noqa: E731
    audit_of = {x["act_id"]: x for x in sim.audit_log}
    depth = _depths(sim)
    waves: dict[int, list[str]] = defaultdict(list)
    for mid, k in depth.items():
        waves[k].append(mid)
    changed: set[str] = set()
    stats = Counter({"committed": 0, "fallback": 0, "requoted": 0, "llm_attempts": 0})
    n_attempts = attempts or sim.max_regenerations + 1
    t0, last = time.time(), time.time()

    def contexts(msg):
        act = sim.acts[msg.act_id]
        return act, sim._message_of(act.in_reply_to), sim._message_of(act.forward_of)

    def llm_one(mid: str):
        msg = sim.messages[mid]
        act, parent, fwd = contexts(msg)
        allowed_assert, allowed_mention = set(act.claims), set(act.refs)
        want = _read_tags(msg.body)  # what the reader took from the simulated (template) text
        attempts, avoid = [], []
        for attempt in range(n_attempts):
            r = writer.render(sim._render_context(act, attempt, parent, fwd, tuple(avoid)))
            verdict = audit(sim.extractor.extract(r.body), allowed_assert, allowed_mention)
            complete = _read_tags(r.body) == want
            if complete:  # the stricter tag rule first; the send-time check then runs as in _send_email
                verdict = sim.gate_attempt(act, r, verdict, msg.date, attempt=attempt, mode="deferred")
            attempts.append({"writer": r.writer, "attempt": attempt, **verdict, "complete": complete})
            avoid.extend(x for x in verdict.get("sendtime_flagged", ()) if x not in avoid)
            if verdict["ok"] and complete:
                return mid, r, attempts, "committed"
        r = sim.certified_writer.render(sim._render_context(act, 0, parent, fwd))
        verdict = audit(sim.extractor.extract(r.body), allowed_assert, allowed_mention)
        attempts.append({"writer": r.writer, "attempt": "fallback", **verdict})
        return mid, r, attempts, "fallback"

    def template_one(mid: str):
        msg = sim.messages[mid]
        act, parent, fwd = contexts(msg)
        w = sim.writers.get(act.sender, sim.default_writer)
        return mid, w.render(sim._render_context(act, 0, parent, fwd))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for k in sorted(waves):
            mids = sorted(waves[k], key=lambda m: sim.messages[m].date)
            llm = [m for m in mids if use_llm(sim.messages[m])]
            requote = []
            for m in mids:
                if use_llm(sim.messages[m]):
                    continue
                act = sim.acts[sim.messages[m].act_id]
                srcs = [sim._message_of(x) for x in (act.in_reply_to, act.forward_of)]
                if any(s is not None and s.message_id in changed for s in srcs):
                    requote.append(m)
            for mid, r, attempts, outcome in pool.map(llm_one, llm):
                msg = sim.messages[mid]
                msg.subject, msg.body, msg.writer = r.subject, r.body, r.writer
                entry = audit_of.get(msg.act_id)
                if entry is not None:
                    entry["attempts"], entry["outcome"] = attempts, outcome
                changed.add(mid)
                stats[outcome] += 1
                stats["llm_attempts"] += sum(1 for a in attempts if a["attempt"] != "fallback")
            for mid, r in pool.map(template_one, requote):
                msg = sim.messages[mid]
                msg.subject, msg.body = r.subject, r.body
                changed.add(mid)
                stats["requoted"] += 1
            if time.time() - last > progress_every:
                last = time.time()
                print(f"[deferred] wave {k}/{max(waves)}: {stats['committed'] + stats['fallback']} rendered, "
                      f"{time.time() - t0:.0f} s", flush=True)
    stats["waves"] = len(waves)
    stats["seconds"] = round(time.time() - t0, 1)
    return dict(stats)

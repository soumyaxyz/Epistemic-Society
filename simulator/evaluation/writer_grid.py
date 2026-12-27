"""Writer grid, stage 1: controlled realization across open-weight backends.

Every backend realizes the identical D_G-dev skeleton set
(calibration/skeletons/dev_skeletons.jsonl) under each conditioning arm of
the adaptation ladder, so backends and arms differ only in how an act is
written, never in what it says:

  base  generic prompt from the skeleton (act, urgency, reply status, slots)
  arch  + the sender archetype's aggregate style card
  rag   + two same-archetype deidentified exemplars from the D_G-train index
  lora  (arch prompt, served LoRA adapter)      -- when an adapter exists
  combined (rag prompt, served LoRA adapter)    -- when an adapter exists

Standard library only, so it runs inside the vLLM container on the compute
node against an OpenAI-compatible server. Calls
run concurrently; reasoning traces (<think>...</think>, or a separate
reasoning field) are stripped and their length recorded, never scored as
email text.

v2 (--content claims): closed-world realization. Instead of only slot TYPES, the
prompt hands every model the real email's content as an ordered claim list
(calibration/skeletons/dev_skeletons_claims.jsonl, from calibration/extract_claims.py)
and tells it to state exactly those points and add nothing factual, so all writers
carry the same content and inventing content is a measurable violation
(see score_writer_grid --v2). Skeletons with no extractable claims are skipped.

Run: python3 -m simulator.evaluation.writer_grid --model-label qwen2.5-14b \
       --url http://127.0.0.1:8000/v1/chat/completions --arms base arch rag \
       --out results/writer_grid/qwen2.5-14b.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SKELETONS = ROOT / "calibration/skeletons/dev_skeletons.jsonl"
CLAIMS = ROOT / "calibration/skeletons/dev_skeletons_claims.jsonl"
PERSONAS = ROOT / "calibration/personas"
RAG = ROOT / "calibration/rag_index/entries.jsonl"
THINK = re.compile(r"<think>.*?</think>", re.S)
PROMPT_ARMS = {"base": "base", "arch": "arch", "rag": "rag", "lora": "arch", "combined": "rag"}
ADAPTER_ARMS = {"lora", "combined"}


def style_summary(card: dict) -> str:
    st, ip = card["style"], card["interaction_pattern"]
    return (
        f"Typical message length: {st['avg_words_per_message']:.0f} words. "
        f"Greets the recipient {st['greeting_rate']*100:.0f}% of the time, "
        f"signs off formally {st['signoff_rate']*100:.0f}% of the time. "
        f"Asks {st['questions_per_message']:.2f} questions per message on average. "
        f"Initiates (rather than replies to) {ip['initiation_rate']*100:.0f}% of the time, "
        f"typically addressing {ip['avg_recipients']:.1f} recipients."
    )


def skeleton_text(sk: dict) -> str:
    slots = ", ".join(f"<{s}>" for s in sk["allowed_fact_slots"]) or "none"
    kind = "a reply in an ongoing thread" if sk["status"] == "reply" else (
        "a forwarded message" if sk["status"] == "forward" else "a new message")
    return (f"Write one realistic {sk['channel']} body. It is {kind}; its main speech act is "
            f"'{sk['act']}'; urgency is {sk['urgency']}. Wherever a concrete fact would appear, use "
            f"only these typed placeholders: {slots}. Write only the email body: no subject line, "
            f"no explanation, no notes.")


def claims_text(sk: dict, claims: list[dict]) -> str:
    slots = ", ".join(f"<{s}>" for s in sk["allowed_fact_slots"]) or "none"
    kind = "a reply in an ongoing thread" if sk["status"] == "reply" else (
        "a forwarded message" if sk["status"] == "forward" else "a new message")
    pts = "\n".join(f"{i}. [{c['act']}] {c['text']}" for i, c in enumerate(claims, 1))
    return (f"Write one realistic {sk['channel']} body. It is {kind}; urgency is {sk['urgency']}.\n\n"
            f"The email must state exactly the following points, in this order where natural, and add "
            f"nothing factual beyond them: no new facts, names of people, organizations, products or "
            f"places, dates, numbers, commitments or details. Keep any placeholders ({slots}) exactly as "
            f"written. You choose only the wording, tone and structure; a brief greeting or sign-off is "
            f"fine, but a sign-off must not include a personal name. The bracketed word is the speech act "
            f"of the point.\n\nPoints:\n{pts}\n\n"
            f"Write only the email body: no subject line, no explanation, no notes.")


# S9: acts whose label is itself a reply word. Named as a label ("its main speech act is 'acknowledge'") the models
# answered with the label ("Acknowledged." from 122 senders, loop 4 mistral Meridian); the act is described instead,
# and the sender's own wording comes from their phrasing (slots/writer.phrasing_text).
PLAIN_ACTS = {"acknowledge": "replies briefly to show they have seen the message",
              "accept": "replies briefly to agree to what was asked"}


def sim_prompt(status: str, speech_act: str, sender: str, recipients: list[str], facts: list[str],
               asks: list[str] = (), task: str | None = None, style: str | None = None,
               avoid: list[str] = (), parent_body: str | None = None, want_subject: bool | None = None,
               examples: list[str] | None = None, context: str | None = None, stress: list[str] = ()) -> str:
    """The simulator's writer prompt (slots.writer.LLMWriter builds its prompt here), so the grid
    measures exactly what a simulation sends. status: new | reply | forward. New mail asks the
    model for its own 'Subject:' line (D11); no tags anywhere (D1). `examples` (sim-v1.1): the
    sender's own recent simulated emails, shown for voice only; None leaves the prompt unchanged.
    `context` (v14, slots/persona.context_text): who writes to whom in what situation, for tone only;
    None leaves the prompt unchanged."""
    kind = {"reply": "a reply in an ongoing thread", "forward": "a forwarded message"}.get(status, "a new message")
    act = (f"it {PLAIN_ACTS[speech_act]}" if speech_act in PLAIN_ACTS
           else f"its main speech act is '{speech_act}'")
    p = (f"Write one realistic email body from {sender} to {', '.join(recipients)}. "
         f"It is {kind}; {act}.")
    if context:
        p += context + "\n"
    if facts:
        p += ("\nIt must convey exactly these facts and no others, in the sender's own words:\n"
              + "\n".join(f"- {x}" for x in facts))
    else:
        p += "\nIt must not state any concrete fact (no news, numbers, dates or plans)."
    if asks:
        p += "\nIt may ask about, but not assert, these:\n" + "\n".join(f"- {x}" for x in asks)
    if task:
        p += task
    if style:
        p += f"\n\nMatch this writer's typical style: {style}"
    if examples:
        p += ("\n\nRecent emails this sender wrote, for voice only; do not repeat their content or facts:\n"
              + "\n---\n".join(examples))
    if stress:  # facts an earlier draft did not convey (conveyance check): say them plainly this time
        p += ("\nAn earlier draft did not clearly convey these facts; state each one plainly, in the sender's own "
              "words:\n" + "\n".join(f"- {x}" for x in stress))
    if avoid:
        p += ("\nDo not state any of the following; the sender has no evidence for them:\n"
              + "\n".join(f"- {x}" for x in avoid))
    if parent_body is not None:
        p += f"\n\nThe message being replied to:\n{parent_body[:1500]}"
    if (status == "new") if want_subject is None else want_subject:
        p += ("\nStart with one line 'Subject: ...' giving the subject line this sender would write, then a "
              "blank line, then only the email body: no explanation, no notes.")
    else:
        p += "\nWrite only the email body: no subject line, no explanation, no notes."
    return p


def split_subject(text: str) -> tuple[str | None, str]:
    """('Subject: X' first line, rest) -> (X, rest); (None, text) when there is no subject line."""
    lines = (text or "").lstrip().splitlines()
    if lines and lines[0].lower().startswith("subject:"):
        subj = lines[0].split(":", 1)[1].strip().strip('"')
        return (subj or None), "\n".join(lines[1:]).lstrip("\n")
    return None, text


# fictional names for the sim-content grid (the skeleton carries no people; the simulator always names both ends)
_FIRST = ("Dana Whitfield", "Marcus Lee", "Priya Raman", "Tom Becker", "Elena Ortiz", "Sam Okafor", "Grace Hall",
          "Victor Chen", "Laura Kim", "Hector Ruiz", "Nina Patel", "Owen Price")
SIM_STATUS = {"initiation": "new", "reply": "reply", "forward": "forward"}
SIM_ACT = {"inform": "inform", "request": "request", "question": "question", "assertion": "inform",
           "commit": "propose", "directive": "request"}


def sim_text(sk: dict, claims: list[dict], style: str | None, rng: random.Random) -> str:
    """Skeleton + its real claim list rendered through the simulator's prompt. Request/question claims
    are asks (may ask, not assert); the rest are the facts the email must convey."""
    sender, *rec = rng.sample(_FIRST, 2 + (rng.random() < 0.3))
    facts = [c["text"] for c in claims if c.get("act") not in ("request", "question")]
    asks = [c["text"] for c in claims if c.get("act") in ("request", "question")]
    return sim_prompt(SIM_STATUS.get(sk["status"], "new"), SIM_ACT.get(sk["act"], sk["act"]), sender, rec,
                      facts, asks, style=style)


def build_prompt(arm: str, sk: dict, cards: dict, rag: dict, rng: random.Random,
                 claims: list[dict] | None = None, content: str = "skeleton") -> str:
    card = cards.get(sk["archetype"])
    if content == "sim":
        p = sim_text(sk, claims or [], style_summary(card) if arm in ("arch", "rag") and card else None, rng)
    else:
        p = claims_text(sk, claims) if claims is not None else skeleton_text(sk)
    if content != "sim" and arm in ("arch", "rag") and card:
        p += f"\n\nMatch this writer's typical style: {style_summary(card)}"
    if arm == "rag":
        pool = rag.get(sk["archetype"], [])
        if pool:
            ex = rng.sample(pool, min(2, len(pool)))
            p += ("\n\nExamples of this kind of writer's past emails (deidentified), for style only; "
                  "do not copy them:\n" + "\n---\n".join(e[:1200] for e in ex))
    return p


def _byte_decoder() -> dict:
    """Inverse of GPT-2's bytes_to_unicode: byte-level BPE symbols (Ġ, Ċ, ...) -> bytes."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_BD = _byte_decoder()


def normalize_output(raw: str) -> tuple[str, int]:
    """Clean model output to the email body; returns (text, reasoning_chars).

    - Undecoded byte-level BPE (vLLM returned Ġ/Ċ symbols for
      DeepSeek-R1-Distill-Llama-8B on vllm/0.22.1) is decoded exactly.
    - Reasoning traces are removed: <think>...</think> blocks, and R1-style
      output whose opening <think> sits in the chat template, so only
      '</think>' appears. An unterminated trace (budget exhausted) yields ''.
    """
    if raw.count("Ġ") >= 3 or "Ċ" in raw:
        raw = bytes(_BD[ch] for ch in raw if ch in _BD).decode("utf-8", "replace")
    reasoning = sum(map(len, THINK.findall(raw)))
    raw = THINK.sub("", raw)
    if "</think>" in raw:
        pre, raw = raw.rsplit("</think>", 1)
        reasoning += len(pre)
    elif "<think>" in raw:
        reasoning += len(raw)
        raw = ""
    return raw.strip(), reasoning


def repair(path: Path) -> None:
    """Re-derive 'text' from 'raw' (or from the saved text) with normalize_output, in place.
    The original file is kept as <name>.prerepair.jsonl."""
    rows = [json.loads(l) for l in path.open(encoding="utf-8")]
    path.rename(path.with_suffix(".prerepair.jsonl"))
    fixed = 0
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            src = r.get("raw", r["text"])
            text, rc = normalize_output(src)
            if text != r["text"]:
                fixed += 1
                r.setdefault("raw", src)
                r["text"], r["reasoning_chars"] = text, r.get("reasoning_chars", 0) + rc
            f.write(json.dumps(r) + "\n")
    print(f"repaired {fixed}/{len(rows)} rows in {path}")


def template_kwargs_ok() -> bool:
    """False when the server tokenizes with the model's own tokenizer (PKG_TOKENIZER_MODE=mistral, the job's vllm serve
    --tokenizer-mode): it has no chat template and rejects every request that carries chat_template_kwargs (HTTP
    400), so the thinking switch is not sent. A model served that way has no reasoning trace to switch off."""
    return os.environ.get("PKG_TOKENIZER_MODE", "auto") != "mistral"


def chat(url: str, model: str, prompt: str, max_tokens: int, seed: int, no_think: bool = False,
         reasoning_effort: str | None = None, temperature: float = 0.8) -> dict:
    # Reasoning-only backends (gpt-oss) inside the simulation: PKG_REASONING_EFFORT sets the effort on every
    # writer/reader/conveyance call, and PKG_REASONING_TOKENS (default 1500) is added to max_tokens so the
    # trace does not consume the email's own budget. Unset (every other backend): requests are unchanged.
    if reasoning_effort is None and os.environ.get("PKG_REASONING_EFFORT"):
        reasoning_effort = os.environ["PKG_REASONING_EFFORT"]
        max_tokens += int(os.environ.get("PKG_REASONING_TOKENS", "1500"))
    req_body = {"model": model, "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens, "temperature": temperature, "seed": seed}
    if no_think and template_kwargs_ok():  # Qwen3-style hybrid models: write directly, no reasoning trace
        req_body["chat_template_kwargs"] = {"enable_thinking": False}
    if reasoning_effort:  # gpt-oss style: bound the reasoning trace so the answer fits the budget
        req_body["reasoning_effort"] = reasoning_effort
    body = json.dumps(req_body).encode()
    for attempt in range(6):
        try:
            t0 = time.time()
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=600) as r:
                out = json.loads(r.read())
            msg = out["choices"][0]["message"]
            raw = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            text, rc = normalize_output(raw)
            rec = {"text": text, "reasoning_chars": len(reasoning) + rc,
                   "finish": out["choices"][0].get("finish_reason"), "usage": out.get("usage", {}),
                   "latency": round(time.time() - t0, 3)}
            if text != raw.strip():
                rec["raw"] = raw  # keep the untouched model output whenever cleaning changed it
            return rec
        except Exception as e:  # noqa: BLE001
            err = repr(e)
            time.sleep(min(60, 2 ** attempt))
    return {"text": "", "error": err}


def main() -> None:
    import sys
    if len(sys.argv) == 3 and sys.argv[1] == "--repair":
        repair(Path(sys.argv[2]))
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-label", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions")
    ap.add_argument("--served-name", default="pkg-sim")
    ap.add_argument("--adapter-name", default="archetype")
    ap.add_argument("--arms", nargs="+", default=["base", "arch", "rag"])
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--hf-model", default=None, help="HF id of the served model (manifest records its snapshot)")
    ap.add_argument("--reasoning-effort", default=None, choices=[None, "low", "medium", "high"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--content", choices=["skeleton", "claims", "sim"], default="skeleton",
                    help="sim: the simulator's own writer prompt (D1 no tags, D11 subject lines) over the claim list")
    ap.add_argument("--claims-file", type=Path, default=CLAIMS)
    a = ap.parse_args()

    sks = [json.loads(l) for l in SKELETONS.open(encoding="utf-8")]
    claim_map: dict[str, list[dict]] | None = None
    if a.content in ("claims", "sim"):
        claim_map = {}
        for l in a.claims_file.open(encoding="utf-8"):
            c = json.loads(l)
            claim_map[c["skeleton_id"]] = c["claims"]
        sks = [sk for sk in sks if claim_map.get(sk["skeleton_id"])]
    if a.limit:
        sks = sks[: a.limit]
    cards = {p.stem: json.loads(p.read_text()) for p in PERSONAS.glob("*.json")}
    rag: dict[str, list[str]] = {}
    for l in RAG.open(encoding="utf-8"):
        e = json.loads(l)
        rag.setdefault(e["archetype"], []).append(e["deidentified_realization"])

    jobs = []
    for arm in a.arms:
        for sk in sks:
            rng = random.Random(f"{arm}:{sk['skeleton_id']}")
            jobs.append((arm, sk, build_prompt(PROMPT_ARMS[arm], sk, cards, rag, rng,
                                                  claim_map[sk["skeleton_id"]] if claim_map is not None else None,
                                                  a.content)))

    def run(job):
        arm, sk, prompt = job
        model = a.adapter_name if arm in ADAPTER_ARMS else a.served_name
        seed = sum(map(ord, sk["skeleton_id"] + arm))
        r = chat(a.url, model, prompt, a.max_tokens, seed, a.no_think, a.reasoning_effort)
        if a.content == "sim":
            r["prompt"] = prompt
            if sk["status"] == "initiation":
                r["subject"], r["text"] = split_subject(r.get("text") or "")
                r["text"] = (r["text"] or "").strip()
        return {"model": a.model_label, "arm": arm, "content": a.content, "skeleton_id": sk["skeleton_id"],
                "corpus": sk["corpus"], "archetype": sk["archetype"], **r}

    from simulator.runlog import Run

    a.out.parent.mkdir(parents=True, exist_ok=True)
    cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
    cfg["decoding"] = {"temperature": 0.8, "seed": "sum(ord(skeleton_id+arm))"}
    with Run("writer_grid", cfg, inputs=[SKELETONS, RAG, *sorted(PERSONAS.glob("*.json")),
                             *([a.claims_file] if a.content in ("claims", "sim") else [])],
             models=[a.hf_model] if a.hf_model else [],
             manifest_path=a.out.with_suffix(".manifest.json")) as runlog:
        t0, n_ok, ptok, ctok, lat = time.time(), 0, 0, 0, []
        with a.out.open("w", encoding="utf-8") as f, ThreadPoolExecutor(a.workers) as pool:
            for i, rec in enumerate(pool.map(run, jobs), 1):
                n_ok += bool(rec["text"])
                u = rec.get("usage") or {}
                ptok += u.get("prompt_tokens", 0)
                ctok += u.get("completion_tokens", 0)
                if "latency" in rec:
                    lat.append(rec["latency"])
                f.write(json.dumps(rec) + "\n")
                if i % 200 == 0:
                    print(f"{i}/{len(jobs)} ok={n_ok} {time.time()-t0:.0f}s", flush=True)
        wall = time.time() - t0
        runlog.outputs = [a.out]
        runlog.metrics = {"calls": len(jobs), "non_empty": n_ok, "prompt_tokens": ptok, "completion_tokens": ctok,
                          "mean_latency_s": round(sum(lat) / max(len(lat), 1), 3), "generation_wall_s": round(wall, 1),
                          "calls_per_s": round(len(jobs) / max(wall, 1e-9), 2)}
    print(f"DONE {a.model_label}: {n_ok}/{len(jobs)} non-empty in {wall:.0f}s", flush=True)


if __name__ == "__main__":
    main()

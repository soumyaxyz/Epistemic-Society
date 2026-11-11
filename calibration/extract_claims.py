"""Extract the real reference email's content as an ordered list of atomic claims.

For each skeleton in calibration/skeletons/dev_skeletons.jsonl the quoted/forwarded
text is stripped (strip_quoted), then a served LLM (temperature 0, JSON-schema
constrained, thinking off) lists the claims the writer of that email makes, in
order, each with its speech act. Deidentified placeholders (<DATE>, <NUMBER>,
<EMAIL>, ...) are kept verbatim; signatures, disclaimers, greetings and
attachment lists are dropped. Output: calibration/skeletons/dev_skeletons_claims.jsonl
(gitignored with the skeletons). These claims are the closed world that the
writer grid v2 hands every model.

Stdlib only; runs against the server started by ops/hpc/client.sbatch:
  python3 -m calibration.extract_claims --out calibration/skeletons/dev_skeletons_claims.jsonl
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from simulator.evaluation.llm_json import chat_json
from simulator.evaluation.textutil import strip_quoted

ROOT = Path(__file__).resolve().parents[1]
SKELETONS = ROOT / "calibration/skeletons/dev_skeletons.jsonl"
ACTS = ["inform", "request", "question", "propose", "commit", "decide", "thank", "apologize", "other"]
SCHEMA = {"type": "object", "properties": {"claims": {"type": "array", "items": {
    "type": "object", "properties": {"text": {"type": "string"}, "act": {"type": "string", "enum": ACTS}},
    "required": ["text", "act"]}}}, "required": ["claims"]}

PROMPT = """Below is a workplace email body. Placeholders such as <DATE>, <NUMBER>, <EMAIL> stand for removed specifics.

List the content of the email as an ordered list of ATOMIC CLAIMS: one short, self-contained sentence per distinct point the writer makes, in the order they appear. For each give the speech act: inform (states a fact), request (asks the reader to do something), question (asks for information), propose (suggests an option or plan), commit (promises the writer will do something), decide (announces a decision), thank, apologize, or other.

Rules:
- Stay faithful: use the email's own names, terms and numbers; keep placeholders exactly as written (<DATE>, <NUMBER>, ...). Do not add, infer or generalize anything.
- Each claim must be understandable on its own (resolve "it"/"this" with the email's own wording when possible).
- Do NOT include: greetings, sign-offs, signatures, job titles or phone blocks under the name, legal or confidentiality disclaimers, attachment lists, mailing-list footers, or pure pleasantries.
- If the email has no substantive content after removing those, return an empty list.

Email body:
\"\"\"
{body}
\"\"\"
"""


def extract(body: str, url: str, model: str) -> dict:
    body = body[:4000]
    if not body.strip():
        return {"claims": [], "error": None, "note": "empty_after_strip"}
    r = chat_json(PROMPT.format(body=body), SCHEMA, url=url, model=model, max_tokens=1500)
    if r["data"] is None:
        return {"claims": [], "error": r["error"], "note": "failed"}
    claims = [c for c in r["data"].get("claims", []) if c.get("text", "").strip()]
    return {"claims": claims, "error": None, "note": "ok" if claims else "no_claims",
            "completion_tokens": r["usage"].get("completion_tokens", 0)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions")
    ap.add_argument("--served-name", default="pkg-sim")
    ap.add_argument("--hf-model", default=None)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "calibration/skeletons/dev_skeletons_claims.jsonl")
    ap.add_argument("--input", type=Path, default=SKELETONS,
                    help="jsonl of emails; default the dev skeletons (id skeleton_id, text reference)")
    ap.add_argument("--id-field", default="skeleton_id")
    ap.add_argument("--text-field", default="reference")
    a = ap.parse_args()
    sks = [json.loads(l) for l in a.input.open(encoding="utf-8")]
    if a.limit:
        sks = sks[: a.limit]

    def run(sk):
        text = sk[a.text_field]
        if text.startswith("Subject:"):  # D11 targets: the subject line is not content
            text = text.split("\n\n", 1)[1] if "\n\n" in text else ""
        body = strip_quoted(text)
        return {a.id_field: sk[a.id_field], "message_id": sk.get("message_id"), **extract(body, a.url, a.served_name)}

    from simulator.runlog import Run
    cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
    cfg["decoding"] = {"temperature": 0, "json_schema": True, "thinking": False}
    with Run("extract_claims", cfg, inputs=[a.input], models=[a.hf_model] if a.hf_model else [],
             manifest_path=a.out.with_suffix(".manifest.json")) as runlog:
        t0, n_ok, n_claims = time.time(), 0, 0
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with a.out.open("w", encoding="utf-8") as f, ThreadPoolExecutor(a.workers) as pool:
            for i, rec in enumerate(pool.map(run, sks), 1):
                n_ok += rec["note"] in ("ok", "no_claims", "empty_after_strip")
                n_claims += len(rec["claims"])
                f.write(json.dumps(rec) + "\n")
                if i % 100 == 0:
                    print(f"{i}/{len(sks)} {time.time()-t0:.0f}s", flush=True)
        runlog.outputs = [a.out]
        runlog.metrics = {"skeletons": len(sks), "answered": n_ok, "claims": n_claims, "wall_s": round(time.time() - t0, 1)}
    print(f"DONE {n_ok}/{len(sks)} answered, {n_claims} claims", flush=True)


if __name__ == "__main__":
    main()

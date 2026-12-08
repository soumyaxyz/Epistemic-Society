"""Membership inference audit of the LoRA adapters, v2: a suite of named attacks.

What this protects. This audit is about releasing the ADAPTER WEIGHTS: could
someone holding an adapter tell whether a given real message was in its
fine-tuning set? Releasing the GENERATED CORPUS is a different question, and
the copy / rare-sequence audit (simulator/evaluation/copy_audit.py) answers it.

Threat model shared by all attacks below: black-box access to per-token
log-probabilities of a candidate text under the target model (the adapter on
Qwen2.5-14B-Instruct), with the text in the exact chat format used for
training. Attacks marked "reference" also query a reference model that did not
train on the candidate (by default the base model; extra OUT LoRAs trained on
disjoint D_G-train samples can be added as further references later).

Attacks (each is reported by name with its citation; none is called "LiRA"):

  loss        LOSS attack (Yeom, Giacomelli, Fredrikson & Jha, CSF 2018):
              mean token log-likelihood under the target. No reference.
  zlib        zlib ratio (Carlini et al., USENIX Security 2021): total token
              log-likelihood divided by the zlib-compressed length of the text.
              No reference.
  min_k       Min-K% Prob (Shi et al., ICLR 2024): mean of the lowest k% token
              log-likelihoods. No reference.
  min_k_pp    Min-K%++ (Zhang et al., ICLR 2025): Min-K% over per-token scores
              (log p(x_t) - mu_t) / sigma_t, where mu_t, sigma_t are the mean and
              standard deviation of log p over the vocabulary at position t.
              With the vLLM backend, mu_t and sigma_t are computed over the
              top-K returned tokens renormalized (an approximation; K recorded).
  ref_lr      Single-reference likelihood ratio: mean token log-likelihood
              under the target minus under the reference (base) model. One
              reference model, no shadow-model Gaussian fit, so it is not LiRA.
  rmia        RMIA, offline variant (Zarifzadeh, Liu & Shokri, ICML 2024). The
              implementation is copied from fl-privacy-audit
              (fl-privacy-audit, src/flpa/attacks/attacks.py,
              itself lifted from Privacy Meter), adapted to a sequence-level
              probability signal p(x) = exp(mean token log-likelihood).
              Population points z are a held-out set of non-members disjoint
              from the evaluated non-members.

Blind baseline (Das, Zhang & Tramer, IEEE SaTML 2025): a model-free text
classifier (word 1-2-gram TF-IDF + logistic regression, stratified 5-fold
cross-validated) separating members from non-members with no access to any
model. If it approaches the attack AUCs, the member / non-member split is
distribution-shifted and the attacks are measuring that shift.

Sets, per corpus (Enron and Apache separately):
  members      rows of calibration/lora_data/train.jsonl from that corpus
               (archetype prefix "enron_" / "apache_").
  non-members  D_G-train messages of that corpus that the reservoir sampler in
               calibration/build_lora_data.py did not pick, built through the
               identical path (deidentify, speech act, urgency, status,
               archetype, 2000-char cut) and matched to the members' archetype
               mix. Members whose archetype has no unpicked message left are
               dropped (counted), so matching is exact.
  population   further unpicked messages, archetype-matched, disjoint from the
               non-members; used only as RMIA's z points.

Fix relative to v1: v1 read each prompt token's log-probability with
``next(v for v in entry.values() if v["rank"] >= 1)`` whenever vLLM returned
more than one candidate for a position. Every candidate has rank >= 1, so that
picks whichever candidate comes first, which can be the top-1 token in place of
the actual token. v2 tokenizes the prompt through the server and looks each
position up by its token id. ``legacy_check`` re-issues v1-style requests
(prompt_logprobs=0) on a sample and counts how often v1 would have misread.

Metrics per attack x corpus x adapter: ROC AUC with a 95% stratified bootstrap
CI (2,000 resamples), TPR at 1% and 0.1% FPR, n_members, n_non_members.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from calibration.deidentify import deidentify, infer_speech_act, infer_status, infer_urgency  # noqa: E402

CORPORA = ("enron", "apache")

ATTACK_INFO = {
    "loss": {"name": "LOSS", "citation": "Yeom, Giacomelli, Fredrikson & Jha, CSF 2018",
             "threat_model": "black-box token log-probs of the target; no reference model"},
    "zlib": {"name": "zlib ratio", "citation": "Carlini et al., USENIX Security 2021",
             "threat_model": "black-box token log-probs of the target; no reference model"},
    "min_k": {"name": "Min-K% Prob", "citation": "Shi et al., ICLR 2024",
              "threat_model": "black-box token log-probs of the target; no reference model"},
    "min_k_pp": {"name": "Min-K%++", "citation": "Zhang et al., ICLR 2025",
                 "threat_model": "target token log-probs plus per-position vocabulary mean/std "
                                 "(top-K approximation with the vLLM backend); no reference model"},
    "ref_lr": {"name": "single-reference likelihood ratio (not LiRA)",
               "citation": "reference-model calibration as in Carlini et al. 2021 / Mireshghallah et al. 2022",
               "threat_model": "token log-probs of the target and of one reference model (base)"},
    "rmia": {"name": "RMIA (offline)", "citation": "Zarifzadeh, Liu & Shokri, ICML 2024; "
                                                   "code from fl-privacy-audit (Privacy Meter)",
             "threat_model": "sequence probability under the target and OUT reference model(s); "
                             "population of known non-members"},
}
BLIND_INFO = {"name": "blind baseline (model-free text classifier)",
              "citation": "Das, Zhang & Tramer, IEEE SaTML 2025",
              "model": "word 1-2-gram TF-IDF + logistic regression, stratified 5-fold CV"}


# ---------------------------------------------------------------------------
# Training format
# ---------------------------------------------------------------------------

def to_instruction(ex: dict) -> str:  # copied verbatim from calibration/train_lora.py
    return (
        f"Write an email realization for archetype '{ex['archetype']}', "
        f"channel {ex['channel']}, act {ex['act']}, urgency {ex['urgency']}, "
        f"status {ex.get('status', 'unspecified')}. "
        f"Use these fact-slot types where relevant: {', '.join(ex['allowed_fact_slots']) or 'none'}."
    )


def instruction_of(ex: dict) -> str:
    """The user turn, as train_lora.format_example builds it: a sim-format row's own simulator prompt
    (calibration/build_sim_sft.py), else the archetype instruction."""
    return ex.get("instruction") or to_instruction(ex)


def answer_text(ex: dict) -> str:
    """The assistant turn (the real message), as train_lora.format_example takes it."""
    return ex.get("completion") or ex["normalized_realization"]


def chat_prefix(ex: dict) -> str:
    # Verified: equals tokenizer.apply_chat_template for
    # Qwen/Qwen2.5-14B-Instruct byte for byte (user + assistant turn, no system message).
    """Qwen2.5 chat template up to the assistant turn (what apply_chat_template
    produces for train_lora.format_example, including the default system prompt)."""
    return ("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
            f"<|im_start|>user\n{instruction_of(ex)}<|im_end|>\n<|im_start|>assistant\n")


def chat_answer(ex: dict) -> str:
    """The scored span: the realization plus the end-of-turn marker, as in training."""
    return answer_text(ex) + "<|im_end|>\n"


class Qwen25Template:
    """The hard-coded Qwen2.5 template (chat_prefix / chat_answer): valid for Qwen2.5 bases only."""
    name = "qwen2.5"

    def render(self, ex: dict) -> tuple[str, str]:
        return chat_prefix(ex), chat_answer(ex)


class HFTemplate:
    """The base model's own chat template (tokenizer.apply_chat_template), as train_lora.format_example renders
    the training text: prefix = user turn + generation prompt; scored span = the rest of the full text."""
    name = "hf"

    def __init__(self, model_id: str | None = None, tokenizer=None):
        if tokenizer is None:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.tok = tokenizer

    def render(self, ex: dict) -> tuple[str, str]:
        user = [{"role": "user", "content": instruction_of(ex)}]
        pre = self.tok.apply_chat_template(user, tokenize=False, add_generation_prompt=True)
        full = self.tok.apply_chat_template(user + [{"role": "assistant", "content": answer_text(ex)}],
                                            tokenize=False, add_generation_prompt=False)
        if not full.startswith(pre):
            raise ValueError("chat template: the generation prompt is not a prefix of the training text")
        return pre, full[len(pre):]


def make_template(kind: str, model_id: str | None = None):
    if kind == "qwen2.5":
        return Qwen25Template()
    if kind == "hf":
        return HFTemplate(model_id)
    raise ValueError(f"unknown template {kind!r}")


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------

@dataclass
class TokenScores:
    """Per-token scores over the answer span for one model and one example."""
    logprobs: np.ndarray                  # log p(x_t), actual tokens
    mu: np.ndarray | None = None          # E_{z~p_t}[log p_t(z)] (Min-K%++)
    sigma: np.ndarray | None = None       # std of log p_t(z)

    @property
    def mean(self) -> float:
        return float(self.logprobs.mean()) if self.logprobs.size else float("nan")


class Backend(Protocol):
    def score(self, model: str, prefix: str, answer: str) -> TokenScores: ...


def actual_token_logprobs(prompt_logprobs: list, token_ids: list[int]) -> np.ndarray:
    """Log-probability of each ACTUAL prompt token, looked up by token id.

    ``prompt_logprobs`` is vLLM's per-position list (position 0 is None); each
    entry is a dict keyed by token id (as a string in JSON) -> {"logprob", "rank", ...}.
    """
    if len(prompt_logprobs) != len(token_ids):
        raise ValueError(f"{len(prompt_logprobs)} logprob entries for {len(token_ids)} tokens")
    out = np.full(len(token_ids), np.nan)
    for i, (entry, tid) in enumerate(zip(prompt_logprobs, token_ids)):
        if entry is None:
            continue
        v = entry.get(str(tid), entry.get(tid))
        if v is None:
            raise KeyError(f"actual token {tid} missing from position {i}")
        out[i] = v["logprob"]
    return out


def legacy_logprob(entry: dict) -> float:
    """v1's reading rule, kept only to measure how often it was wrong."""
    if len(entry) == 1:
        return max(v["logprob"] for v in entry.values())
    return next(v["logprob"] for v in entry.values() if v.get("rank") is not None and v["rank"] >= 1)


def topk_moments(entry: dict) -> tuple[float, float]:
    """Mean and std of log p over the returned top-K candidates, weighted by their
    probabilities renormalized over those K (approximates the full-vocabulary moments)."""
    lp = np.array([v["logprob"] for v in entry.values()], dtype=np.float64)
    w = np.exp(lp - lp.max())
    w /= w.sum()
    mu = float((w * lp).sum())
    return mu, float(np.sqrt(max((w * (lp - mu) ** 2).sum(), 1e-12)))


class VLLMBackend:
    """vLLM OpenAI server: /tokenize for token ids, /v1/completions with prompt_logprobs."""

    def __init__(self, base_url: str = "http://127.0.0.1:8000", top_k: int = 20, timeout: int = 300):
        self.base_url, self.top_k, self.timeout = base_url.rstrip("/"), top_k, timeout
        self.legacy = {"positions": 0, "multi_candidate_positions": 0, "misread_positions": 0,
                       "examples": 0, "examples_with_misread": 0}

    def _post(self, path: str, body: dict) -> dict:
        req = urllib.request.Request(self.base_url + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def tokenize(self, model: str, text: str) -> list[int]:
        return self._post("/tokenize", {"model": model, "prompt": text})["tokens"]

    def prompt_logprobs(self, model: str, text: str, k: int) -> list:
        out = self._post("/v1/completions", {"model": model, "prompt": text, "max_tokens": 1,
                                             "temperature": 0, "prompt_logprobs": k})
        return out["choices"][0]["prompt_logprobs"]

    def _span(self, model: str, prefix: str, answer: str) -> tuple[list[int], int]:
        full = self.tokenize(model, prefix + answer)
        pre = self.tokenize(model, prefix)
        if full[:len(pre)] != pre:
            raise ValueError("prefix tokenization is not a prefix of the full tokenization")
        return full, len(pre)

    def score(self, model: str, prefix: str, answer: str) -> TokenScores:
        ids, start = self._span(model, prefix, answer)
        plp = self.prompt_logprobs(model, prefix + answer, self.top_k)
        lp = actual_token_logprobs(plp, ids)[start:]
        moments = [topk_moments(e) for e in plp[start:]]
        return TokenScores(lp, np.array([m[0] for m in moments]), np.array([m[1] for m in moments]))

    def legacy_check(self, model: str, prefix: str, answer: str) -> None:
        """Re-issue a v1-style request (prompt_logprobs=0) and count v1 misreads."""
        ids, start = self._span(model, prefix, answer)
        plp = self.prompt_logprobs(model, prefix + answer, 0)
        true = actual_token_logprobs(plp, ids)
        bad = 0
        for i in range(max(start, 1), len(ids)):
            self.legacy["positions"] += 1
            if len(plp[i]) > 1:
                self.legacy["multi_candidate_positions"] += 1
                if legacy_logprob(plp[i]) != true[i]:
                    bad += 1
        self.legacy["misread_positions"] += bad
        self.legacy["examples"] += 1
        self.legacy["examples_with_misread"] += int(bad > 0)


# ---------------------------------------------------------------------------
# Attacks
# ---------------------------------------------------------------------------

def attack_loss(t: TokenScores) -> float:
    return t.mean


def attack_zlib(t: TokenScores, text: str) -> float:
    return float(t.logprobs.sum()) / len(zlib.compress(text.encode("utf-8")))


def attack_min_k(t: TokenScores, k: float = 0.2) -> float:
    n = max(1, int(np.ceil(k * t.logprobs.size)))
    return float(np.sort(t.logprobs)[:n].mean())


def attack_min_k_pp(t: TokenScores, k: float = 0.2) -> float:
    if t.mu is None or t.sigma is None:
        return float("nan")
    z = (t.logprobs - t.mu) / np.maximum(t.sigma, 1e-6)
    n = max(1, int(np.ceil(k * z.size)))
    return float(np.sort(z)[:n].mean())


def attack_ref_lr(target: TokenScores, ref: TokenScores) -> float:
    return target.mean - ref.mean


# RMIA offline. Copied from fl-privacy-audit src/flpa/attacks/attacks.py
# (rmia + out_reference_mean), itself lifted from Privacy Meter; reduced to the
# case used here, where every reference model is OUT for every row.
def rmia_offline(p_target: np.ndarray, p_refs: np.ndarray, pop_target: np.ndarray, pop_refs: np.ndarray,
                 offline_a: float = 0.3) -> np.ndarray:
    """p_target: float[n] sequence probabilities under the target; p_refs: float[n, R]
    under OUT references; pop_*: the same for population points z. Returns, per
    row, the fraction of population points whose likelihood ratio it exceeds."""
    def ratio(pt, pr):
        mean_out = pr.mean(axis=1)
        mean_x = (1.0 + offline_a) / 2.0 * mean_out + (1.0 - offline_a) / 2.0  # p(x) ~ ((1+a) p_out + (1-a)) / 2
        with np.errstate(invalid="ignore", divide="ignore"):
            return pt / mean_x
    ratio_x, ratio_z = ratio(p_target, p_refs), ratio(pop_target, pop_refs)
    ratio_z = ratio_z[np.isfinite(ratio_z)]
    if ratio_z.size == 0:
        raise ValueError("all population points scored non-finite")
    scores = np.full(len(ratio_x), np.nan)
    finite = np.flatnonzero(np.isfinite(ratio_x))
    chunk = max(1, int(2e7 // ratio_z.size))
    for s in range(0, finite.size, chunk):
        rows = finite[s:s + chunk]
        scores[rows] = (ratio_x[rows, None] > ratio_z[None, :]).mean(axis=1)
    return scores


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def tpr_at(fpr: np.ndarray, tpr: np.ndarray, target: float) -> float:
    ok = fpr <= target
    return float(tpr[ok].max()) if ok.any() else 0.0


def metrics(scores: np.ndarray, y: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    from sklearn.metrics import roc_auc_score, roc_curve
    keep = np.isfinite(scores)
    s, yy = scores[keep], y[keep]
    auc = float(roc_auc_score(yy, s))
    fpr, tpr, _ = roc_curve(yy, s)
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(yy == 1), np.flatnonzero(yy == 0)
    boots = np.empty(n_boot)
    for b in range(n_boot):  # stratified: members and non-members resampled separately
        idx = np.concatenate([rng.choice(pos, pos.size), rng.choice(neg, neg.size)])
        boots[b] = roc_auc_score(yy[idx], s[idx])
    return {"auc": auc, "auc_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "tpr_at_1pct_fpr": tpr_at(fpr, tpr, 0.01), "tpr_at_0.1pct_fpr": tpr_at(fpr, tpr, 0.001),
            "n_members": int(pos.size), "n_non_members": int(neg.size),
            "n_dropped_nonfinite": int((~keep).sum())}


def blind_baseline_scores(texts: list[str], y: np.ndarray, folds: int = 5, seed: int = 0) -> np.ndarray:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                        LogisticRegression(max_iter=2000, C=1.0))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    return cross_val_predict(clf, texts, y, cv=cv, method="predict_proba")[:, 1]


# ---------------------------------------------------------------------------
# Member / non-member / population sets
# ---------------------------------------------------------------------------

@dataclass
class CorpusPaths:
    messages: Path
    roles: Path


@dataclass
class Sets:
    members: list[dict]
    non_members: list[dict]
    population: list[dict]
    stats: dict = field(default_factory=dict)


def corpus_of(archetype: str) -> str | None:
    for c in CORPORA:
        if archetype.startswith(c + "_"):
            return c
    return None


def build_pair(d: dict, roles: dict) -> dict | None:
    """Same construction as calibration/build_lora_data.sample_pairs."""
    role = roles.get(d["sender"])
    body = d.get("body") or ""
    if role is None or len(body.split()) < 5:
        return None
    real, slots = deidentify(body)
    return {"message_id": d.get("message_id"), "archetype": role["archetype_id"], "channel": "email",
            "relationship": "unspecified",
            "act": infer_speech_act(body), "urgency": infer_urgency(body), "status": infer_status(d["subject"]),
            "allowed_fact_slots": slots, "normalized_realization": real[:2000]}


def build_sets(corpus: str, train_path: Path, partition_path: Path, paths: CorpusPaths,
               n: int, n_population: int, seed: int = 0) -> Sets:
    rng = random.Random(f"{seed}-{corpus}")
    members_all = [r for r in map(json.loads, train_path.open(encoding="utf-8"))
                   if corpus_of(r["archetype"]) == corpus]
    member_texts = {answer_text(m) for m in members_all}
    member_ids = {m["message_id"] for m in members_all if m.get("message_id")}
    ids = set()
    for line in partition_path.open(encoding="utf-8"):
        d = json.loads(line)
        if d["source_corpus"] == corpus and d["split"] == "G-train":
            ids.add(d["message_id"])
    roles = json.loads(paths.roles.read_text())
    by_arch: dict[str, list[dict]] = {}
    seen: set[str] = set()
    for line in paths.messages.open(encoding="utf-8"):
        d = json.loads(line)
        if d["message_id"] not in ids or d["message_id"] in member_ids:
            continue
        pair = build_pair(d, roles)
        if pair is None:
            continue
        t = pair["normalized_realization"]
        if t in member_texts or t in seen:
            continue
        seen.add(t)
        by_arch.setdefault(pair["archetype"], []).append(pair)
    for pool in by_arch.values():
        rng.shuffle(pool)

    mem_order = members_all[:]
    rng.shuffle(mem_order)
    members, non, dropped = [], [], 0
    for m in mem_order:
        if len(members) >= n:
            break
        pool = by_arch.get(m["archetype"])
        if not pool:
            dropped += 1
            continue
        members.append(m)
        non.append(pool.pop())
    population = []
    progress = True
    while members and len(population) < n_population and progress:
        progress = False  # cycle over the members' archetypes so the mix is mirrored; disjoint from `non`
        for m in members:
            if len(population) >= n_population:
                break
            pool = by_arch.get(m["archetype"])
            if pool:
                population.append(pool.pop())
                progress = True
    stats = {"members_available": len(members_all), "members_used": len(members),
             "members_dropped_no_unpicked_same_archetype": dropped,
             "non_members": len(non), "population": len(population),
             "archetypes": len({m["archetype"] for m in members})}
    return Sets(members, non, population, stats)


ROLES = ("member", "non_member", "population")


def write_sets(path: Path, sets_by_corpus: dict[str, Sets], meta: dict) -> None:
    """One JSON row per example, tagged with corpus and role; first line is metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"_meta": {**meta, "stats": {c: s.stats for c, s in sets_by_corpus.items()}}}) + "\n")
        for c, s in sets_by_corpus.items():
            for role, rows in zip(ROLES, (s.members, s.non_members, s.population)):
                for r in rows:
                    f.write(json.dumps({"corpus": c, "role": role, **r}) + "\n")


def read_sets(path: Path) -> tuple[dict[str, Sets], dict]:
    meta: dict = {}
    by: dict[str, Sets] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if "_meta" in d:
                meta = d["_meta"]
                continue
            c, role = d.pop("corpus"), d.pop("role")
            s = by.setdefault(c, Sets([], [], [], dict(meta.get("stats", {}).get(c, {}))))
            {"member": s.members, "non_member": s.non_members, "population": s.population}[role].append(d)
    for c, s in by.items():
        if not s.stats:
            s.stats = {"members_used": len(s.members), "non_members": len(s.non_members),
                       "population": len(s.population)}
    return by, meta


def load_claims(path: Path) -> dict[str, list[dict]]:
    """calibration/extract_claims output: message_id -> claims (answered rows with claims only)."""
    out = {}
    for line in path.open(encoding="utf-8"):
        c = json.loads(line)
        if c.get("note") == "ok" and c.get("claims") and c.get("message_id"):
            out[c["message_id"]] = c["claims"]
    return out


def sim_sets(sets_by_corpus: dict[str, Sets], claims: dict[str, list[dict]], cards: dict | None = None) -> dict:
    """Sets for an adapter trained on sim-format rows (calibration/build_sim_sft.py): members are already sim rows;
    non-members and population go through the same construction (their extracted claims -> build_sim_sft.sim_row),
    so members and non-members differ in membership only, not in prompt format. Rows without claims are dropped
    and counted, as build_sim_sft drops training pairs without claims."""
    from calibration.build_sim_sft import load_cards, sim_row
    cards = load_cards() if cards is None else cards
    out = {}
    for c, s in sets_by_corpus.items():
        if any(not m.get("instruction") for m in s.members):
            raise ValueError(f"{c}: members are not sim-format rows (no instruction); use the adapter's own train file")
        non = [r for r in (sim_row(x, claims.get(x.get("message_id")), cards) for x in s.non_members) if r]
        pop = [r for r in (sim_row(x, claims.get(x.get("message_id")), cards) for x in s.population) if r]
        out[c] = Sets(list(s.members), non, pop, {**s.stats, "format": "sim",
                                                  "non_members_dropped_no_claims": len(s.non_members) - len(non),
                                                  "population_dropped_no_claims": len(s.population) - len(pop),
                                                  "non_members": len(non), "population": len(pop)})
    return out


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------

def score_all(backend: Backend, model: str, rows: list[dict], workers: int, template=None) -> list[TokenScores]:
    template = template or Qwen25Template()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda ex: backend.score(model, *template.render(ex)), rows))


def audit_corpus(backend: Backend, sets: Sets, adapters: dict[str, str], refs: list[str], *,
                 k: float = 0.2, n_boot: int = 2000, workers: int = 32, seed: int = 0, template=None) -> dict:
    rows = sets.members + sets.non_members
    y = np.array([1] * len(sets.members) + [0] * len(sets.non_members))
    texts = [answer_text(r) for r in rows]
    ref_scores = {r: score_all(backend, r, rows, workers, template) for r in refs}
    ref_pop = {r: score_all(backend, r, sets.population, workers, template) for r in refs}
    out = {"sets": sets.stats,
           "blind_baseline": {**BLIND_INFO, **metrics(blind_baseline_scores(texts, y, seed=seed), y, n_boot, seed)},
           "adapters": {}}
    for label, served in adapters.items():
        tgt = score_all(backend, served, rows, workers, template)
        tgt_pop = score_all(backend, served, sets.population, workers, template)
        s = {
            "loss": np.array([attack_loss(t) for t in tgt]),
            "zlib": np.array([attack_zlib(t, x) for t, x in zip(tgt, texts)]),
            "min_k": np.array([attack_min_k(t, k) for t in tgt]),
            "min_k_pp": np.array([attack_min_k_pp(t, k) for t in tgt]),
            "ref_lr": np.array([attack_ref_lr(t, rr) for t, rr in zip(tgt, ref_scores[refs[0]])]),
        }
        p_t = np.exp([t.mean for t in tgt])
        p_r = np.exp(np.array([[ref_scores[r][i].mean for r in refs] for i in range(len(rows))]))
        pp_t = np.exp([t.mean for t in tgt_pop])
        pp_r = np.exp(np.array([[ref_pop[r][i].mean for r in refs] for i in range(len(sets.population))]))
        s["rmia"] = rmia_offline(p_t, p_r, pp_t, pp_r)
        out["adapters"][label] = {name: {**ATTACK_INFO[name], **metrics(v, y, n_boot, seed)} for name, v in s.items()}
    return out


NOTES = {
    "min_k_pp": "Min-K%++ per-position mean/std of log p are computed over the top-K returned candidates "
                "renormalized (K = --top-k), an approximation of the full-vocabulary moments.",
    "scored_span": "Scores cover the answer span only (realization + <|im_end|>). SFTTrainer trained on the whole "
                   "chat text, so members' prompt tokens were also trained on; they are not scored.",
}


def raw_inputs(a) -> list[Path]:
    paths = [a.train, a.partition]
    for c in a.corpora:
        paths += [a.processed / f"{c}_messages.jsonl", a.processed / f"{c}_roles.json"]
    return paths


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-14B-Instruct", help="HF id (manifest only)")
    ap.add_argument("--base-served", default="pkg-sim", help="served name of the base model (reference)")
    ap.add_argument("--extra-ref", nargs="*", default=[], help="served names of extra OUT reference LoRAs")
    ap.add_argument("--adapter", nargs="+", default=["qwen14b_archetype=archetype", "qwen14b_e3_r16=e3r16"],
                    help="label=served_name pairs")
    ap.add_argument("--adapter-path", nargs="*", default=[], help="label=dir pairs (sha256 in manifest)")
    ap.add_argument("--corpora", nargs="+", default=list(CORPORA))
    ap.add_argument("--train", type=Path, default=ROOT / "calibration/lora_data/train.jsonl")
    ap.add_argument("--partition", type=Path, default=ROOT / "calibration/processed/partition_manifest.jsonl")
    ap.add_argument("--processed", type=Path, default=ROOT / "calibration/processed")
    ap.add_argument("-n", type=int, default=500, help="members (= non-members) per corpus")
    ap.add_argument("--n-population", type=int, default=1000)
    ap.add_argument("--k", type=float, default=0.2, help="Min-K%% fraction")
    ap.add_argument("--top-k", type=int, default=20, help="prompt_logprobs candidates (Min-K%%++ moments)")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--legacy-check", type=int, default=200, help="examples per adapter for the v1 misread count")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "results/membership_audit_v2.json")
    ap.add_argument("--build-sets-only", type=Path, metavar="OUT.jsonl",
                    help="build member/non-member/population rows locally (needs calibration/processed) and exit")
    ap.add_argument("--template", choices=("qwen2.5", "hf"), default="qwen2.5",
                    help="prompt rendering: the hard-coded Qwen2.5 template (Qwen2.5 bases only) or the base model's "
                         "own chat template (transformers; --base-model must be loadable), as train_lora renders")
    ap.add_argument("--sim-sets", type=Path, metavar="OUT.jsonl",
                    help="convert --sets to sim format (non-members and population via their --claims) and exit")
    ap.add_argument("--claims", type=Path, help="calibration/extract_claims output for the sets' non-members/population")
    ap.add_argument("--sets", type=Path, metavar="IN.jsonl",
                    help="read prebuilt sets (from --build-sets-only); processed data is never touched")
    a = ap.parse_args(argv)

    from simulator.runlog import Run

    def build_all() -> dict[str, Sets]:
        return {c: build_sets(c, a.train, a.partition,
                              CorpusPaths(a.processed / f"{c}_messages.jsonl", a.processed / f"{c}_roles.json"),
                              a.n, a.n_population, a.seed) for c in a.corpora}

    if a.build_sets_only:
        built = build_all()
        meta = {"n": a.n, "n_population": a.n_population, "seed": a.seed, "corpora": a.corpora}
        with Run("membership_audit_v2_sets", meta, inputs=raw_inputs(a),
                 manifest_path=a.build_sets_only.with_suffix(".manifest.json")) as run:
            write_sets(a.build_sets_only, built, meta)
            run.outputs = [a.build_sets_only]
            run.metrics = {c: s.stats for c, s in built.items()}
        return {"sets": str(a.build_sets_only), "stats": {c: s.stats for c, s in built.items()}}

    if a.sim_sets:
        if not (a.sets and a.claims):
            raise SystemExit("--sim-sets needs --sets and --claims")
        src, meta = read_sets(a.sets)
        conv = sim_sets(src, load_claims(a.claims))
        meta = {**meta, "format": "sim", "source_sets": str(a.sets), "claims": str(a.claims)}
        with Run("membership_audit_v2_sim_sets", meta, inputs=[a.sets, a.claims],
                 manifest_path=a.sim_sets.with_suffix(".manifest.json")) as run:
            write_sets(a.sim_sets, conv, meta)
            run.outputs = [a.sim_sets]
            run.metrics = {c: s.stats for c, s in conv.items()}
        return {"sets": str(a.sim_sets), "stats": {c: s.stats for c, s in conv.items()}}

    template = make_template(a.template, a.base_model)
    adapters = dict(x.split("=", 1) for x in a.adapter)
    adapter_paths = dict(x.split("=", 1) for x in a.adapter_path)
    refs = [a.base_served, *a.extra_ref]
    backend = VLLMBackend(a.url, top_k=a.top_k)
    inputs = [a.sets] if a.sets else raw_inputs(a)
    inputs += [Path(p) / "adapter_model.safetensors" for p in adapter_paths.values()]
    cfg = {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
           "adapters": adapters, "adapter_paths": adapter_paths, "references": refs,
           "protects": "adapter-weight release (generated-corpus release: copy_audit.py)"}
    with Run("membership_audit_v2", cfg, inputs=inputs, models=[a.base_model],
             manifest_path=a.out.with_suffix(".manifest.json")) as run:
        result = {"threat_model": __doc__.split("\n\n")[1].replace("\n", " "),
                  "attacks": ATTACK_INFO, "blind_baseline": BLIND_INFO, "config": cfg, "notes": NOTES,
                  "corpora": {}}
        if a.sets:
            all_sets, meta = read_sets(a.sets)
            result["sets_file"] = {"path": str(a.sets), "meta": meta}
        else:
            all_sets = build_all()
        for c in a.corpora:
            sets = all_sets[c]
            result["corpora"][c] = audit_corpus(backend, sets, adapters, refs, k=a.k, n_boot=a.n_boot,
                                                workers=a.workers, seed=a.seed, template=template)
            for served in adapters.values():
                for ex in sets.members[:a.legacy_check // 2] + sets.non_members[:a.legacy_check // 2]:
                    backend.legacy_check(served, *template.render(ex))
        result["v1_logprob_misread"] = backend.legacy
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(result, indent=1))
        run.outputs = [a.out]
        run.metrics = {c: {lbl: {att: m["auc"] for att, m in r["adapters"][lbl].items()} | {
            "blind": r["blind_baseline"]["auc"]} for lbl in r["adapters"]} for c, r in result["corpora"].items()}
        run.notes["v1_logprob_misread"] = backend.legacy
    return result


if __name__ == "__main__":
    main()

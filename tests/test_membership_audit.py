import hashlib
import json
import random

import numpy as np

from simulator.evaluation import membership_audit as ma


class FakeBackend:
    """Token = whitespace word. Base log-probs depend only on the text; the
    adapter adds +delta per token on member texts (memorization), nothing else."""

    def __init__(self, member_texts: set[str], delta: float = 0.6):
        self.members, self.delta = member_texts, delta

    def score(self, model, prefix, answer):
        text = answer.replace("<|im_end|>\n", "")
        words = text.split()
        seed = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
        r = np.random.default_rng(seed)
        lp = r.normal(-2.5, 0.8, len(words)).clip(max=-0.01)
        if model != "base":
            lp = lp + r.normal(0.0, 0.2, len(words))
            if text in self.members:
                lp = np.minimum(lp + self.delta, -0.01)
        return ma.TokenScores(lp, np.full(len(words), -3.0), np.full(len(words), 1.0))


def _texts(n, seed):
    vocab = [f"w{i}" for i in range(300)]
    r = random.Random(seed)
    return [" ".join(r.choice(vocab) for _ in range(r.randint(20, 60))) for _ in range(n)]


def _row(text, arch="enron_a_0"):
    return {"archetype": arch, "channel": "email", "relationship": "unspecified", "act": "inform",
            "urgency": "low", "status": "unspecified", "allowed_fact_slots": [], "normalized_realization": text}


def test_attacks_beat_chance_and_blind_baseline_does_not():
    mem, non, pop = _texts(200, 1), _texts(200, 2), _texts(150, 3)
    sets = ma.Sets([_row(t) for t in mem], [_row(t) for t in non], [_row(t) for t in pop], {"n": 200})
    out = ma.audit_corpus(FakeBackend(set(mem)), sets, {"adapter": "lora"}, ["base"], n_boot=200, workers=4)
    res = out["adapters"]["adapter"]
    assert set(res) == {"loss", "zlib", "min_k", "min_k_pp", "ref_lr", "rmia"}
    for name, m in res.items():
        assert m["auc"] > 0.75, (name, m["auc"])
        assert m["citation"] and m["threat_model"]
        lo, hi = m["auc_ci95"]
        assert lo <= m["auc"] <= hi
        assert m["n_members"] == m["n_non_members"] == 200
    assert out["blind_baseline"]["auc"] < 0.65
    assert "LiRA" not in res["ref_lr"]["name"].replace("not LiRA", "")


def test_token_id_lookup_fixes_v1_misread():
    # Position 1: actual token 42 (rank 3) is listed AFTER the top-1 token 7.
    plp = [None,
           {"7": {"logprob": -0.1, "rank": 1}, "42": {"logprob": -4.0, "rank": 3}},
           {"9": {"logprob": -0.5, "rank": 1}}]
    ids = [100, 42, 9]
    got = ma.actual_token_logprobs(plp, ids)
    assert got[1] == -4.0 and got[2] == -0.5
    assert ma.legacy_logprob(plp[1]) == -0.1          # v1 read the top-1 token's log-prob
    assert ma.legacy_logprob(plp[2]) == -0.5          # single-candidate positions were fine


def test_topk_moments_and_metrics_shape():
    mu, sd = ma.topk_moments({"1": {"logprob": np.log(0.5)}, "2": {"logprob": np.log(0.5)}})
    assert np.isclose(mu, np.log(0.5)) and sd < 1e-3
    y = np.array([1] * 50 + [0] * 50)
    m = ma.metrics(np.r_[np.ones(50), np.zeros(50)], y, n_boot=50)
    assert m["auc"] == 1.0 and m["tpr_at_1pct_fpr"] == 1.0


def _write_corpus(tmp, corpus, senders, n_msgs, start):
    roles = {s: {"archetype_id": f"{corpus}_{a}"} for s, a in senders.items()}
    (tmp / f"{corpus}_roles.json").write_text(json.dumps(roles))
    msgs, parts = [], []
    r = random.Random(start)
    for i in range(n_msgs):
        mid = f"{corpus}-{i}"
        body = f"message {i} from {corpus} " + " ".join(f"tok{r.randint(0, 999)}" for _ in range(12))
        msgs.append({"message_id": mid, "sender": r.choice(list(senders)), "subject": "hi", "body": body})
        parts.append({"message_id": mid, "source_corpus": corpus, "split": "G-train" if i % 5 else "G-dev"})
    with (tmp / f"{corpus}_messages.jsonl").open("w") as f:
        for m in msgs:
            f.write(json.dumps(m) + "\n")
    return msgs, parts, roles


def _corpus_fixture(tmp_path):
    em, ep, er = _write_corpus(tmp_path, "enron", {"a@x": "boss_0", "b@x": "clerk_1"}, 200, 1)
    am, ap, ar = _write_corpus(tmp_path, "apache", {"c@y": "core", "d@y": "casual"}, 200, 2)
    with (tmp_path / "partition.jsonl").open("w") as f:
        for p in ep + ap:
            f.write(json.dumps(p) + "\n")
    gtrain = {p["message_id"] for p in ep + ap if p["split"] == "G-train"}
    train = []
    for msgs, roles in ((em, er), (am, ar)):  # members: every 3rd G-train message, built like build_lora_data
        train += [ma.build_pair(m, roles) for m in msgs if m["message_id"] in gtrain][::3]
    with (tmp_path / "train.jsonl").open("w") as f:
        for t in train:
            f.write(json.dumps(t) + "\n")
    dev_texts = {ma.build_pair(m, er)["normalized_realization"] for m in em if m["message_id"] not in gtrain}
    return train, dev_texts


def test_per_corpus_split_construction(tmp_path):
    train, dev_texts = _corpus_fixture(tmp_path)
    for corpus in ("enron", "apache"):
        s = ma.build_sets(corpus, tmp_path / "train.jsonl", tmp_path / "partition.jsonl",
                          ma.CorpusPaths(tmp_path / f"{corpus}_messages.jsonl", tmp_path / f"{corpus}_roles.json"),
                          n=30, n_population=20)
        assert len(s.members) == len(s.non_members) == 30
        assert all(ma.corpus_of(r["archetype"]) == corpus for r in s.members + s.non_members + s.population)
        mem_t = {r["normalized_realization"] for r in train}
        non_t = [r["normalized_realization"] for r in s.non_members]
        pop_t = [r["normalized_realization"] for r in s.population]
        assert not (set(non_t) & mem_t) and not (set(pop_t) & mem_t)
        assert not (set(non_t) & set(pop_t))
        assert not (set(non_t) & dev_texts)                          # only D_G-train
        assert sorted(r["archetype"] for r in s.members) == sorted(r["archetype"] for r in s.non_members)
        assert s.stats["members_used"] == 30


def test_vllm_backend_reads_answer_span_by_token_id(monkeypatch):
    """Fake vLLM server: tokens are characters; at every odd position the top-1
    decoy (id 0) is listed before the actual token, as vLLM may do."""
    be = ma.VLLMBackend("http://fake", top_k=2)

    def post(path, body):
        ids = [ord(c) for c in body["prompt"]]
        if path == "/tokenize":
            return {"tokens": ids}
        plp = [None]
        for i, t in enumerate(ids[1:], start=1):
            actual = {"logprob": -float(t % 7 + 1), "rank": 2}
            plp.append({"0": {"logprob": -0.01, "rank": 1}, str(t): actual} if i % 2 else {str(t): actual | {"rank": 1}})
        return {"choices": [{"prompt_logprobs": plp}]}

    monkeypatch.setattr(be, "_post", post)
    prefix, answer = "PREFIX:", "hello world"
    ts = be.score("m", prefix, answer)
    assert ts.logprobs.tolist() == [-float(ord(c) % 7 + 1) for c in answer]
    assert ts.mu is not None and len(ts.mu) == len(answer)
    be.legacy_check("m", prefix, answer)
    multi = sum(1 for i in range(len(prefix), len(prefix + answer)) if i % 2)
    assert be.legacy["multi_candidate_positions"] == multi
    assert be.legacy["misread_positions"] == multi and be.legacy["examples_with_misread"] == 1


class _FakeVLLM(FakeBackend):
    def __init__(self, *args, **kw):
        super().__init__(set(), 0.0)
        self.legacy = {"examples": 0}

    def legacy_check(self, *args):
        self.legacy["examples"] += 1


def test_prebuilt_sets_roundtrip_and_cluster_run(tmp_path, monkeypatch):
    import simulator.runlog as runlog
    monkeypatch.setattr(runlog, "ROOT", tmp_path)          # keep results/runs/index.jsonl out of the repo
    _corpus_fixture(tmp_path)
    common = ["--train", str(tmp_path / "train.jsonl"), "--partition", str(tmp_path / "partition.jsonl"),
              "--processed", str(tmp_path), "-n", "20", "--n-population", "15"]
    sets_path = tmp_path / "mia_sets" / "sets_v2.jsonl"
    ma.main(common + ["--build-sets-only", str(sets_path)])
    loaded, meta = ma.read_sets(sets_path)
    assert meta["n"] == 20 and set(loaded) == {"enron", "apache"}
    for c in ("enron", "apache"):
        direct = ma.build_sets(c, tmp_path / "train.jsonl", tmp_path / "partition.jsonl",
                               ma.CorpusPaths(tmp_path / f"{c}_messages.jsonl", tmp_path / f"{c}_roles.json"), 20, 15)
        assert loaded[c].members == direct.members and loaded[c].non_members == direct.non_members
        assert loaded[c].population == direct.population and loaded[c].stats == direct.stats

    # Cluster mode: processed data deleted; only the sets file is read.
    for f in ("enron_messages.jsonl", "apache_messages.jsonl", "partition.jsonl"):
        (tmp_path / f).unlink()
    monkeypatch.setattr(ma, "VLLMBackend", _FakeVLLM)
    out = tmp_path / "audit.json"
    res = ma.main(["--sets", str(sets_path), "--adapter", "a=lora", "--base-served", "base",
                   "--n-boot", "50", "--workers", "2", "--out", str(out)])
    assert set(res["corpora"]) == {"enron", "apache"} and "min_k_pp" in res["notes"]
    man = json.loads(out.with_suffix(".manifest.json").read_text())
    assert man["inputs"][str(sets_path)] == runlog.sha256(sets_path)


# ------------------------------------------------------------ chat templates and sim-format sets (2026-12-08)

class _FakeTok:
    """A chat template with a system turn, like Qwen2.5's: 'S|' + 'U:<user>|' [+ 'A:' (gen) | 'A:<asst>#']."""

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
        out = "S|"
        for m in msgs:
            out += f"U:{m['content']}|" if m["role"] == "user" else f"A:{m['content']}#"
        return out + ("A:" if add_generation_prompt else "")


def test_hf_template_renders_like_train_lora_and_reads_sim_rows():
    t = ma.HFTemplate(tokenizer=_FakeTok())
    legacy_row = _row("the body")
    pre, ans = t.render(legacy_row)
    assert pre == f"S|U:{ma.to_instruction(legacy_row)}|A:" and ans == "the body#"
    sim = {"archetype": "enron_a_0", "instruction": "WRITE THIS", "completion": "real mail"}
    assert t.render(sim) == ("S|U:WRITE THIS|A:", "real mail#")
    assert ma.Qwen25Template().render(sim)[0].endswith("<|im_start|>user\nWRITE THIS<|im_end|>\n<|im_start|>assistant\n")


def test_hf_template_refuses_a_generation_prompt_that_is_not_a_prefix():
    class Bad(_FakeTok):
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
            return ("X" if add_generation_prompt else "") + super().apply_chat_template(msgs, tokenize, False)
    import pytest
    with pytest.raises(ValueError):
        ma.HFTemplate(tokenizer=Bad()).render(_row("b"))


def test_qwen25_path_is_byte_identical_to_the_qwen25_chat_template():
    """The hard-coded path equals Qwen2.5-14B-Instruct's own template, so --template qwen2.5 and --template hf
    give the same text, hence the same tokens, for Qwen2.5 bases (legacy and sim-format rows)."""
    import pytest
    tr = pytest.importorskip("transformers")
    try:
        tok = tr.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-14B-Instruct")
    except Exception as e:  # offline and not cached
        pytest.skip(f"Qwen2.5 tokenizer not available: {e}")
    hf, old = ma.HFTemplate(tokenizer=tok), ma.Qwen25Template()
    for ex in (_row("Hi Mark,\nthe numbers are in.\n-J"),
               {"archetype": "enron_a_0", "instruction": "You are writing an email.\nFacts:\n- x", "completion": "Done."}):
        assert hf.render(ex) == old.render(ex)
        assert tok("".join(hf.render(ex)))["input_ids"] == tok("".join(old.render(ex)))["input_ids"]


def _sim_train(tmp_path, train):
    """train_sim.jsonl rows (build_sim_sft fields) for the same members."""
    path = tmp_path / "train_sim.jsonl"
    with path.open("w") as f:
        for t in train:
            f.write(json.dumps({"message_id": t["message_id"], "archetype": t["archetype"], "status": "new",
                                "instruction": f"PROMPT {t['message_id']}",
                                "completion": t["normalized_realization"]}) + "\n")
    return path


def test_build_sets_reads_a_sim_train_file_and_excludes_members_by_id(tmp_path):
    train, dev_texts = _corpus_fixture(tmp_path)
    sim = _sim_train(tmp_path, train)
    mids = {t["message_id"] for t in train}
    s = ma.build_sets("enron", sim, tmp_path / "partition.jsonl",
                      ma.CorpusPaths(tmp_path / "enron_messages.jsonl", tmp_path / "enron_roles.json"),
                      n=30, n_population=20)
    assert len(s.members) == len(s.non_members) == 30
    assert all(m["instruction"].startswith("PROMPT") for m in s.members)
    assert not ({r["message_id"] for r in s.non_members + s.population} & mids)
    assert not ({r["normalized_realization"] for r in s.non_members} & dev_texts)


def test_sim_sets_converts_non_members_through_build_sim_sft(tmp_path):
    from calibration.build_sim_sft import sim_row
    train, _ = _corpus_fixture(tmp_path)
    sim = _sim_train(tmp_path, train)
    s = ma.build_sets("enron", sim, tmp_path / "partition.jsonl",
                      ma.CorpusPaths(tmp_path / "enron_messages.jsonl", tmp_path / "enron_roles.json"),
                      n=20, n_population=10)
    claims = {r["message_id"]: [{"text": f"fact of {r['message_id']}", "act": "inform"}]
              for r in s.non_members[1:] + s.population}  # the first non-member has no claims
    out = ma.sim_sets({"enron": s}, claims, cards={})["enron"]
    assert out.members == s.members
    assert len(out.non_members) == 19 and out.stats["non_members_dropped_no_claims"] == 1
    assert len(out.population) == len(s.population)
    x = s.non_members[1]
    assert out.non_members[0] == sim_row(x, claims[x["message_id"]], {})
    assert all(r["instruction"] and r["completion"] for r in out.non_members + out.population)
    import pytest
    with pytest.raises(ValueError):  # members from the archetype train file are not sim rows
        legacy = ma.build_sets("enron", tmp_path / "train.jsonl", tmp_path / "partition.jsonl",
                               ma.CorpusPaths(tmp_path / "enron_messages.jsonl", tmp_path / "enron_roles.json"),
                               n=5, n_population=5)
        ma.sim_sets({"enron": legacy}, claims, cards={})

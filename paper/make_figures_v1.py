"""Paper figures on the v1.0 engine (tag engine-v11), in the style of paper/make_figures.py.

  python paper/make_figures_v1.py structure --world meridian_2001 --sampled RUN... --naive RUN... [--name fig_structure]
  python paper/make_figures_v1.py provenance --run RUN --fact F-BUDGET
  python paper/make_figures_v1.py live --metrics METRICS.json [METRICS.json ...] --judge-labels LABEL ...
  python paper/make_figures_v1.py benchmark --scores SCORES.json

structure2  the same for several worlds, one row each (--row LABEL WORLD SAMPLED_GLOB NAIVE_GLOB), one shared
            Enron rhythm.
structure   reply-latency CDF and weekly rhythm against Enron D_G-dev; the naive arm runs the same world and seeds
            without a calibration overlay (hand-set working-window rates), the sampled arm with --calibration enron_v6
            --archetypes sampled. Both sides use conversation threads, as in the triangulation.
provenance  one world fact's spread among the tracked agents: email deliveries (line: until read) and the first
            acquisition per agent, by channel; meetings, conversations in person and word of mouth are unobserved.
live        claim funnel and the share of emails a judge flags with a fact the act did not authorize, by speech act
            (outputs of simulator.evaluation.live_run score, one per judge).
benchmark   accuracy by stratum (outputs of simulator.benchmark.score).
Each command writes <name>.pdf, <name>.png and <name>.stats.json to --out.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_figures as base  # noqa: E402  (style, palette, sizes, save)

plt, C, INK, INK2, COL1, COL2 = base.plt, base.C, base.INK, base.INK2, base.COL1, base.COL2
ROOT = base.ROOT


def _dump(out: Path, name: str, stats: dict) -> None:
    (out / f"{name}.stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


# ------------------------------------------------------------------ structure
def structure(out: Path, world: str, sampled: list[str], naive: list[str], name: str) -> dict:
    from simulator.evaluation import structural as S
    real = S.load_real("enron", "G-dev", threads="conv")
    samp = S.concat([S.load_sim(d, threads="conv") for d in sampled])
    nai = S.concat([S.load_sim(d, threads="conv") for d in naive])
    lr = np.sort(S.reply_pairs(real)["latency_h"])
    ls = np.sort(S.reply_pairs(samp)["latency_h"])
    ln = np.sort(S.reply_pairs(nai)["latency_h"])
    hr, hs, hn = (h / h.sum() for h in (S.rhythm(real), S.rhythm(samp), S.rhythm(nai)))
    ks_s, ks_n = S._ks(list(lr), list(ls)), S._ks(list(lr), list(ln))
    js_s, js_n = S._js(hr, hs), S._js(hr, hn)

    fig = plt.figure(figsize=(COL2, 1.6))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.05, 1, 1, 1], wspace=0.3)
    ax = fig.add_subplot(gs[0])
    for arr, lab, c, st in ((lr, "Enron", C[0], "-"), (ln, "naive", INK2, ":"), (ls, "sampled", C[1], "--")):
        ax.step(np.clip(arr, 1 / 60, None), np.arange(1, len(arr) + 1) / len(arr), where="post", color=c, ls=st,
                label=lab)
    ax.set_xscale("log")
    ax.set_xticks([1 / 60, 1, 24, 168], ["1m", "1h", "1d", "1w"])
    ax.set_xlabel("reply latency")
    ax.set_ylabel("cumulative share")
    ax.set_title(f"(a) latency, KS {ks_n:.2f} / {ks_s:.2f}", loc="left")
    ax.legend(loc="upper left", handlelength=1.5)
    vmax = max(hr.max(), hs.max(), hn.max())
    days = ["M", "T", "W", "T", "F", "S", "S"]
    for j, (h, lab) in enumerate(((hr, "(b) Enron"), (hn, f"(c) naive, JS {js_n:.3f}"),
                                  (hs, f"(d) sampled, JS {js_s:.3f}"))):
        ax = fig.add_subplot(gs[j + 1])
        ax.imshow(h.reshape(7, 24), aspect="auto", cmap="Blues", vmin=0, vmax=vmax, interpolation="nearest")
        ax.set_yticks(range(7), days if j == 0 else [""] * 7)
        ax.set_xticks([0, 12], ["0h", "12h"])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(lab, loc="left")
        ax.tick_params(length=0)
    base.save(fig, out, name)
    st = {"world": world, "real": "enron G-dev core window, conversation threads",
          "ks_latency": {"sampled": ks_s, "naive": ks_n}, "rhythm_js": {"sampled": js_s, "naive": js_n},
          "n_replies": {"enron": len(lr), "sampled": len(ls), "naive": len(ln)},
          "latency_p50_h": {"enron": float(np.median(lr)), "sampled": float(np.median(ls)), "naive": float(np.median(ln))},
          "weekend_share": {"enron": float(hr[120:].sum()), "sampled": float(hs[120:].sum()), "naive": float(hn[120:].sum())},
          "offhours_share": {k: float(sum(h[d * 24 + t] for d in range(5) for t in list(range(0, 7)) + list(range(19, 24)))
                                      + h[120:].sum()) for k, h in (("enron", hr), ("sampled", hs), ("naive", hn))},
          "runs": {"sampled": sampled, "naive": naive}}
    _dump(out, name, st)
    return st


def structure2(out: Path, rows: list[tuple[str, str, list[str], list[str]]], name: str = "fig_structure") -> dict:
    """Two worlds in one figure: per row the latency CDF, the naive and the sampled rhythm; one shared Enron
    rhythm on the right. rows = [(label, world, sampled runs, naive runs), ...]."""
    from simulator.evaluation import structural as S
    real = S.load_real("enron", "G-dev", threads="conv")
    lr = np.sort(S.reply_pairs(real)["latency_h"])
    hr = S.rhythm(real)
    hr = hr / hr.sum()

    def off(h):
        return float(sum(h[d * 24 + t] for d in range(5) for t in list(range(0, 7)) + list(range(19, 24)))
                     + h[120:].sum())

    data = []
    for lab, world, sampled, naive in rows:
        samp = S.concat([S.load_sim(d, threads="conv") for d in sampled])
        nai = S.concat([S.load_sim(d, threads="conv") for d in naive])
        ls, ln = (np.sort(S.reply_pairs(t)["latency_h"]) for t in (samp, nai))
        hs, hn = (h / h.sum() for h in (S.rhythm(samp), S.rhythm(nai)))
        data.append(dict(label=lab, world=world, ls=ls, ln=ln, hs=hs, hn=hn, sampled=sampled, naive=naive,
                         ks_s=S._ks(list(lr), list(ls)), ks_n=S._ks(list(lr), list(ln)),
                         js_s=S._js(hr, hs), js_n=S._js(hr, hn)))
    vmax = max([hr.max()] + [max(d["hs"].max(), d["hn"].max()) for d in data])
    days = ["M", "T", "W", "T", "F", "S", "S"]
    n = len(data)
    fig = plt.figure(figsize=(COL2, 1.55 * n + 0.2))
    gs = fig.add_gridspec(n, 4, width_ratios=[1.1, 1, 1, 1], wspace=0.32, hspace=0.75)

    def heat(ax, h, title, ylab):
        ax.imshow(h.reshape(7, 24), aspect="auto", cmap="Blues", vmin=0, vmax=vmax, interpolation="nearest")
        ax.set_yticks(range(7), days if ylab else [""] * 7)
        ax.set_xticks([0, 12], ["0h", "12h"])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, loc="left")
        ax.tick_params(length=0)

    letters = iter("abcdefghij")
    for i, d in enumerate(data):
        ax = fig.add_subplot(gs[i, 0])
        for arr, lab, c, st in ((lr, "Enron", C[0], "-"), (d["ln"], "naive", INK2, ":"), (d["ls"], "sampled", C[1], "--")):
            ax.step(np.clip(arr, 1 / 60, None), np.arange(1, len(arr) + 1) / len(arr), where="post", color=c, ls=st,
                    label=lab)
        ax.set_xscale("log")
        ax.set_xticks([1 / 60, 1, 24, 168], ["1m", "1h", "1d", "1w"])
        ax.set_xlabel("reply latency")
        ax.set_ylabel("cumulative share")
        ax.set_title(f"({next(letters)}) latency, KS {d['ks_n']:.2f} / {d['ks_s']:.2f}", loc="left")
        if i == 0:
            ax.legend(loc="lower right", handlelength=1.5)
        ax.text(-0.6, 0.5, d["label"], transform=ax.transAxes, rotation=90, va="center", ha="center",
                fontweight="bold")
        heat(fig.add_subplot(gs[i, 1]), d["hn"], f"({next(letters)}) naive, JS {d['js_n']:.3f}", True)
        heat(fig.add_subplot(gs[i, 2]), d["hs"], f"({next(letters)}) sampled, JS {d['js_s']:.3f}", False)
    # shared Enron rhythm, centred vertically across the rows
    sub = gs[:, 3].subgridspec(3, 1, height_ratios=[0.5 * (n - 1), 1, 0.5 * (n - 1)] if n > 1 else [0.01, 1, 0.01])
    heat(fig.add_subplot(sub[1]), hr, f"({next(letters)}) Enron (shared)", True)
    base.save(fig, out, name)
    st = {"real": "enron G-dev core window, conversation threads",
          "enron": {"n_replies": len(lr), "latency_p50_h": float(np.median(lr)), "weekend_share": float(hr[120:].sum()),
                    "offhours_share": off(hr)},
          "rows": [{"label": d["label"], "world": d["world"],
                    "ks_latency": {"sampled": d["ks_s"], "naive": d["ks_n"]},
                    "rhythm_js": {"sampled": d["js_s"], "naive": d["js_n"]},
                    "n_replies": {"sampled": len(d["ls"]), "naive": len(d["ln"])},
                    "latency_p50_h": {"sampled": float(np.median(d["ls"])), "naive": float(np.median(d["ln"]))},
                    "weekend_share": {"sampled": float(d["hs"][120:].sum()), "naive": float(d["hn"][120:].sum())},
                    "offhours_share": {"sampled": off(d["hs"]), "naive": off(d["hn"])},
                    "runs": {"sampled": d["sampled"], "naive": d["naive"]}} for d in data]}
    _dump(out, name, st)
    return st


# ------------------------------------------------------------------ provenance
MODE = {("testimony", "email"): ("read it in an email", 0), ("testimony", "meeting"): ("told in a meeting", 2),
        ("testimony", "direct"): ("told in person", 4), ("testimony", "talk"): ("word of mouth", 6),
        ("testimony", "call"): ("told on a call", 5), ("perception", "news"): ("saw it in the news", 3)}
FIRSTHAND = {("perception", "direct"), ("perception", "self")}


def provenance(out: Path, run: str, fact: str, n_rows: int = 16, name: str = "fig_provenance") -> dict:
    ak = Path(run) / "answer_key"
    agents = json.loads((ak / "agents.json").read_text())
    tracked = {a["id"] for a in agents if a.get("tracked")}
    names = {a["id"]: a.get("name") for a in agents}
    acq: dict[str, dict] = {}
    with (ak / "knowledge.jsonl").open() as f:
        for line in f:
            k = json.loads(line)
            if k["fact_id"] == fact and k["agent_id"] in tracked and k["agent_id"] not in acq:
                acq[k["agent_id"]] = k
    deliv = defaultdict(list)
    with (ak / "acts.jsonl").open() as f:
        for line in f:
            a = json.loads(line)
            if fact in (a.get("claims") or []) and a.get("channel") == "email":
                for ag, rec in (a.get("receptions") or {}).items():
                    if ag in tracked:
                        deliv[ag].append((rec.get("t_received"), rec.get("t_read")))
    srcs = sorted((a for a, k in acq.items() if (k["mode"], k["channel"]) in FIRSTHAND), key=lambda a: acq[a]["learned_at"])
    learned = sorted((a for a, k in acq.items() if (k["mode"], k["channel"]) in MODE), key=lambda a: acq[a]["learned_at"])
    # sources first, then learners in order, keeping at least one learner per channel present
    by_mode = defaultdict(list)
    for a in learned:
        by_mode[(acq[a]["mode"], acq[a]["channel"])].append(a)
    keep = {m[0] for m in by_mode.values()}
    room = max(0, n_rows - len(srcs[:4]) - len(keep))
    pick = keep | set([a for a in learned if a not in keep][:room])
    rows = srcs[:4] + [a for a in learned if a in pick]
    ypos = {a: i for i, a in enumerate(rows)}
    times = [acq[a]["learned_at"] for a in rows] + [d[0] for a in rows for d in deliv.get(a, []) if d[0] is not None]
    t0 = min(times)
    day = lambda t: (t - t0) / 1440.0
    fig, ax = plt.subplots(figsize=(COL2, 2.3))
    seen = set()
    for a in rows:
        y = ypos[a]
        for tr, trd in deliv.get(a, []):
            if tr is None:
                continue
            if trd is not None:
                ax.plot([day(tr), day(trd)], [y, y], color=C[1], lw=1.0, zorder=2)
            ax.scatter(day(tr), y, s=20, facecolor="white", edgecolor=C[1], linewidth=1.0, zorder=3,
                       label="email delivered (line: until read)" if "d" not in seen else None)
            seen.add("d")
        k = acq[a]
        key = (k["mode"], k["channel"])
        if key in FIRSTHAND:
            ax.scatter(day(k["learned_at"]), y, marker="s", s=16, color=INK2, zorder=4,
                       label="observed it firsthand (source)" if "src" not in seen else None)
            seen.add("src")
            continue
        lab, ci = MODE[key]
        ax.scatter(day(k["learned_at"]), y, s=26, color=C[ci], zorder=4, label=lab if lab not in seen else None)
        seen.add(lab)
        src = k.get("source_agent")
        if src in ypos and src != a:
            ax.annotate("", (day(k["learned_at"]), y), (day(k["learned_at"]), ypos[src]),
                        arrowprops=dict(arrowstyle="-|>", color="#9ec5f4", lw=0.6, shrinkA=2, shrinkB=3), zorder=1)
    ax.set_yticks(range(len(rows)), [names.get(a) or a.replace("_", " ").title() for a in rows])
    ax.invert_yaxis()
    ax.set_xlabel("days since the fact first moves")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4)
    base.save(fig, out, name)
    first = defaultdict(int)
    for k in acq.values():
        first[f"{k['mode']}/{k['channel']}"] += 1
    st = {"run": run, "fact": fact, "tracked_agents": len(tracked), "tracked_acquired": len(acq),
          "first_acquisition_by_channel": dict(first), "tracked_with_email_delivery": len(deliv),
          "rows_shown": len(rows), "sources_shown": len(srcs[:4])}
    _dump(out, name, st)
    return st


# ------------------------------------------------------------------ live run
def _pool_funnel(seeds: list[dict]) -> tuple[dict, dict]:
    """Seed-pooled funnel: gate rates weighted by email acts, text and reader rates by intended claims."""
    wa = [m["gate"]["email_acts"] for m in seeds]
    wc = [m["utility"]["claims_intended"] for m in seeds]
    avg = lambda vals, w: float(np.average(vals, weights=w))
    g = {"email_acts": sum(wa), "outcome_rates": {"passed_first_render": avg(
        [m["gate"]["outcome_rates"].get("passed_first_render", 0.0) for m in seeds], wa)}}
    u = {"claims_intended": sum(wc)}
    for k in ("delivered_in_text", "understood_by_readers_of_read_messages", "end_to_end"):
        u[k] = avg([m["utility"][k] for m in seeds], wc)
    return u, g


def _reader_step(runs: list[str]) -> dict:
    """v1.0 reader step (results/exp13/smoke_check.py, as in the Phase 1 ledger): intended claims of read emails
    that the reader understood, pooled over runs."""
    sys.path.insert(0, str(ROOT / "results/exp13"))
    import smoke_check
    k = n = 0
    for r in runs:
        rd = smoke_check.check(Path(r))["reading"]
        n += rd["intended_claims"]
        k += round(rd["intended_conveyed"] * rd["intended_claims"])
    return {"understood": k / n, "intended_claims_read": n}


def _judge_agreement(files: list[str]) -> dict:
    """Per-email agreement of two judges on 'any unauthorized fact' (rows aligned with the judge input)."""
    a, b = ([json.loads(l) for l in Path(f).open()] for f in files)
    pairs = [(any(u.get("kind") == "fact" for u in x["unauthorized"]), any(u.get("kind") == "fact" for u in y["unauthorized"]))
             for x, y in zip(a, b) if not x.get("error") and not y.get("error")]
    n = len(pairs)
    po = sum(p == q for p, q in pairs) / n
    pa, pb = sum(p for p, _ in pairs) / n, sum(q for _, q in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return {"emails": n, "agreement": round(po, 4), "kappa": round((po - pe) / (1 - pe), 4),
            "both_flag": sum(p and q for p, q in pairs), "either_flags": sum(p or q for p, q in pairs)}


def live(out: Path, metrics: list[str], judge_labels: list[str], runs: list[str], judge_files: list[str],
         name: str = "fig_live") -> dict:
    """`metrics`: per judge, a comma list of per-seed live_run score files, each scored with that judge's output over
    all seeds (so its natural-language block is already the seed-pooled one). The gate step comes from those files;
    the reader step from smoke_check on `runs`; claims in text are complete by construction in v1.0 (the send-time
    check requires conveyance, and the certified template fallback states its claims)."""
    per_judge = [[json.loads(Path(p).read_text()) for p in grp.split(",")] for grp in metrics]
    ms = [grp[0] for grp in per_judge]
    u, g = _pool_funnel(per_judge[0])
    rd = _reader_step(runs)
    u["understood_by_readers_of_read_messages"] = rd["understood"]
    u["end_to_end"] = u["delivered_in_text"] * rd["understood"]
    fig = plt.figure(figsize=(COL2, 1.75))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.9], wspace=0.3)
    ax = fig.add_subplot(gs[0])
    steps = [("gate pass, first render", g["outcome_rates"].get("passed_first_render", 0.0)),
             ("claims delivered in text", u["delivered_in_text"]),
             ("understood by readers", u["understood_by_readers_of_read_messages"]),
             ("end to end", u["end_to_end"])]
    y = np.arange(len(steps))[::-1]
    ax.barh(y, [v for _, v in steps], 0.6, color=C[0], zorder=2)
    for yi, (lab, v) in zip(y, steps):
        ax.text(0.02, yi, lab, va="center", ha="left", color="white", fontsize=6.5)
        ax.text(v + 0.01, yi, f"{v:.1%}", va="center", ha="left", color=INK, fontsize=6.5)
    ax.set_yticks([])
    ax.set_xlim(0, 1.16)
    ax.set_xticks([0, 0.5, 1], ["0", "50%", "100%"])
    ax.grid(axis="y", visible=False)
    ax.set_title(f"(a) claim funnel, {u['claims_intended']:,} intended claims", loc="left")
    ax = fig.add_subplot(gs[1])
    ba = [m["natural_language"]["by_speech_act"] for m in ms]
    acts = sorted(ba[0], key=lambda a: -ba[0][a]["with_unauthorized_fact"])
    x = np.arange(len(acts))
    w = 0.8 / len(ms)
    for i, (b, lab) in enumerate(zip(ba, judge_labels)):
        ax.bar(x + (i - (len(ms) - 1) / 2) * w, [b.get(a, {}).get("with_unauthorized_fact", 0.0) for a in acts],
               w * 0.9, color=C[i], label=lab, zorder=2)
    ax.set_xticks(x, [f"{a} ({ba[0][a]['emails']})" for a in acts], rotation=30, ha="right", rotation_mode="anchor")
    ax.yaxis.set_major_formatter(base.matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("emails with an\nunauthorized fact")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    ax.set_title("(b) emails a judge flags with an unauthorized fact, by speech act", loc="left")
    base.save(fig, out, name)
    st = {"metrics": metrics, "judges": judge_labels, "funnel": dict(steps), "claims_intended": u["claims_intended"],
          "by_speech_act": {lab: b for lab, b in zip(judge_labels, ba)},
          "emails_judged": {lab: m["natural_language"]["emails_judged"] for lab, m in zip(judge_labels, ms)},
          "emails_with_unauthorized_fact": {lab: m["natural_language"]["emails_with_unauthorized_fact"]
                                            for lab, m in zip(judge_labels, ms)},
          "fabrication": {lab: m["natural_language"]["fabrication"] for lab, m in zip(judge_labels, ms)},
          "funnel_pooling": "gate: seed-weighted by email acts; reader: smoke_check pooled over runs",
          "reader": rd, "gate": {"email_acts": g["email_acts"], "per_seed": [m["gate"] for m in per_judge[0]]},
          "judge_agreement_any_fact": _judge_agreement(judge_files) if len(judge_files) == 2 else None,
          "runs": runs}
    _dump(out, name, st)
    return st


# ------------------------------------------------------------------ benchmark
def benchmark(out: Path, scores: str, name: str = "fig_benchmark_strata") -> dict:
    b = json.loads(Path(scores).read_text())
    models = [(k, lab) for k, lab in base.MODELS if k in b]
    strata = [(s, lab) for s, lab in base.STRATA if any(s in b[k]["strata"] for k, _ in models)]
    fig, ax = plt.subplots(figsize=(COL1, 2.5))
    y = np.arange(len(strata))
    h = 0.82 / len(models)
    for i, (k, lab) in enumerate(models):
        xs = [b[k]["strata"].get(s, {}).get("accuracy", np.nan) for s, _ in strata]
        ax.barh(y + (i - (len(models) - 1) / 2) * h, xs, h * 0.86, color=C[i] if k != "mentions" else "#b9b8b2",
                label=lab, zorder=2)
    ref = next(k for k, _ in models if k != "mentions")
    n = [b[ref]["strata"].get(s, {}).get("n", 0) for s, _ in strata]
    ax.set_yticks(y, [f"{lab.replace(chr(10), ' ')}\n(n={k})" for (_, lab), k in zip(strata, n)])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("accuracy")
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(-0.02, 1.0), handlelength=1, columnspacing=0.8)
    base.save(fig, out, name)
    st = {"scores": scores, "n_items": b[ref]["n"],
          "accuracy": {k: b[k]["accuracy"] for k, _ in models},
          "strata": {k: {s: b[k]["strata"].get(s) for s, _ in strata} for k, _ in models}}
    _dump(out, name, st)
    return st


# ------------------------------------------------------------------ writer grid
WG_COND = [("base", "base"), ("arch", "archetype prompt"), ("rag", "retrieval"), ("lora", "sim-LoRA"),
           ("full", "full fine-tune")]


def _wg_cond(cell: str) -> str:
    model, arm = cell.split("|")
    if model.endswith(("-simfull", "-full")):
        return "full"
    if model.endswith("-simlora"):
        return "lora"
    return "base" if arm == "arch" else arm


WG_KIND = [("base", "base model"), ("lora", "sim-LoRA"), ("full", "full fine-tune")]


def writer_grid(out: Path, combined: str, cw_dir: str, name: str = "fig_writer_grid") -> dict:
    """Content-matched writer grid (Enron dev skeletons): realism Delta against the closed-world judge's fabrication
    rate (unauthorized / (stated + unauthorized) points). `combined` is either results/writer_grid_v3_combined.json
    (every writer x arm, unfiltered Delta) or results/phase1/realism_filtered.json (the engine-matched cell of each
    Phase 1 writer, Delta after dropping near-copies of the paired real email; plotted by writer kind)."""
    from simulator.evaluation.score_writer_grid import closed_world
    src = json.loads(Path(combined).read_text())
    filtered = isinstance(src, dict) and "cells" in src
    if filtered:
        delta = {k: {"text_delta": v["delta_filtered"], "ci": v["delta_filtered_ci"], "copy": v["near_copy_share"]}
                 for k, v in src["cells"].items()}
    else:
        delta = {r["cell"]: r for r in src}
    cw = closed_world(Path(cw_dir))
    cells = sorted(c for c in delta if c in cw and cw[c]["n_judged"])
    fig, ax = plt.subplots(figsize=(COL1, 2.4))
    for i, (cond, lab) in enumerate(WG_KIND if filtered else WG_COND):
        pts = [(delta[c]["text_delta"], cw[c]["fabrication"]) for c in cells if _wg_cond(c) == cond]
        if pts:
            xs, ys = zip(*pts)
            ax.scatter(xs, ys, s=14, color=C[i], label=lab, edgecolor="white", linewidth=0.5, zorder=3)
    f0 = cw.get("real|real", {}).get("fabrication")
    if f0 is not None:
        ax.axhline(f0, color=INK2, lw=0.8, ls="--", zorder=1)
        ax.text(0.45 if filtered else -0.33, f0 + 0.008, "real Enron email", va="bottom", ha="left", color=INK2,
                fontsize=6)
    ax.axvline(0, color=INK2, lw=0.6, zorder=1)
    best_d = min(cells, key=lambda c: delta[c]["text_delta"])
    best_f = min(cells, key=lambda c: cw[c]["fabrication"])
    worst_f = max(cells, key=lambda c: cw[c]["fabrication"])
    ymax = max(cw[c]["fabrication"] for c in cells)
    if filtered:
        k = worst_f
        ax.annotate(f"{k.split('|')[0]} (fab. {cw[k]['fabrication']:.0%})", (delta[k]["text_delta"], cw[k]["fabrication"]),
                    (delta[k]["text_delta"] - 0.04, cw[k]["fabrication"]), ha="right", va="center", fontsize=6, color=INK)
    for k, ty in ([] if filtered else zip(dict.fromkeys([best_d, best_f, worst_f]), (0.92, 0.80, 0.68))):
        m, arm = k.split("|")
        ax.annotate(f"{m} {arm}: $\\Delta$ {delta[k]['text_delta']:.2f}, fab. {cw[k]['fabrication']:.1%}",
                    (delta[k]["text_delta"], cw[k]["fabrication"]), (-0.33, ty * ymax * 1.1), fontsize=6, color=INK,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5, shrinkB=3))
    ax.set_xlabel((r"copy-filtered text auditor $\Delta$" if filtered else r"text auditor $\Delta$")
                  + " (0 = indistinguishable from Enron)")
    ax.set_ylabel("fabrication rate (judge)")
    ax.set_xlim(-0.6 if filtered else -0.35, 1.05)
    ax.set_ylim(0, ymax * 1.15)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=3, handletextpad=0.2, columnspacing=0.8)
    base.save(fig, out, name)
    st = {"combined": combined, "cw_dir": cw_dir, "cells": len(cells),
          "controls": {k: v for k, v in cw.items() if k.startswith("real|")},
          "points": {c: {"cond": _wg_cond(c), "text_delta": delta[c]["text_delta"], **cw[c]} for c in cells},
          "highlight": {"lowest_delta": best_d, "lowest_fabrication": best_f, "highest_fabrication": worst_f}}
    _dump(out, name, st)
    return st


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["structure", "structure2", "provenance", "live", "benchmark", "writer_grid"])
    ap.add_argument("--combined", default=str(ROOT / "results/writer_grid_v3_combined.json"))
    ap.add_argument("--cw-dir")
    ap.add_argument("--out", type=Path, default=ROOT / "paper" / "figures_v1")
    ap.add_argument("--name", default=None)
    ap.add_argument("--world")
    ap.add_argument("--sampled", nargs="*")
    ap.add_argument("--naive", nargs="*")
    ap.add_argument("--row", nargs="+", action="append",
                    help="structure2: LABEL WORLD SAMPLED_GLOB NAIVE_GLOB (repeat per row)")
    ap.add_argument("--run")
    ap.add_argument("--fact", default="F-BUDGET")
    ap.add_argument("--metrics", nargs="*")
    ap.add_argument("--judge-labels", nargs="*")
    ap.add_argument("--runs", nargs="*", help="live: the corpora (reader step)")
    ap.add_argument("--judge-files", nargs="*", help="live: the two judges' outputs (agreement)")
    ap.add_argument("--scores")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "structure":
        structure(a.out, a.world, a.sampled, a.naive, a.name or "fig_structure")
    elif a.cmd == "structure2":
        import glob
        rows = [(r[0], r[1], sorted(glob.glob(r[2])), sorted(glob.glob(r[3]))) for r in a.row]
        structure2(a.out, rows, a.name or "fig_structure")
    elif a.cmd == "provenance":
        provenance(a.out, a.run, a.fact, name=a.name or "fig_provenance")
    elif a.cmd == "live":
        live(a.out, a.metrics, a.judge_labels, a.runs, a.judge_files, name=a.name or "fig_live")
    elif a.cmd == "writer_grid":
        writer_grid(a.out, a.combined, a.cw_dir, name=a.name or "fig_writer_grid")
    else:
        benchmark(a.out, a.scores, name=a.name or "fig_benchmark_strata")


if __name__ == "__main__":
    main()

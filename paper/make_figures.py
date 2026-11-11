"""Paper figures from committed results (results/*.json) and generated runs.

  python paper/make_figures.py --sim-dirs RUN [RUN ...] --prov-run RUN [--out paper/figures]

Figures (PDF, sized for an IJCAI two-column page):
  fig_benchmark_strata  per-stratum accuracy of the benchmark models (results/benchmark_scores.json)
  fig_structure         reply latency CDF and weekly rhythm, meridian_2001 vs Enron D_G-dev core
  fig_writer_grid       text Delta vs fabrication over the writer grid v2 (results/writer_grid_v2_scores.json)
  fig_live              live LLM run: claim funnel and unauthorized-fact rate by speech act (results/live_llm_b3.json)
  fig_provenance        one world fact's spread: deliveries, reads and acquisitions from the answer key
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
R = ROOT / "results"

# validated categorical order (blue, orange, aqua, yellow, magenta, green, violet, red); fixed, never cycled
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COL1, COL2 = 3.3, 6.9  # inches: one column, full width

plt.rcParams.update({
    "font.family": "serif", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "legend.fontsize": 6.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "lines.linewidth": 1.4,
})


def load(name: str) -> dict:
    return json.loads((R / name).read_text())


def save(fig, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=200)
    plt.close(fig)
    print("wrote", out / f"{name}.pdf")


# ------------------------------------------------------------------ 1 benchmark strata
STRATA = [("known_visible", "known,\nvisible"), ("false_acquired", "false\ntestimony"),
          ("background_only", "background\nonly"), ("true_unacquired", "delivered,\nnot acquired"),
          ("unread_change", "unread\nchange")]
MODELS = [("qwen2.5-72b", "Qwen2.5-72B"), ("gpt-oss-20b", "gpt-oss-20b"), ("qwen3-32b", "Qwen3-32B"),
          ("mistral-small-24b", "Mistral-Small-24B"), ("mentions", "mentions baseline")]


def fig_benchmark(out: Path) -> None:
    b = load("benchmark_scores.json")
    fig, ax = plt.subplots(figsize=(COL1, 2.5))
    y = np.arange(len(STRATA))
    h = 0.82 / len(MODELS)
    for i, (k, lab) in enumerate(MODELS):
        xs = [b[k]["strata"][s]["accuracy"] for s, _ in STRATA]
        ax.barh(y + (i - (len(MODELS) - 1) / 2) * h, xs, h * 0.86, color=C[i] if k != "mentions" else "#b9b8b2",
                label=lab, zorder=2)
    n = [b["qwen3-32b"]["strata"][s]["n"] for s, _ in STRATA]
    ax.set_yticks(y, [f"{lab.replace(chr(10), ' ')}\n(n={k})" for (_, lab), k in zip(STRATA, n)])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("accuracy")
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(-0.02, 1.0), handlelength=1, columnspacing=0.8)
    save(fig, out, "fig_benchmark_strata")


# ------------------------------------------------------------------ 2 structure vs Enron
def fig_structure(out: Path, sim_dirs: list[str], rule_dirs: list[str] | None = None) -> dict:
    """(a) reply latency; (b) Enron weekly rhythm; with `rule_dirs`: (c) a rule-based schedule (fixed working
    window, the naive simulator) and (d) the sampled schedule (`sim_dirs`), both against Enron D_G-dev."""
    from simulator.evaluation import structural as S
    real = S.load_real("enron", "G-dev")
    sim = S.concat([S.load_sim(d) for d in sim_dirs])
    lr, ls = np.sort(S.reply_pairs(real)["latency_h"]), np.sort(S.reply_pairs(sim)["latency_h"])
    hr, hs = S.rhythm(real), S.rhythm(sim)
    hr, hs = hr / hr.sum(), hs / hs.sum()
    if rule_dirs:
        return _fig_structure4(out, S, real, sim_dirs, rule_dirs, lr, ls, hr, hs)

    fig = plt.figure(figsize=(COL2, 1.65))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.25, 1.25], wspace=0.28)
    ax = fig.add_subplot(gs[0])
    for arr, lab, c in ((lr, "Enron", C[0]), (ls, "simulated", C[1])):
        ax.step(np.clip(arr, 1 / 60, None), np.arange(1, len(arr) + 1) / len(arr), where="post", color=c, label=lab)
    ax.set_xscale("log")
    ax.set_xticks([1 / 60, 1, 24, 168], ["1 min", "1 h", "1 d", "1 wk"])
    ax.set_xlabel("reply latency")
    ax.set_ylabel("cumulative share")
    ax.set_title(f"(a) reply latency, KS {S._ks(list(lr), list(ls)):.2f}", loc="left")
    ax.legend(loc="upper left")
    vmax = max(hr.max(), hs.max())
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    js = S._js(hr, hs)
    for j, (h, lab) in enumerate(((hr, "(b) weekly rhythm, Enron custodians"),
                                  (hs, f"(c) simulated tracked agents, JS {js:.3f}"))):
        ax = fig.add_subplot(gs[j + 1])
        im = ax.imshow(h.reshape(7, 24), aspect="auto", cmap="Blues", vmin=0, vmax=vmax, interpolation="nearest")
        ax.set_yticks(range(7), days)
        ax.set_xticks([0, 6, 12, 18], ["0h", "6h", "12h", "18h"])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(lab, loc="left")
        ax.tick_params(length=0)
    save(fig, out, "fig_structure")
    return {"ks_latency": S._ks(list(lr), list(ls)), "rhythm_js": js, "n_real_replies": len(lr), "n_sim_replies": len(ls),
            "latency_p50_h": {"real": float(np.median(lr)), "sim": float(np.median(ls))}}


# ------------------------------------------------------------------ 3 writer grid
COND = [("base", "base"), ("arch", "archetype prompt"), ("rag", "retrieval"), ("lora", "LoRA"),
        ("combined", "LoRA + prompt")]


def fig_writer_grid(out: Path) -> None:
    d = load("writer_grid_v2_scores.json")
    v2, ctl = d["v2"], d["controls"]
    fig, ax = plt.subplots(figsize=(COL1, 2.4))
    for i, (cond, lab) in enumerate(COND):
        pts = [(v["text_delta"], v["fabrication"]) for k, v in v2.items()
               if k.split("|")[1] == cond and v.get("fabrication") is not None]
        if pts:
            xs, ys = zip(*pts)
            ax.scatter(xs, ys, s=14, color=C[i], label=lab, edgecolor="white", linewidth=0.5, zorder=3)
    f0 = ctl["real|real"]["fabrication"]
    ax.axhline(f0, color=INK2, lw=0.8, ls="--", zorder=1)
    ax.text(-0.33, f0 + 0.008, "real Enron email", va="bottom", ha="left", color=INK2, fontsize=6)
    ax.axvline(0, color=INK2, lw=0.6, zorder=1)
    for k, txt, ty in (("qwen2.5-14b|lora", "Qwen2.5-14B LoRA", 0.62), ("mistral-small-24b|lora", "Mistral-Small LoRA", 0.50),
                       ("qwen3-32b|base", "Qwen3-32B base", 0.38)):
        v = v2[k]
        ax.annotate(f"{txt}: $\\Delta$ {v['text_delta']:.2f}, fab. {v['fabrication']:.1%}",
                    (v["text_delta"], v["fabrication"]), (-0.33, ty), fontsize=6, color=INK,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5, shrinkB=3))
    ax.set_xlabel(r"text auditor $\Delta$ (0 = indistinguishable from Enron)")
    ax.set_ylabel("fabrication rate (judge)")
    ax.set_xlim(-0.35, 1.05)
    ax.set_ylim(0, None)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=3, handletextpad=0.2, columnspacing=0.8)
    save(fig, out, "fig_writer_grid")


# ------------------------------------------------------------------ 4 live run
def fig_live(out: Path) -> None:
    d = load("live_llm_b3.json")
    u, g = d["utility"], d["gate"]
    fig = plt.figure(figsize=(COL2, 1.75))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.9], wspace=0.3)
    ax = fig.add_subplot(gs[0])
    steps = [("gate pass, first render", g["outcome_rates"]["passed_first_render"]),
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
    nl = d["natural_language"]
    judges = [(k, "gpt-oss-120b judge" if "gpt-oss" in k else "Qwen3-32B judge") for k in nl]
    acts = sorted(nl[judges[0][0]]["by_speech_act"], key=lambda a: -nl[judges[0][0]]["by_speech_act"][a]["with_unauthorized_fact"])
    x = np.arange(len(acts))
    w = 0.38
    for i, (k, lab) in enumerate(judges):
        ys = [nl[k]["by_speech_act"][a]["with_unauthorized_fact"] for a in acts]
        ax.bar(x + (i - 0.5) * w, ys, w * 0.9, color=C[i], label=lab, zorder=2)
    n = [nl[judges[0][0]]["by_speech_act"][a]["emails"] for a in acts]
    ax.set_xticks(x, [f"{a} ({k})" for a, k in zip(acts, n)], rotation=30, ha="right", rotation_mode="anchor")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("emails with an\nunauthorized fact")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    ax.set_title("(b) emails with an invented fact, by speech act (emails)", loc="left")
    save(fig, out, "fig_live")


# ------------------------------------------------------------------ 5 provenance
MODE = {("testimony", "email"): ("read it in an email", 0), ("testimony", "meeting"): ("told in a meeting", 2),
        ("testimony", "call"): ("told on a call", 2), ("perception", "news"): ("saw it in the news", 3)}


def fig_provenance(out: Path, run: str, fact: str, n_rows: int = 16) -> dict:
    ak = Path(run) / "answer_key"
    acts = [json.loads(l) for l in (ak / "acts.jsonl").open()]
    know = [json.loads(l) for l in (ak / "knowledge.jsonl").open()]
    acq = {}
    for k in know:
        if k["fact_id"] == fact and k["agent_id"] not in acq:
            acq[k["agent_id"]] = k
    deliv = defaultdict(list)  # agent -> [(t_received, t_read or None)]
    for a in acts:
        if fact in (a.get("claims") or []) and a.get("channel") == "email":
            for ag, rec in (a.get("receptions") or {}).items():
                deliv[ag].append((rec.get("t_received"), rec.get("t_read")))
    learned = sorted((a for a, k in acq.items() if (k["mode"], k["channel"]) in MODE), key=lambda a: acq[a]["learned_at"])
    sources = []
    for a in learned:
        s_ = acq[a].get("source_agent")
        if s_ and s_ not in learned and s_ not in sources:
            sources.append(s_)
    rows = (sources + learned)[:n_rows]
    ypos = {a: i for i, a in enumerate(rows)}
    times = [acq[a]["learned_at"] for a in learned] + [d[0] for a in rows for d in deliv.get(a, []) if d[0] is not None]
    t0 = min(times) if times else 0.0
    day = lambda t: (t - t0) / 1440.0
    fig, ax = plt.subplots(figsize=(COL2, 2.3))
    seen = set()
    for a in rows:
        y = ypos[a]
        for tr, trd in deliv.get(a, []):
            if trd is not None:
                ax.plot([day(tr), day(trd)], [y, y], color=C[1], lw=1.0, zorder=2)
            ax.scatter(day(tr), y, s=20, facecolor="white", edgecolor=C[1], linewidth=1.0, zorder=3,
                       label="delivered (line: until read)" if "d" not in seen else None)
            seen.add("d")
        k = acq.get(a)
        if k is None:
            continue
        key = (k["mode"], k["channel"])
        if key in MODE:
            lab, ci = MODE[key]
            ax.scatter(day(k["learned_at"]), y, s=26, color=C[ci], zorder=4, label=lab if lab not in seen else None)
            seen.add(lab)
            src = k.get("source_agent")
            if src in ypos and src != a:
                ax.annotate("", (day(k["learned_at"]), y), (day(k["learned_at"]), ypos[src]),
                            arrowprops=dict(arrowstyle="-|>", color="#9ec5f4", lw=0.6, shrinkA=2, shrinkB=3), zorder=1)
        else:
            ax.scatter([], [], s=1)
    ax.scatter([], [], marker="s", s=14, color=INK2, label="knew it at start (source)")
    for a in sources:
        if a in ypos:
            ax.scatter(ax.get_xlim()[0] if False else 0, ypos[a], marker="s", s=14, color=INK2, zorder=3)
    agents = json.loads((ak / "agents.json").read_text())
    names = {d.get("agent_id", d.get("id")): d.get("name") for d in agents} if isinstance(agents, list) else {}
    nm = lambda a: names.get(a) or a.replace("_", " ").title()
    ax.set_yticks(range(len(rows)), [nm(a) for a in rows])
    ax.invert_yaxis()
    ax.set_xlabel(f"days since {fact} first moves")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4)
    save(fig, out, "fig_provenance")
    return {"fact": fact, "acquired_in_run": len(acq), "learned_by_communication": len(learned), "sources_shown": len(sources),
            "delivered_agents": len(deliv)}


def _fig_structure4(out: Path, S, real, sim_dirs, rule_dirs, lr, ls, hr, hs) -> dict:
    rule = S.concat([S.load_sim(d) for d in rule_dirs])
    hu = S.rhythm(rule)
    hu = hu / hu.sum()
    fig = plt.figure(figsize=(COL2, 1.6))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.05, 1, 1, 1], wspace=0.3)
    ax = fig.add_subplot(gs[0])
    for arr, lab, c, ls_ in ((lr, "Enron", C[0], "-"), (ls, "simulated", C[1], "--")):
        ax.step(np.clip(arr, 1 / 60, None), np.arange(1, len(arr) + 1) / len(arr), where="post", color=c, ls=ls_,
                label=lab)
    ax.set_xscale("log")
    ax.set_xticks([1 / 60, 1, 24, 168], ["1m", "1h", "1d", "1w"])
    ax.set_xlabel("reply latency")
    ax.set_ylabel("cumulative share")
    ks = S._ks(list(lr), list(ls))
    ax.set_title(f"(a) latency, KS {ks:.2f}", loc="left")
    ax.legend(loc="upper left", handlelength=1.5)
    vmax = max(hr.max(), hs.max(), hu.max())
    days = ["M", "T", "W", "T", "F", "S", "S"]
    js_rule, js_samp = S._js(hr, hu), S._js(hr, hs)
    for j, (h, lab) in enumerate(((hr, "(b) Enron"), (hu, f"(c) rule-based, JS {js_rule:.3f}"),
                                  (hs, f"(d) sampled, JS {js_samp:.3f}"))):
        ax = fig.add_subplot(gs[j + 1])
        ax.imshow(h.reshape(7, 24), aspect="auto", cmap="Blues", vmin=0, vmax=vmax, interpolation="nearest")
        ax.set_yticks(range(7), days if j == 0 else [""] * 7)
        ax.set_xticks([0, 12], ["0h", "12h"])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(lab, loc="left")
        ax.tick_params(length=0)
    save(fig, out, "fig_structure")
    return {"ks_latency": ks, "rhythm_js_rule": js_rule, "rhythm_js_sampled": js_samp,
            "n_real_replies": len(lr), "n_sim_replies": len(ls),
            "weekend_share": {"enron": float(hr[120:].sum()), "rule": float(hu[120:].sum()), "sampled": float(hs[120:].sum())},
            "latency_p50_h": {"real": float(np.median(lr)), "sim": float(np.median(ls))}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-dirs", nargs="+", required=True)
    ap.add_argument("--rule-dirs", nargs="*", default=None, help="runs with a rule-based schedule: Figure 3 panel c")
    ap.add_argument("--prov-run", default=None)
    ap.add_argument("--prov-fact", default="F-WEST-POS")
    ap.add_argument("--only", choices=["structure"], default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "paper" / "figures")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.only == "structure":
        st = fig_structure(a.out, a.sim_dirs, a.rule_dirs)
        print(json.dumps(st, indent=1))
        return
    fig_benchmark(a.out)
    fig_writer_grid(a.out)
    fig_live(a.out)
    stats = {"structure": fig_structure(a.out, a.sim_dirs, a.rule_dirs),
             "provenance": fig_provenance(a.out, a.prov_run, a.prov_fact), "sim_dirs": a.sim_dirs}
    (a.out / "figure_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
